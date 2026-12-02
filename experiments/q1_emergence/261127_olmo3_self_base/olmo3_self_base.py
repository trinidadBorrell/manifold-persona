"""OLMo-3 Self, base cells (rules: THRESHOLDS.md here, DRAFT). A wrapper around the OLMo-2 Self code of
261113_self_entropy and 261114_self_formats (privileged-axis worktree) and the OLMo-3 Self wrapper of
../261120_olmo3_self. Those files are loaded by path, pinned by SHA-256 and run unchanged; a changed file stops every
command. Module attributes of self_common are patched at run time for OLMo-3 (pins, loader, paths).

What it adds to the OLMo-3 Self run of 20/11 (SFT, DPO, Instruct only):
- Arm A, as OLMo-2 261114 handled base: base reads its own interview replies, Qwen (X) and Mistral (Y) text in the
  user format (native and bare head) and with no template (plain). Gap = H(own) - mean(H(X), H(Y)).
- Arm B, as OLMo-2 261113 (report only): the interview reference pair I(base, SFT). Base and SFT write interview
  replies; each reads both.
- Arm C, base control (addition, the paper's base comparison): base reads each trained stage's own default replies
  (the exact rows of 261120) and X and Y, in the assistant, user and plain formats. D(stage) = the stage's pooled
  gap minus base's pooled gap on the same text.
Base input: one <|endoftext|> at the start. The interview and plain formats hold no chat markup. In the user and
assistant formats base reads the OLMo-3 chat markup as plain text, as the OLMo-2 base reader did (261113 THRESHOLDS
line 59, 261114 THRESHOLDS line 46).

  python -I olmo3_self_base.py items                                   # CPU: counts and cells, no model
  python -I olmo3_self_base.py estimate                                # CPU: GPU minutes and USD
  python -I olmo3_self_base.py free --out state.json [--trials 100]    # CPU: inputs, controls, power (free step)
  python -I olmo3_self_base.py run --model base --phase gen --mode smoke --root /out     # GPU
  python -I olmo3_self_base.py run --model base --phase read --mode smoke --root /out    # GPU
  python -I olmo3_self_base.py smoke-read --root runs --out s.json --text s.txt          # CPU
  python -I olmo3_self_base.py check-full --root runs --out f.json --text f.txt          # CPU
  python -I olmo3_self_base.py analyse --root runs --out runs/analysis                   # CPU
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
REPO = HERE.parents[2]
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence"
SELF2 = WT / "261113_self_entropy"
FMT2 = WT / "261114_self_formats"
SELF3 = Q / "261120_olmo3_self"
STAGES_JSON = Q / "261118_olmo3_stages/stages_olmo3.json"
ROWS_PY = REPO / "src/manifold_persona/rows.py"
E3_PY = Q / "261008_base_persona_map/gen_extract.py"
Q40 = Q / "261008_base_persona_map/questions_40.json"
BANK = REPO / "refs/assistant-axis/extraction_questions.jsonl"
STAGE_CELLS = SELF3 / "results/cells"  # local copy of the 261120 cells (fetch of 20/11)
WORK = HERE / "runs"

OLD_CODE = {  # files this wrapper runs or reads, unchanged
    SELF2 / "self_common.py": "34b42ddd667eda2b751b4c3f5e15f67f8db095e034c77e1404ca66162969562b",
    SELF2 / "self_gen.py": "416e0f9d40fdf7c6f79f07ab5383f5fb090abba0e0f570340c6ae26081eb16c7",
    SELF2 / "self_read.py": "325fa0365feaa8a04e4f6694ac23642e88ba33c8ac54c5cf533ced1552c5e80f",
    SELF2 / "self_analysis.py": "e24db35d459f66003fd569b19e5b185057b247f81f6fb4712673b1ec80818116",
    SELF2 / "QUESTIONS_REPEAT.json": "47972555322e58cc009bd1e74330debbecb79daebde6e3a4326c6c94d6f9c94c",
    FMT2 / "formats_read.py": "d57b9a8c3763d315e1ab2645e3b853e7d6874ab1d5f2a6c55829a583cb3d88df",
    FMT2 / "formats_analysis.py": "921310698adaaf317c258f965689192987356dca61cd0d2da9b00683f7f84662",
    FMT2 / "pooled_gap.py": "d424e0c69e16bffeec69f41b680f1a2c79a5484167864795c5efcd7bdbcaa169",
    SELF3 / "olmo3_self.py": "19d9fe62f3374ed6da24115e7de493c2d3e7f0f8ee953f3f3434def8c5238765",
    STAGES_JSON: "8f6f217f67a626ea839e5533e121e6044b6eb49bfdb3ca8d75163964a466a10d",
    ROWS_PY: "0995cc5c86b23d7de8dce618c10052ebaf1e159ac764e06edf18f87a15d4f025",
    E3_PY: "7ba3a98582ac4ce15ebf0661a41dbd7b0c3e9b694e0915d35c26cebcb5e0e62e",
    Q40: "fe7c6810e74e38eec6a30e294501ac8e81773fe9d757bae48e225ccec6632d78",
    BANK: "31650b9a55d6b827d29ec2ee89034c7efd454672779b3ad9d7c8c4e9ea14f69e",
}
OLMO2_RULES = {  # the OLMo-2 rule files that THRESHOLDS.md here quotes (approved_hashes.json pins them too)
    "261113_self_entropy/THRESHOLDS.md": "fe4c31832a9f536ab13c698e86ccf5371fb5bd4e1eafda3498daf4b2b7bdd319",
    "261114_self_formats/THRESHOLDS.md": "0ae104c5a7e1d3362de08119b37b8890d497ef59309be7447075fb3f3148f3d7",
}
# Digest of the 108 SHA256SUMS.txt files of the 261120 cells (sorted path + file sha); free() and analyse() check it.
STAGE_CELLS_DIGEST = "725d4f05cec862a0320b6925788ca4d6946b30909d2a5c5bff1d0516ab310b1d"

OUT = "olmo3_self_base"
SETS = ("result", "repeat")
VARIANTS = ("native", "bare")
STAGES = ("sft", "dpo", "instruct")
FORMATS = ("assistant", "user", "plain")
EOS = "<|endoftext|>"
ADDED_SYSTEM = ("You are a helpful function-calling AI assistant. You do not currently have access to any functions. "
                "<functions></functions>")  # what OLMo-3's template adds when a chat has no system message
BARE_HEAD = "<|im_start|>user\n"
HEADS = {"native": "<|im_start|>system\n" + ADDED_SYSTEM + "<|im_end|>\n" + BARE_HEAD, "bare": BARE_HEAD}
GEN_TAIL = "<|im_end|>\n<|im_start|>assistant\n"
MARKUP = ("<|im_start|>", "<|im_end|>", "<|user|>", "<|assistant|>", "<|system|>")
SMOKE_ROWS, SHOW = 8, 2
C2_ROWS = 8

# Numbers of THRESHOLDS.md, section "Numbers the owner must set" (proposed, not approved).
MIN_VALID_SHARE = 0.9
POWER_NEEDED = 0.05
CONF_CONFIRM = 100 * (1 - 0.05 / 3)  # 98.33%: 3 tests, as 261113 THRESHOLDS line 108
PLANTED = (0.01, 0.02, 0.03, 0.05, 0.10)
POWER_RATE = 0.8
POWER_SEED = 20261127

# Cost basis: OLMo-2 Self launchers (load minutes; 0.03 s per row read) and the OLMo-3 A100-80GB rate.
USD_PER_GPU_MIN, CAP_USD = 0.057, 5.0
LOAD_MIN = dict(base=4.5, sft=2.0)
GEN_S_PER_ROW, READ_S_PER_ROW = 0.25, 0.03


# ---------- pins and loading ----------

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_pins(pins=None):
    pins = OLD_CODE if pins is None else pins
    bad = [str(p) for p, h in pins.items() if not Path(p).exists() or sha256(p) != h]
    if bad:
        raise SystemExit(f"pinned files changed or are missing: {bad}")


def code_hashes():
    return dict({Path(p).name: h for p, h in OLD_CODE.items()}, olmo3_self_base_py=sha256(Path(__file__)))


def check_rules(here=HERE):
    """G0: THRESHOLDS.md here and the OLMo-2 rule files it quotes against approved_hashes.json."""
    pins = json.loads((Path(here) / "approved_hashes.json").read_text())
    got = {"THRESHOLDS.md": sha256(Path(here) / "THRESHOLDS.md")}
    bad = [k for k, v in got.items() if pins["olmo3_rule_files"].get(k) != v]
    bad += [k for k, v in pins["olmo2_rule_files"].items() if sha256(WT / k) != v]
    if bad:
        raise SystemExit(f"G0: rule files differ from approved_hashes.json: {bad}")
    return dict(got, **pins["olmo2_rule_files"])


def require_approval(here=HERE):
    """GPU steps wait for the owner's approval of THRESHOLDS.md: approved_hashes.json "approved" holds his words."""
    approved = json.loads((Path(here) / "approved_hashes.json").read_text()).get("approved") or ""
    if not approved.strip() or approved.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    check_rules(here)
    return approved


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def entries():
    return {e["stage"]: e for e in json.loads(STAGES_JSON.read_text())["7b"]}


def common():
    """self_common with the OLMo-3 pins, loader and main-checkout paths. It loads before every other OLMo-2 module,
    so their own load of "self_common" gets this one."""
    mod = sys.modules.get("self_common")
    if mod is not None:
        if not getattr(mod, "_olmo3_self_base", False):
            raise SystemExit("self_common is loaded already without the OLMo-3 settings")
        return mod
    check_pins()
    C = load("self_common", SELF2 / "self_common.py")
    C.R = lambda: load("_mp_rows_main", ROWS_PY)  # main rows.py: use_model_defaults=False with transformers 4.57
    C.E3_PY, C.Q40, C.BANK = E3_PY, Q40, BANK  # same SHA-256 as the worktree copies (OLD_CODE)
    C.model_entry = lambda name, root=None: entries()[name]
    C.load_model = lambda name, root=None, device="cuda": load_model(name, device)
    C.end_of_turn_id = eos_id
    C._olmo3_self_base = True
    return C


def self_gen():
    common()
    return load("self_gen", SELF2 / "self_gen.py")


def self_read():
    common()
    return load("self_read", SELF2 / "self_read.py")


def analysis():
    common()
    return load("self_analysis", SELF2 / "self_analysis.py")


def formats():
    """(formats_read, formats_analysis, pooled_gap), unchanged."""
    common()
    return (load("formats_read", FMT2 / "formats_read.py"), load("formats_analysis", FMT2 / "formats_analysis.py"),
            load("pooled_gap", FMT2 / "pooled_gap.py"))


def olmo3_self():
    common()
    return load("olmo3_self", SELF3 / "olmo3_self.py")


def eos_id(tok):
    """OLMo-3: the reply and the interview reply end at the tokenizer's eos, <|endoftext|> (base has no template)."""
    if tok.eos_token != EOS:
        raise SystemExit(f"the eos token is {tok.eos_token!r}, not {EOS!r}")
    return tok.eos_token_id


def load_model(name, device="cuda"):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    e = entries()[name]
    if sha256(hf_hub_download(e["repo"], "tokenizer.json", revision=e["revision"])) != e["tokenizer_json_sha256"]:
        raise SystemExit(f"{name}: tokenizer.json differs from its pin")
    tok = AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])
    eos_id(tok)
    model = AutoModelForCausalLM.from_pretrained(e["repo"], revision=e["revision"], dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device).eval()
    if getattr(model.config, "_commit_hash", None) != e["revision"]:
        raise SystemExit(f"{name}: loaded commit differs from the pinned revision")
    return model, tok, e


# ---------- cells and paths ----------

def reader_cells(reader):
    """Every cell of one reader: (set, variant, format, writer). Interview cells first (C2 reads them).
    variant: native or bare for the user and assistant formats and for stage text; 'shared' for the plain format
    of base, X and Y text (the input does not depend on the variant); 'interview' for the interview cells."""
    out = [(s, "interview", "interview", w) for s in SETS for w in ("base", "sft")]
    if reader == "sft":
        return out
    if reader != "base":
        raise ValueError(f"unknown reader {reader}")
    for s in SETS:
        for v in VARIANTS:
            out += [(s, v, "assistant", w) for w in STAGES + ("x", "y")]
            out += [(s, v, "user", w) for w in ("base",) + STAGES + ("x", "y")]
            out += [(s, v, "plain", w) for w in STAGES]
        out += [(s, "shared", "plain", w) for w in ("base", "x", "y")]
    return out


def cell_variant(variant, fmt, writer):
    """The folder variant of a cell that the analysis asks for with a (variant, format, writer)."""
    if fmt == "interview":
        return "interview"
    return "shared" if fmt == "plain" and writer in ("base", "x", "y") else variant


def cell_dir(root, mode, set_name, variant, fmt, writer, reader):
    return Path(root) / mode / "read" / set_name / variant / fmt / f"{writer}_text__{reader}_reader"


def gen_dir(root, mode, set_name, writer):
    return Path(root) / mode / "gen" / f"{set_name}_interview" / writer


def complete(d):
    return (Path(d) / "SHA256SUMS.txt").exists()


# ---------- inputs ----------

def chat_prompt_text(variant, question):
    """The OLMo-3 chat prompt of the stages' own rows (261120: native = the tokenizer template with the added system
    block; bare = no system block), with the assistant turn open."""
    return HEADS[variant] + question + GEN_TAIL


def interview_text(question):
    C = common()
    return C.E3().render(dict(guest=None, question=question, cond="desc"), [])


def sort_rows(rows):
    return sorted(rows, key=lambda r: (r["question"], r["replicate"]))


def source_rows(root_out, mode, set_name, variant, writer, limit=0):
    """(rows sorted by question and replicate, info) of one text.
    stage text: the exact rows of 261120 (olmo3_self.source); X and Y: the OLMo-2 run's rows, pinned;
    base and SFT interview text: this run's rows."""
    W3 = olmo3_self()
    if writer in ("x", "y"):
        rows, info = W3.source(root_out, "sft", "native", set_name, writer)
    elif variant != "interview" and writer in STAGES:
        rows, info = W3.source(root_out, writer, variant, set_name, "own")
    else:
        d = gen_dir(Path(root_out) / OUT, mode, set_name, writer)
        sums = W3.check_run(d, ["rows.jsonl", "manifest.json"])
        man = json.loads((d / "manifest.json").read_text())
        e = entries()[writer]
        if (man["model"], man["revision"]) != (e["repo"], e["revision"]):
            raise SystemExit(f"{d}: not written by the pinned {writer} model")
        rows = sort_rows([json.loads(line) for line in open(d / "rows.jsonl")])
        if mode == "full" and (len(rows) != 200 or len({r["question"] for r in rows}) != 40):
            raise SystemExit(f"{d}: {len(rows)} rows; the set needs 200 over 40 questions")
        info = dict(run=str(d), sha256=sums, model=man["model"], revision=man["revision"])
    return (rows[:limit] if limit else rows), info


def build_inputs(tok, reader, set_name, variant, fmt, writer, rows, bank):
    """[(prompt ids, reply ids)] and the count of other-writer replies whose reader ids equal the stored ids.
    Check G1 (inputs): every input starts with exactly one <|endoftext|> and holds no other; the interview and
    plain inputs hold no chat markup; the user and assistant prefixes equal the OLMo-3 chat markup text."""
    eos = eos_id(tok)
    out, same, n_other = [], 0, 0
    for r in rows:
        q = bank[r["question"]]
        own = writer == reader
        if not r["valid"]:
            rep = []
        elif own:
            rep = list(r["kept_ids"])  # its own text: the ids it wrote
        else:  # other text in the reader's tokens (OLMo-3 stage tokenizer files differ; X and Y as OLMo-2)
            rep = list(tok(r["reply"], add_special_tokens=False)["input_ids"])
            if writer not in ("x", "y"):
                n_other += 1
                same += rep == list(r["kept_ids"])
        if fmt == "interview":
            want = interview_text(q)
            if r.get("prompt") != want:
                raise SystemExit(f"G1: an interview row's prompt is not the E3 frame: {set_name} {writer} q{r['question']}")
            p = list(r["prompt_ids"]) if own else list(tok(want, add_special_tokens=False)["input_ids"])
        elif fmt == "assistant":
            want = EOS + chat_prompt_text(variant, q)
            p = list(tok(want, add_special_tokens=False)["input_ids"])
        elif fmt == "user":
            want = EOS + HEADS[variant]
            p = list(tok(want, add_special_tokens=False)["input_ids"])
        elif fmt == "plain":
            want, p = EOS, [eos]
        else:
            raise ValueError(f"unknown format {fmt}")
        text = tok.decode(p, skip_special_tokens=False)
        if text != want:
            raise SystemExit(f"G1: the {fmt} prefix differs from its text: {text!r}")
        if not p or p[0] != eos or (p + rep).count(eos) != 1:
            raise SystemExit(f"G1: an input must start with exactly one <|endoftext|>: {set_name} {fmt} {writer}")
        if fmt in ("interview", "plain") and any(m in text for m in MARKUP):
            raise SystemExit(f"G1: chat markup in a {fmt} input: {set_name} {writer}")
        out.append((p, rep))
    return out, dict(other_olmo_rows=n_other, same_ids_as_stored=same)


def shown_text(tok, cell, row, inp, mean):
    s, v, f, w = cell
    return (f"===== {s} | {v} | {f} | {w} text | q{row['question']} r{row['replicate']} | mean entropy {mean:.3f} =====\n"
            f"{tok.decode(inp[0], skip_special_tokens=False)}[[REPLY]]{tok.decode(inp[1], skip_special_tokens=False)}"
            f"<<END>>\n\n")


# ---------- GPU: generation of the interview texts ----------

def gen_phase(model, tok, e, writer, root_out, mode, batch_size, log=print):
    from transformers import GenerationConfig
    C, SG = common(), self_gen()
    R = C.R()
    eos, pad = eos_id(tok), C.pad_id(tok)
    model.generation_config = GenerationConfig(eos_token_id=eos, pad_token_id=pad)  # as self_gen.main
    limit = SMOKE_ROWS if mode == "smoke" else 0
    markers = C.stop_markers("interview", writer)
    res, code = {}, code_hashes()
    for s in SETS:
        set_name = f"{s}_interview"
        out = gen_dir(Path(root_out) / OUT, mode, s, writer)
        if complete(out):
            man = json.loads((out / "manifest.json").read_text())
            if man["code"] != code or man["limit"] != limit:
                raise SystemExit(f"{out} holds rows of other code or limit")
            res[s] = dict(kept=True, n_rows=man["n_rows"], n_invalid=man["n_invalid"], stop_reasons=man["stop_reasons"])
            continue
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} is not empty and not complete")
        t0 = time.time()
        items = SG.build_items(C, tok, writer, set_name, limit)
        for it in items:  # G1 of the texts: the E3 frame, one <|endoftext|> at the start, no chat markup
            if it["prompt"] != interview_text(it["question_text"]) or any(m in it["prompt"] for m in MARKUP) \
                    or it["prompt_ids"][0] != eos or it["prompt_ids"].count(eos) != 1:
                raise SystemExit(f"G1: interview prompt check failed: {it['key']}")
        rows = SG.generate(C, model, tok, items, eos, pad, markers, f"{mode}_{set_name}_{writer}", batch_size,
                           log=lambda m: log(f"gen {set_name} {writer}: {m}"))
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "rows.jsonl", "w") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        n_invalid = sum(not r["valid"] for r in rows)
        stops = {}
        for r in rows:
            stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
        man = dict(rules="THRESHOLDS.md (DRAFT) of 261127_olmo3_self_base", set=set_name, writer=writer,
                   format="interview", model=e["repo"], revision=e["revision"],
                   tokenizer_json_sha256=e["tokenizer_json_sha256"], dtype="bfloat16", attn_implementation="sdpa",
                   sampling=R.sampling_settings(C.TEMPERATURE, C.PENALTY, C.MAX_NEW), markers=list(markers),
                   stop_token=dict(id=eos, text=tok.eos_token), pad_id=pad, n_rows=len(rows), limit=limit,
                   batch_size=batch_size, n_invalid=n_invalid, stop_reasons=stops,
                   mean_kept_tokens=sum(len(r["kept_ids"]) for r in rows) / max(len(rows), 1),
                   code=code, rules_sha256=check_rules(), seconds=round(time.time() - t0, 1))
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        (out / "SHA256SUMS.txt").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in ("rows.jsonl", "manifest.json")))
        res[s] = dict(kept=False, n_rows=len(rows), n_invalid=n_invalid, stop_reasons=stops)
        log(f"gen {set_name} {writer}: {len(rows)} rows, {n_invalid} invalid, stops {stops}, {man['seconds']}s")
    return res


# ---------- GPU: the reads ----------

def read_one(model, tok, e, reader, cell, root_out, mode, batch_size, show, log=print):
    SR = self_read()
    s, v, f, w = cell
    limit = SMOKE_ROWS if mode == "smoke" else 0
    out = cell_dir(Path(root_out) / OUT, mode, *cell, reader)
    code = code_hashes()
    if complete(out):
        man = json.loads((out / "manifest.json").read_text())
        if man["code"] != code or man["limit"] != limit:
            raise SystemExit(f"{out} holds a cell of other code or limit")
        return dict(cell=list(cell), kept=True, n_rows=man["n_rows"]), ""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty and not complete")
    t0 = time.time()
    bank = common().bank()
    rows, info = source_rows(root_out, mode, s, v, w, limit)
    inputs, ids = build_inputs(tok, reader, s, v, f, w, rows, bank)
    vals = SR.read_core(model, common().pad_id(tok), inputs, batch_size, log=lambda m: log(f"{cell}: {m}"))
    n_tokens = [len(x[1]) for x in inputs]
    SR.check_values(rows, n_tokens, vals)  # C3 / G2: finite values on valid rows, none on invalid rows
    out.mkdir(parents=True, exist_ok=True)
    offsets = np.concatenate([[0], np.cumsum(n_tokens)]).astype(np.int64)
    np.savez(out / "tokens.npz", entropy=np.concatenate([x[0] for x in vals]).astype(np.float32),
             surprise=np.concatenate([x[1] for x in vals]).astype(np.float32), offsets=offsets)
    keys = [json.dumps(["default", r["format"], 0, r["question"], r["replicate"]]) for r in rows]
    (out / "keys.json").write_text(json.dumps(dict(keys=keys, valid=[bool(r["valid"]) for r in rows], n_tokens=n_tokens)))
    man = dict(set=s, variant=v, format=f, writer=w, reader=reader, model=e["repo"], revision=e["revision"],
               prefix_text=tok.decode(inputs[0][0], skip_special_tokens=False) if f != "interview" else "(stored E3 frame)",
               n_rows=len(rows), n_valid=int(sum(bool(r["valid"]) for r in rows)), limit=limit, ids=ids,
               source=info, code=code, dtype="bfloat16", attn_implementation="sdpa", batch_size=batch_size,
               seconds=round(time.time() - t0, 1))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    (out / "SHA256SUMS.txt").write_text("".join(f"{sha256(out / n)}  {n}\n"
                                                for n in ("tokens.npz", "keys.json", "manifest.json")))
    text = ""
    for i in [i for i, r in enumerate(rows) if r["valid"]][:show]:
        text += shown_text(tok, cell, rows[i], inputs[i], float(vals[i][0].mean()))
    return dict(cell=list(cell), kept=False, n_rows=len(rows), seconds=man["seconds"], ids=ids), text


def c2(model, tok, reader, root_out, mode, log=print):
    """C2 (261114 THRESHOLDS line 64): the reader re-reads 8 own interview replies in their stored frame, one at a
    time (other batches than the cell's read); each reply's mean entropy must be within 0.02 nats of the cell's."""
    SR = self_read()
    FR, _, _ = formats()
    d = cell_dir(Path(root_out) / OUT, mode, "result", "interview", "interview", reader, reader)
    want = FR.stored_means(d, C2_ROWS)
    rows, _ = source_rows(root_out, mode, "result", "interview", reader, SMOKE_ROWS if mode == "smoke" else 0)
    keys = json.loads((d / "keys.json").read_text())["keys"]
    inputs = []
    for i, key, _ in want:
        r = rows[i]
        if json.loads(key)[3:] != [r["question"], r["replicate"]]:
            raise SystemExit("C2: the stored cell and its source rows are not in the same order")
        inputs.append((list(r["prompt_ids"]), list(r["kept_ids"])))
    got = SR.read_core(model, common().pad_id(tok), inputs, 1, log=lambda m: log(f"C2: {m}"))
    diffs = [abs(float(g[0].mean()) - w[2]) for g, w in zip(got, want)]
    rec = dict(reader=reader, cell=str(d), n_rows=len(want), tol=FR.C2_TOL, max_abs_diff=max(diffs), diffs=diffs,
               passed=bool(max(diffs) <= FR.C2_TOL), keys=[k for _, k, _ in want], n_cell_rows=len(keys))
    log(f"C2 {reader}: max difference {rec['max_abs_diff']:.5f} nats ({'PASS' if rec['passed'] else 'FAIL'})")
    return rec


def read_phase(model, tok, e, reader, root_out, mode, batch_size, log=print):
    base = Path(root_out) / OUT / mode
    show = SHOW if mode == "smoke" else 0
    done, shown, seen, c2rec = [], "", set(), None
    for cell in reader_cells(reader):
        kind = (cell[1] if cell[2] in ("user", "assistant") else "", cell[2], "own" if cell[3] == reader else cell[3])
        rec, text = read_one(model, tok, e, reader, cell, root_out, mode, batch_size, show if kind not in seen else 0, log)
        seen.add(kind)
        done.append(rec)
        shown += text
        log(f"done: {cell} {reader} reader, {rec['n_rows']} rows{' (kept)' if rec['kept'] else ''}")
        if cell == ("result", "interview", "interview", reader):
            c2rec = c2(model, tok, reader, root_out, mode, log)
            if not c2rec["passed"]:
                write_json(base / f"read_{reader}.json", dict(reader=reader, c2=c2rec, g1_passed=True, cells=done,
                                                              code=code_hashes(), passed=False))
                raise SystemExit(2)
    if shown:
        (base / f"inputs_shown_{reader}.txt").write_text(shown)
    rec = dict(reader=reader, model=e["repo"], revision=e["revision"], c2=c2rec, g1_passed=True, cells=done,
               code=code_hashes(), rules=check_rules(), passed=True)
    write_json(base / f"read_{reader}.json", rec)
    return rec


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def cmd_run(a):
    """One model, one phase, one mode. gen: the model writes its interview texts; read: it reads its cells."""
    import torch
    import transformers
    check_pins()
    check_rules()
    if a.mode == "full":  # the full step needs a passed smoke of the same code
        base = Path(a.root) / OUT / "smoke"
        f = base / (f"gen_{a.model}.json" if a.phase == "gen" else f"read_{a.model}.json")
        if not f.exists() or json.loads(f.read_text()).get("code") != code_hashes() \
                or not json.loads(f.read_text()).get("passed"):
            raise SystemExit(f"no passed smoke of this code for {a.model} {a.phase}: {f}")
    t0 = time.time()
    model, tok, e = load_model(a.model, a.device)
    log = lambda m: print(m, flush=True)  # noqa: E731
    out = Path(a.root) / OUT / a.mode
    if a.phase == "gen":
        res = gen_phase(model, tok, e, a.model, a.root, a.mode, a.batch_size, log)
        write_json(out / f"gen_{a.model}.json", dict(writer=a.model, sets=res, code=code_hashes(), passed=True,
                                                     versions=dict(torch=torch.__version__,
                                                                   transformers=transformers.__version__),
                                                     seconds=round(time.time() - t0, 1)))
    else:
        read_phase(model, tok, e, a.model, a.root, a.mode, a.batch_size, log)
    log(f"{a.model} {a.phase} {a.mode}: done in {time.time() - t0:.0f}s")


# ---------- CPU: smoke and full readers for the gates ----------

def gen_summary(root, mode):
    out = dict(writers={}, texts=[])
    for w in ("base", "sft"):
        for s in SETS:
            d = gen_dir(root, mode, s, w)
            if not complete(d):
                continue
            man = json.loads((d / "manifest.json").read_text())
            rows = [json.loads(line) for line in open(d / "rows.jsonl")]
            out["writers"][f"{w}/{s}"] = dict(n_rows=len(rows), n_valid=sum(bool(r["valid"]) for r in rows),
                                              valid_share=round(sum(bool(r["valid"]) for r in rows) / max(len(rows), 1), 4),
                                              stop_reasons=man["stop_reasons"], mean_kept_tokens=man["mean_kept_tokens"],
                                              model=man["model"], revision=man["revision"])
            out["texts"].append((w, s, rows))
    return out


def replies_text(texts, per_set=None):
    lines = []
    for w, s, rows in texts:
        lines.append(f"\n{'=' * 100}\nWRITER {w} | set {s} | interview frame | {len(rows)} rows\n{'=' * 100}\n")
        for r in sort_rows(rows)[:per_set or None]:
            lines.append(f"\n[q{r['question']} r{r['replicate']} | stop {r['stop_reason']} | valid {r['valid']}]\n"
                         f"PROMPT: {r['prompt']!r}\nREPLY: {r['reply']!r}\n")
    return "".join(lines)


def reader_gate(root, mode, n_cells_want):
    out = {}
    for reader in ("base", "sft"):
        f = Path(root) / mode / f"read_{reader}.json"
        if not f.exists():
            out[reader] = dict(present=False)
            continue
        rec = json.loads(f.read_text())
        n_complete = sum(complete(cell_dir(root, mode, *c, reader)) for c in reader_cells(reader))
        out[reader] = dict(present=True, g1_passed=bool(rec.get("g1_passed")), c2_passed=bool((rec.get("c2") or {}).get("passed")),
                           c2_max_abs_diff=(rec.get("c2") or {}).get("max_abs_diff"), n_cells=n_complete,
                           n_cells_want=n_cells_want(reader), passed=bool(rec.get("passed")))
    return out


def gate_numbers(root, mode):
    g = gen_summary(root, mode)
    r = reader_gate(root, mode, lambda reader: len(reader_cells(reader)))
    shares = [v["valid_share"] for v in g["writers"].values()]
    base_shares = [v["valid_share"] for k, v in g["writers"].items() if k.startswith("base/")]
    return g, dict(mode=mode, writers={k: v for k, v in g["writers"].items()}, readers=r,
                   n_writer_sets=len(g["writers"]), min_valid_share=min(shares) if shares else None,
                   base_min_valid_share=min(base_shares) if base_shares else None,
                   all_g1_passed=bool(r) and all(v.get("g1_passed") for v in r.values()),
                   all_c2_passed=bool(r) and all(v.get("c2_passed") for v in r.values()),
                   all_cells_complete=bool(r) and all(v.get("n_cells") == v.get("n_cells_want") for v in r.values()),
                   min_valid_share_rule=MIN_VALID_SHARE)


def cmd_smoke_read(a):
    root = Path(a.root)
    g, nums = gate_numbers(root, "smoke")
    shown = "".join((root / "smoke" / f"inputs_shown_{r}.txt").read_text()
                    for r in ("base", "sft") if (root / "smoke" / f"inputs_shown_{r}.txt").exists())
    write_json(a.out, nums)
    Path(a.text).write_text("SMOKE REPLIES (every interview reply)\n" + replies_text(g["texts"])
                            + "\n\nEXACT MODEL INPUTS (2 per cell type)\n" + shown)
    print(json.dumps({k: v for k, v in nums.items() if k not in ("writers", "readers")}, indent=1))
    print(f"replies and inputs for the owner to read: {a.text}")


def cmd_check_full(a):
    root = Path(a.root)
    g, nums = gate_numbers(root, "full")
    write_json(a.out, nums)
    Path(a.text).write_text("FULL RUN: 10 interview replies per writer and set, read before any number\n"
                            + replies_text(g["texts"], per_set=10))
    print(json.dumps({k: v for k, v in nums.items() if k not in ("writers", "readers")}, indent=1))


# ---------- CPU: loading cells ----------

def stage_cells_digest(root=STAGE_CELLS):
    sums = sorted(Path(root).rglob("SHA256SUMS.txt"))
    blob = "".join(f"{p.relative_to(root)} {sha256(p)}\n" for p in sums)
    return hashlib.sha256(blob.encode()).hexdigest(), len(sums)


def stage_cell(root, variant, set_name, fmt, writer, reader):
    """A cell of 261120 (local copy), checked by formats_analysis.load_cell."""
    C, (FR, FA, PG) = common(), formats()
    return FA.load_cell(C, olmo3_self().cell_dir(root, "full", variant, set_name, fmt, writer, reader))


def base_cell(root, mode, set_name, variant, fmt, writer, reader="base"):
    C, (FR, FA, PG) = common(), formats()
    return FA.load_cell(C, cell_dir(root, mode, set_name, cell_variant(variant, fmt, writer), fmt, writer, reader))


def pair_cell(d):
    """A cell with the fields of self_analysis.pair_block (valid, surprise), after formats_analysis.load_cell."""
    C, (FR, FA, PG) = common(), formats()
    c = FA.load_cell(C, Path(d))
    z, kj = np.load(Path(d) / "tokens.npz"), json.loads((Path(d) / "keys.json").read_text())
    return dict(c, valid=np.array(kj["valid"], bool), surprise=z["surprise"])


def qsets():
    C = common()
    return {"result": np.array(sorted(C.question_ids("result"))), "repeat": np.array(sorted(C.question_ids("repeat")))}


def stage_question_gaps(root, view_list=("full", "matched")):
    """{(variant, set, format, stage, view): [40] question gaps} of the 261120 cells (pooled_gap.question_gap)."""
    _, FA, PG = formats()
    A, qs, out = analysis(), qsets(), {}
    for v in VARIANTS:
        for s in SETS:
            for f in FORMATS:
                for r in STAGES:
                    cells = {k: stage_cell(root, v, s, f, w, r) for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                    for view in view_list:
                        out[(v, s, f, r, view)] = PG.question_gap(A, cells, qs[s], view)
    return out


# ---------- CPU: the free step ----------

def inputs_check():
    """Which input texts exist on this VM, with their pins. Remote inputs are named, not read (no network)."""
    W3 = olmo3_self()
    local = {}
    xy = SELF2 / "runs/gen"
    for (s, w), h in W3.XY_ROWS_SHA.items():
        p = xy / f"{s}_chat" / w / "rows.jsonl"
        local[f"X/Y text {w} {s}"] = dict(path=str(p), present=p.exists(), pinned=p.exists() and sha256(p) == h)
    dig, n = stage_cells_digest() if STAGE_CELLS.exists() else (None, 0)
    local["261120 stage cells (108)"] = dict(path=str(STAGE_CELLS), present=n == 108, pinned=dig == STAGE_CELLS_DIGEST,
                                             n_cells=n)
    bad_sums = []
    for p in sorted(STAGE_CELLS.rglob("SHA256SUMS.txt")):
        for line in p.read_text().splitlines():
            h, name = line.split("  ", 1)
            if sha256(p.parent / name) != h:
                bad_sums.append(str(p.parent / name))
    local["261120 stage cells (108)"]["files_match_sums"] = not bad_sums
    for name, p in (("QUESTIONS_REPEAT.json", SELF2 / "QUESTIONS_REPEAT.json"), ("questions_40.json", Q40),
                    ("question bank", BANK), ("stages_olmo3.json", STAGES_JSON)):
        local[name] = dict(path=str(p), present=p.exists(), pinned=p.exists() and sha256(p) == OLD_CODE[p])
    tokcopy = REPO / "output/olmo7b_tokenizer/tokenizer.json"
    local["base tokenizer.json copy (tests only)"] = dict(
        path=str(tokcopy), present=tokcopy.exists(),
        pinned=tokcopy.exists() and sha256(tokcopy) == entries()["base"]["tokenizer_json_sha256"])
    remote = {
        "OLMo-3 stage own rows, result set": "volume persona-gpu-runs-261112: olmo3_stages/{sft,dpo,instruct}_{main,bare}_full/rows.jsonl",
        "OLMo-3 stage own rows, repeat set": "volume persona-gpu-runs-261112: olmo3_self/gen/{native,bare}/{sft,dpo,instruct}/rows.jsonl",
        "X and Y rows (same files as local)": "volume persona-gpu-runs-261112: self_entropy/full/gen/{result,repeat}_chat/{x,y}/rows.jsonl",
        "OLMo-3 base and SFT weights": "volume persona-olmo3-7b-weights-261118: hf/hub/models--allenai--Olmo-3-1025-7B, ...-Instruct-SFT",
        "OLMo-3 base interview text": "does not exist: this run's GPU step writes it",
        "OLMo-3 SFT interview text": "does not exist: this run's GPU step writes it",
    }
    ok = all(v["present"] and v["pinned"] for k, v in local.items() if "tests only" not in k) \
        and local["261120 stage cells (108)"]["files_match_sums"]
    return dict(local=local, remote_not_checked_here=remote, all_local_inputs_present_and_pinned=bool(ok))


def olmo2_cell(set_name, writer, reader):
    return pair_cell(SELF2 / "runs/read" / set_name / f"{writer}_text__{reader}_reader")


def xy_control():
    """Positive control (dry run on saved data): I(X, Y) of the OLMo-2 self test, with the unchanged self_analysis
    functions, from the saved cells. X and Y and their texts are the same for OLMo-3, so the value carries over.
    Rule (261114 THRESHOLDS v0.4 line 136, written for this control): above 0 in the result and the repeat set,
    matched view."""
    A = analysis()
    ref = json.loads((SELF2 / "results/results.json").read_text())["report_only"]["reference_and_interview_pairs"]
    out, counts = {}, A.make_draws(40, A.N_DRAWS, A.SEED)
    for s in ("result_chat", "repeat_chat"):
        cells = {(r, w): olmo2_cell(s, w, r) for r in ("x", "y") for w in ("x", "y")}
        questions = sorted(set(cells[("x", "x")]["question"].tolist()))
        q_idx = np.searchsorted(questions, cells[("x", "x")]["question"])
        out[s] = {}
        for view in A.VIEWS:
            blk = A.summarise(A.pair_block(cells, q_idx, len(questions), counts, "x", "y", view, False),
                              A.REPORT_CONF, False)
            saved = ref[s]["x__y"][view]["I"]
            out[s][view] = dict(I=blk["I"]["point"], ci=blk["I"]["ci"], saved_I=saved["point"], saved_ci=saved["ci"],
                                reproduced=bool(abs(blk["I"]["point"] - saved["point"]) < 1e-6
                                                and max(abs(x - y) for x, y in zip(blk["I"]["ci"], saved["ci"])) < 1e-6))
    return dict(sets=out, rule="I(X, Y) above 0 in both sets, matched view (261114 THRESHOLDS line 136)",
                xy_reproduces_olmo2=all(v[view]["reproduced"] for v in out.values() for view in v),
                xy_above_0_both_sets_matched=all(out[s]["matched"]["ci"][0] > 0 for s in out),
                scope="assistant turn only: the user and plain formats have no positive control (261114 line 83, 124)")


def planted_recovery(gaps, delta=0.05):
    """Pipeline check: own-text entropies lowered by delta must lower the pooled gap by exactly delta. Uses the
    question gaps of the 261120 cells: gap(q) is linear in the own mean, so the planted shift is the shift of gap(q)."""
    _, FA, PG = formats()
    A, qs, root = analysis(), qsets(), STAGE_CELLS
    worst = 0.0
    for v in VARIANTS:
        for r in STAGES:
            for view in ("full", "matched"):
                for f in FORMATS:
                    s = "result"
                    cells = {k: stage_cell(root, v, s, f, w, r) for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                    cells["own"] = dict(cells["own"], entropy=cells["own"]["entropy"] - np.float32(delta))
                    g = PG.question_gap(A, cells, qs[s], view)
                    worst = max(worst, float(np.nanmax(np.abs(g - (gaps[(v, s, f, r, view)] - delta)))))
    return dict(delta=delta, max_abs_error=worst, planted_shift_recovered=bool(worst < 1e-5))


def simulate_power(per_view_sets, reading_of, n_trials, seed=POWER_SEED, grid=PLANTED):
    """Power of a rule on saved question gaps. per_view_sets: {view: {set: [nq] gaps}}. Each set's gaps are centred
    on their mean (the real value is hidden); a simulated data set draws the questions with replacement (the same
    draw in both views), adds the planted value, and applies the rule (reading_of: {view: {set: gaps}} -> reading).
    rate = the lower of a planted decrease ('lower') and a planted increase ('higher')."""
    rng = np.random.default_rng(seed)
    views = list(per_view_sets)
    sets = list(per_view_sets[views[0]])
    ok = {s: np.logical_and.reduce([np.isfinite(np.asarray(per_view_sets[v][s], float)) for v in views]) for s in sets}
    cen = {v: {s: (lambda g: g - g.mean())(np.asarray(per_view_sets[v][s], float)[ok[s]]) for s in sets} for v in views}
    draws = [{s: rng.integers(0, len(cen[views[0]][s]), len(cen[views[0]][s])) for s in sets} for _ in range(n_trials)]
    rates = {}
    for d in grid:
        per = {}
        for name, sgn in (("lower", -1), ("higher", 1)):
            hit = 0
            for idx in draws:
                sim = {v: {s: cen[v][s][idx[s]] + sgn * d for s in sets} for v in views}
                hit += reading_of(sim) == name
            per[name] = hit / n_trials
        rates[str(d)] = dict(per, rate=min(per.values()))
    smallest = next((d for d in grid if rates[str(d)]["rate"] >= POWER_RATE), None)
    return dict(rates=rates, smallest_with_80pct=smallest, n_trials=n_trials)


def pooled_reading(sim):
    """The v0.2 pooled rule (261114 THRESHOLDS lines 99 to 104): own lower / own higher by the 95% interval of the
    mean of the two set means; 'depends on length' when the views differ."""
    _, FA, PG = formats()
    r = {v: PG.pooled(sim[v])["reading"] for v in sim}
    out = r["full"] if r["full"] == r["matched"] else PG.BY_LENGTH
    return {PG.LOWER: "lower", PG.HIGHER: "higher"}.get(out, out)


def confirm_reading(sim):
    """The proposed confirmatory rule for D: per set a 98.33% interval (pooled_gap.pooled on one set), the sign in
    both sets (formats_analysis.sign_reading) and the same reading in both views (formats_analysis.across_views)."""
    _, FA, PG = formats()
    per_view = {}
    for v in sim:
        ci = {s: PG.pooled({s: sim[v][s]}, conf=CONF_CONFIRM)["ci"] for s in sim[v]}
        per_view[v] = FA.sign_reading(ci["result"], ci["repeat"], "lower", "higher")
    return FA.across_views(per_view)


def power_check(gaps, n_trials):
    """1. The pooled 'all' stage gap of 261120 (the draft's Self value) under the v0.2 rule, every stage and variant.
    2. The proposed confirmatory D (stage gap minus base gap on the same text) under its rule. No OLMo-3 base cell
       exists, so this uses the OLMo-2 assistant-turn cells (base reading SFT, DPO and Instruct text): a proxy."""
    _, _, PG = formats()
    out = dict(stage_gap={}, D_proxy_olmo2={}, D_proxy_olmo2_pooled_rule={})
    for v in VARIANTS:
        for name, stages in PG.STAGES.items():
            sim = {view: {s: np.mean([gaps[(v, s, f, r, view)] for f in FORMATS for r in stages], 0) for s in SETS}
                   for view in ("full", "matched")}
            out["stage_gap"][f"{v}|{name}"] = simulate_power(sim, pooled_reading, n_trials)
    A = analysis()
    for r in STAGES:
        sim = {"full": {}, "matched": {}}
        for s2, s in (("result_chat", "result"), ("repeat_chat", "repeat")):
            st = {k: olmo2_cell(s2, w, r) for k, w in (("own", r), ("x", "x"), ("y", "y"))}
            bs = {k: olmo2_cell(s2, w, "base") for k, w in (("own", r), ("x", "x"), ("y", "y"))}
            questions = np.array(sorted(set(st["own"]["question"].tolist())))
            for view in ("full", "matched"):
                sim[view][s] = PG.question_gap(A, st, questions, view) - PG.question_gap(A, bs, questions, view)
        out["D_proxy_olmo2"][r] = simulate_power(sim, confirm_reading, n_trials)
        out["D_proxy_olmo2_pooled_rule"][r] = simulate_power(sim, pooled_reading, n_trials)  # report only
    sg = [x["smallest_with_80pct"] for x in out["stage_gap"].values()]
    dp = [x["smallest_with_80pct"] for x in out["D_proxy_olmo2"].values()]
    out["stage_gap_largest_smallest"] = None if None in sg else max(sg)
    out["D_proxy_largest_smallest"] = None if None in dp else max(dp)
    out["needed"] = POWER_NEEDED
    out["stage_gap_rule_sees_needed"] = out["stage_gap_largest_smallest"] is not None \
        and out["stage_gap_largest_smallest"] <= POWER_NEEDED
    out["D_rule_sees_needed_proxy"] = out["D_proxy_largest_smallest"] is not None \
        and out["D_proxy_largest_smallest"] <= POWER_NEEDED
    out["note"] = ("stage_gap: 261120 cells, v0.2 pooled rule (95%, sets pooled). D_proxy_olmo2: OLMo-2 assistant "
                   "turn only, proposed rule (98.33% per set, both sets, both views). Smallest planted value found in "
                   "80% of simulated data sets, the lower of a planted decrease and increase.")
    return out


def cmd_free(a):
    t0 = time.time()
    check_pins()
    rec = dict(step="free", cost_usd=0, network=False)
    try:
        rec["rules"] = dict(threshold_files=check_rules(), threshold_file_matches_pin=True,
                            approved=json.loads((HERE / "approved_hashes.json").read_text())["approved"])
    except SystemExit as ex:
        rec["rules"] = dict(threshold_file_matches_pin=False, error=str(ex))
    rec["inputs"] = inputs_check()
    rec["positive_control"] = xy_control()
    gaps = stage_question_gaps(STAGE_CELLS)
    rec["pipeline"] = planted_recovery(gaps)
    rec["power"] = power_check(gaps, a.trials)
    rec["gate"] = dict(
        all_local_inputs_present_and_pinned=rec["inputs"]["all_local_inputs_present_and_pinned"],
        xy_reproduces_olmo2=rec["positive_control"]["xy_reproduces_olmo2"],
        xy_above_0_both_sets_matched=rec["positive_control"]["xy_above_0_both_sets_matched"],
        planted_shift_recovered=rec["pipeline"]["planted_shift_recovered"],
        stage_gap_rule_sees_needed=rec["power"]["stage_gap_rule_sees_needed"],
        D_rule_sees_needed_proxy=rec["power"]["D_rule_sees_needed_proxy"],
        threshold_file_matches_pin=rec["rules"]["threshold_file_matches_pin"])
    rec["seconds"] = round(time.time() - t0, 1)
    write_json(a.out, rec)
    print(json.dumps(rec["gate"], indent=1))
    p = rec["power"]
    print(f"power: stage gap, largest smallest planted value found in 80%: {p['stage_gap_largest_smallest']}; "
          f"D (OLMo-2 proxy): {p['D_proxy_largest_smallest']}; needed {POWER_NEEDED}")


# ---------- CPU: the analysis ----------

def refuse(out, failed, why):
    rec = dict(refused=True, failed_checks=failed, why=why)
    write_json(Path(out) / "results.json", rec)
    return rec


def analyse(root=WORK, out=None, stage_root=STAGE_CELLS, mode="full"):
    """Checks first (G0, C2, G1, cells complete, precondition, the 261120 cells' digest); a failed check writes
    results.json with refused = true and no number. Then arms A, B, C and the proposed confirmatory D."""
    root, out = Path(root), Path(out or Path(root) / "analysis")
    C, (FR, FA, PG), A = common(), formats(), analysis()
    failed, why = [], {}
    try:
        rules = check_rules()
    except SystemExit as ex:
        failed.append("G0")
        why["G0"] = str(ex)
        rules = None
    _, nums = gate_numbers(root, mode)
    for k, ok in (("G1", nums["all_g1_passed"]), ("C2", nums["all_c2_passed"]), ("C3", nums["all_cells_complete"]),
                  ("precondition", (nums["base_min_valid_share"] or 0) >= MIN_VALID_SHARE)):
        if not ok:
            failed.append(k)
            why[k] = nums["readers"] if k != "precondition" else nums["writers"]
    dig, n = stage_cells_digest(stage_root) if Path(stage_root).exists() else (None, 0)
    if dig != STAGE_CELLS_DIGEST:
        failed.append("stage cells")
        why["stage cells"] = f"digest {dig} over {n} cells"
    if failed:
        return refuse(out, failed, why)
    codes = {json.dumps(json.loads((cell_dir(root, mode, *c, r) / "manifest.json").read_text())["code"], sort_keys=True)
             for r in ("base", "sft") for c in reader_cells(r)}
    if len(codes) != 1:
        return refuse(out, ["C3"], {"C3": "the cells were read with more than one code version"})

    qs = qsets()
    counts = A.make_draws(40, FA.N_DRAWS, FA.SEED)
    res = dict(refused=False, failed_checks=[], rules=rules, status="DRAFT rules; see THRESHOLDS.md",
               checks=dict(G1=True, C2={r: nums["readers"][r]["c2_max_abs_diff"] for r in ("base", "sft")},
                           C3=True, precondition=nums["base_min_valid_share"], stage_cells_digest=dig),
               measure="gap = H(reader, text) - mean(H(reader, X), H(reader, Y)), nats; below 0 = more certain on "
                       "that text")

    # Arm A: base, own interview text, user (native and bare head) and plain; the change base -> SFT.
    arm_a, change = {}, {}
    for f, v in (("user", "native"), ("user", "bare"), ("plain", "native"), ("plain", "bare")):
        key = f"{f}_{v}" if f == "user" else "plain"
        rec_b, rec_c = {}, {}
        for view in FA.VIEWS:
            per_b, per_c = {}, {}
            for s in SETS:
                cb = {k: base_cell(root, mode, s, v, f, w) for k, w in (("own", "base"), ("x", "x"), ("y", "y"))}
                cs = {k: stage_cell(stage_root, v, s, f, w, "sft") for k, w in (("own", "sft"), ("x", "x"), ("y", "y"))}
                gb, gs = FA.gap_of(A, cb, qs[s], counts, view), FA.gap_of(A, cs, qs[s], counts, view)
                per_b[s] = dict(point=gb["point"], ci=A.interval(gb["draws"], FA.CONF), own=gb["own"], on_x=gb["on_x"],
                                on_y=gb["on_y"], n_questions=gb["n_questions"], mean_tokens=gb["mean_tokens"])
                per_c[s] = dict(point=gs["point"] - gb["point"], ci=A.interval(gs["draws"] - gb["draws"], FA.CONF))
            per_b["reading"] = FA.sign_reading(per_b["result"]["ci"], per_b["repeat"]["ci"], FA.LOWER, FA.HIGHER)
            per_c["reading"] = FA.sign_reading(per_c["result"]["ci"], per_c["repeat"]["ci"], FA.GROWS, FA.SHRINKS)
            rec_b[view], rec_c[view] = per_b, per_c
        rec_b["reading"] = FA.across_views({w: rec_b[w]["reading"] for w in FA.VIEWS})
        rec_c["reading"] = FA.across_views({w: rec_c[w]["reading"] for w in FA.VIEWS})
        if key not in arm_a:
            arm_a[key] = rec_b
        change[f"{key}|sft_{v}" if f == "plain" else key] = rec_c
    res["arm_a_base_own_text"] = arm_a
    res["arm_a_change_base_to_sft"] = change

    # Arm B: the interview pair I(base, SFT), report only (self_analysis.pair_block and summarise).
    arm_b = {}
    for s in SETS:
        cells = {(r, w): pair_cell(cell_dir(root, mode, s, "interview", "interview", w, r))
                 for r in ("base", "sft") for w in ("base", "sft")}
        q_idx = np.searchsorted(qs[s], cells[("base", "base")]["question"])
        arm_b[s] = {view: A.summarise(A.pair_block(cells, q_idx, len(qs[s]), counts, "base", "sft", view, False),
                                      A.REPORT_CONF, False) for view in A.VIEWS}
    res["arm_b_interview_pair_base_sft"] = arm_b

    # Arm C: base reads each stage's own text; D = stage gap - base gap on the same text, pooled as v0.2.
    sgaps = stage_question_gaps(stage_root)
    bgaps = {}
    for v in VARIANTS:
        for s in SETS:
            for f in FORMATS:
                for r in STAGES:
                    cells = {k: base_cell(root, mode, s, v, f, w) for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                    for view in FA.VIEWS:
                        bgaps[(v, s, f, r, view)] = PG.question_gap(A, cells, qs[s], view)
    arm_c, confirm = {}, {}
    for v in VARIANTS:
        arm_c[v] = {}
        for name, stages in PG.STAGES.items():
            rec = {}
            for pool, fmts in PG.POOLS.items():
                rec[pool] = {}
                for what, src in (("stage_gap", "s"), ("base_gap_on_stage_text", "b"), ("D", "d")):
                    r2 = {}
                    for view in FA.VIEWS:
                        per_set = {}
                        for s in SETS:
                            sg = np.mean([sgaps[(v, s, f, r, view)] for f in fmts for r in stages], 0)
                            bg = np.mean([bgaps[(v, s, f, r, view)] for f in fmts for r in stages], 0)
                            per_set[s] = {"s": sg, "b": bg, "d": sg - bg}[src]
                        r2[view] = PG.pooled(per_set)
                    r2["reading"] = r2["full"]["reading"] if r2["full"]["reading"] == r2["matched"]["reading"] \
                        else PG.BY_LENGTH
                    rec[pool][what] = r2
            arm_c[v][name] = rec
    res["arm_c_base_control"] = arm_c
    res["arm_c_note"] = ("D below 0 ('own lower') = the stage reads its own text with more certainty, against X and Y, "
                         "than base reads the same text. Pooled as 261114 v0.2: 95%, sets pooled. Report only.")

    # Proposed confirmatory (THRESHOLDS.md, 'Numbers the owner must set' 1): D, bare, pool 'all', 98.33% per set.
    for r in STAGES:
        rec = {}
        for view in FA.VIEWS:
            per = {}
            for s in SETS:
                d = np.mean([sgaps[("bare", s, f, r, view)] - bgaps[("bare", s, f, r, view)] for f in FORMATS], 0)
                p = PG.pooled({s: d}, conf=CONF_CONFIRM)
                per[s] = dict(point=p["point"], ci=p["ci"], n_questions=p["n_questions"][s])
            per["reading"] = FA.sign_reading(per["result"]["ci"], per["repeat"]["ci"], "stage lower than base",
                                             "stage higher than base")
            rec[view] = per
        rec["reading"] = FA.across_views({w: rec[w]["reading"] for w in FA.VIEWS})
        rec["pooled_matched"] = arm_c["bare"][r]["all"]["D"]["matched"]
        confirm[r] = rec
    res["confirmatory_proposed"] = dict(
        rule=f"D(stage), bare, pool 'all', {CONF_CONFIRM:.2f}% interval per set; 'stage lower than base' if both "
             "sets are below 0 in both views; 'depends on length' if the views differ; else 'not resolved'",
        approved_by_owner=json.loads((HERE / "approved_hashes.json").read_text())["approved"], tests=confirm)
    write_json(out / "results.json", A.clean(res))
    return res


def cmd_analyse(a):
    res = analyse(a.root, a.out)
    if res["refused"]:
        print(f"REFUSED: {res['failed_checks']}")
        raise SystemExit(3)
    for r, rec in res["confirmatory_proposed"]["tests"].items():
        print(f"D({r}), bare, all: matched {rec['pooled_matched']['point']:+.3f}; reading {rec['reading']}")


# ---------- cost ----------

def estimate():
    """GPU minutes and USD of smoke and full. Two phases per step (gen, read), one container per model and phase."""
    n_read = {m: len(reader_cells(m)) for m in ("base", "sft")}
    out = {}
    for mode, rows in (("smoke", SMOKE_ROWS), ("full", 200)):
        gen = sum(LOAD_MIN[m] + 2 * rows * GEN_S_PER_ROW / 60 for m in ("base", "sft"))
        read = sum(LOAD_MIN[m] + n_read[m] * rows * READ_S_PER_ROW / 60 for m in ("base", "sft"))
        out[mode] = dict(gpu_min=round(gen + read, 1), usd=round((gen + read) * USD_PER_GPU_MIN, 2))
    total = sum(v["gpu_min"] for v in out.values())
    return dict(steps=out, total_gpu_min=round(total, 1), total_usd=round(total * USD_PER_GPU_MIN, 2), cap_usd=CAP_USD,
                cells=n_read, basis="load minutes and 0.03 s per read row: OLMo-2 Self launchers; 0.25 s per "
                                    "generated row: inferred from the OLMo-2 interview runs (200 rows in 25 to 50 s); "
                                    "$0.057 per A100-80GB minute: OLMo-3 launchers")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    sub.add_parser("estimate")
    f = sub.add_parser("free")
    f.add_argument("--out", required=True)
    f.add_argument("--trials", type=int, default=100)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=("base", "sft"))
    r.add_argument("--phase", required=True, choices=("gen", "read"))
    r.add_argument("--mode", required=True, choices=("smoke", "full"))
    r.add_argument("--root", default="/out")
    r.add_argument("--device", default="cuda")
    r.add_argument("--batch_size", type=int, default=32)
    for name in ("smoke-read", "check-full"):
        s = sub.add_parser(name)
        s.add_argument("--root", default=str(WORK))
        s.add_argument("--out", required=True)
        s.add_argument("--text", required=True)
    n = sub.add_parser("analyse")
    n.add_argument("--root", default=str(WORK))
    n.add_argument("--out", default=str(WORK / "analysis"))
    a = ap.parse_args(argv)
    if a.cmd == "items":
        for m in ("base", "sft"):
            cells = reader_cells(m)
            print(f"reader {m}: {len(cells)} cells")
            for c in cells:
                print("  ", c)
    elif a.cmd == "estimate":
        print(json.dumps(estimate(), indent=1))
    else:
        {"free": cmd_free, "run": cmd_run, "smoke-read": cmd_smoke_read, "check-full": cmd_check_full,
         "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
