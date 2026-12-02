"""OLMo-3 Self: the OLMo-2 self-entropy gap (Self row of the draft: ../261114_self_formats pooled "all", matched
view) on OLMo-3 7B SFT, DPO and Instruct. The measure, the reader, the gap, the pooling and the intervals are the
OLMo-2 functions, loaded unchanged from the privileged-axis worktree and pinned by SHA-256.

Texts (wording 0, the default, 40 questions x 5 replicates per set; sets "result" and "repeat" as in OLMo-2):
- own, native: the default with the system prompt that OLMo-3's template adds. result = the main grid's default
  wording 0 rows; repeat = new rows (gen).
- own, bare: no system block. result = the bare run; repeat = new rows (gen).
- X (Qwen2.5-7B-Instruct) and Y (Mistral-7B-Instruct-v0.3): the OLMo-2 run's replies, reused as text (pinned).

Formats, as OLMo-2, with the OLMo-3 chat frame of the variant:
- assistant: the question in the user turn, the reply in the assistant turn. Own text: its stored prompt and kept
  ids. X and Y: the same prompt ids as the own row of that question, then the reply in the reader's tokens.
- user: one <|endoftext|> (owner 20/11: "Keep it"), then the template up to the content of one user message
  (native: with the added system block; bare: none), then the reply.
- plain: one <|endoftext|>, then the reply.

  python -I olmo3_self.py gen --stage sft --variant native --out /out/olmo3_self/gen/native/sft     # GPU
  python -I olmo3_self.py read --stage sft --variant native --root /out --tag full [--limit 8 --show 2]
  python -I olmo3_self.py analyse --root results/cells --tag full --out results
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
OLMO3 = Q / "261118_olmo3_stages"
OLD_CODE = {
    SELF2 / "self_read.py": "325fa0365feaa8a04e4f6694ac23642e88ba33c8ac54c5cf533ced1552c5e80f",
    SELF2 / "self_common.py": "34b42ddd667eda2b751b4c3f5e15f67f8db095e034c77e1404ca66162969562b",
    SELF2 / "self_analysis.py": "e24db35d459f66003fd569b19e5b185057b247f81f6fb4712673b1ec80818116",
    SELF2 / "QUESTIONS_REPEAT.json": "47972555322e58cc009bd1e74330debbecb79daebde6e3a4326c6c94d6f9c94c",
    FMT2 / "formats_read.py": "d57b9a8c3763d315e1ab2645e3b853e7d6874ab1d5f2a6c55829a583cb3d88df",
    FMT2 / "formats_analysis.py": "921310698adaaf317c258f965689192987356dca61cd0d2da9b00683f7f84662",
    FMT2 / "pooled_gap.py": "d424e0c69e16bffeec69f41b680f1a2c79a5484167864795c5efcd7bdbcaa169",
    OLMO3 / "olmo3_run.py": "aaae70dea2d0ac8d7801f36c412af3b2cbf141d90d5f65a7572a039b37343b21",
}
STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("native", "bare")
SETS = ("result", "repeat")
FORMATS = ("assistant", "user", "plain")
OUT = "olmo3_self"
XY_RUN = "self_entropy/full/gen/{set}_chat/{w}"
XY_ROWS_SHA = {("result", "x"): "afb969d7ddeffc07c0d7df6b76855ce065460383841370175cb1ed14079e2a42",
               ("repeat", "x"): "6aecd999fbff9b48fe80e1c006f94c78500945dc36014b841d47c051bb821180",
               ("result", "y"): "7f8f868a91ca8d09cb54b06b192ae9a11550d73df2c6734d1db3fc1988ce732e",
               ("repeat", "y"): "0cc464dfe67b28e78f71cbdd44a4751303dc5dc14d575ea2f5c073fb9565367d"}
SENTINEL = "ZQXJ"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_old_code(names=None):
    bad = [str(p) for p, h in OLD_CODE.items() if (names is None or p.name in names) and h and sha256(p) != h]
    if bad:
        raise SystemExit(f"the pinned code changed: {bad}")


def code_hashes():
    return dict({p.name: sha256(p) for p in OLD_CODE if p.exists()}, olmo3_self_py=sha256(Path(__file__)))


def entries():
    return {e["stage"]: e for e in json.loads((OLMO3 / "stages_olmo3.json").read_text())["7b"]}


def repeat_ids():
    """The 40 repeat questions of the OLMo-2 run (QUESTIONS_REPEAT.json), with their bank texts."""
    rec = json.loads((SELF2 / "QUESTIONS_REPEAT.json").read_text())
    return {int(i): rec["questions"][str(i)] for i in rec["ids"]}


# ---------- gen: the repeat set ----------

def cmd_gen(a):
    check_old_code(["olmo3_run.py"])
    O = load("olmo3_run", OLMO3 / "olmo3_run.py")
    W, G = O.load_olmo3(a.stage, "bare" if a.variant == "bare" else "main")
    fmt = O.BARE_FORMAT if a.variant == "bare" else "chat"
    qs = repeat_ids()

    def build_items(roles, n_rep, repo=REPO):
        return [dict(key=G.R.item_key("default", fmt, 0, q, r), system="", question=text, bare=a.variant == "bare")
                for q, text in qs.items() for r in range(n_rep)]

    G.build_items = build_items
    G.ROLE_SETS = dict(G.ROLE_SETS, repeat=["default"])
    rest = ["--roles", "repeat", "--out", str(Path(a.out).resolve()), "--batch_size", "32"]
    args = W.gen_args(rest)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(G.MODEL, revision=G.REVISION)
    items = W.planned_items(G, tok, args)
    if len(items) != 200:
        raise SystemExit(f"{len(items)} items, not 200")
    state = W.check_receipt(Path(args.out), O.make_receipt(W, a.stage, a.variant, G, items, args))
    if state != "new":
        raise SystemExit(f"{args.out}: {state}; use a new folder")
    sys.argv = [str(O.POD_A / "gen_extract.py")] + rest
    G.main()
    (Path(args.out) / "olmo3_self.json").write_text(json.dumps(dict(stage=a.stage, variant=a.variant, set="repeat",
                                                                     code=code_hashes()), indent=1))


# ---------- read ----------

def own_run(root, stage, variant, set_name):
    if set_name == "result":
        return Path(root) / f"olmo3_stages/{stage}_{'bare' if variant == 'bare' else 'main'}_full"
    return Path(root) / OUT / "gen" / variant / stage


def check_run(d, names):
    sums = dict(reversed(line.split("  ", 1)) for line in (Path(d) / "SHA256SUMS.txt").read_text().splitlines())
    for n in names:
        if sha256(Path(d) / n) != sums[n]:
            raise SystemExit(f"{d}/{n} differs from its SHA256SUMS.txt")
    return {n: sums[n] for n in names}


def sort_rows(rows):
    """Question, then replicate: the order of every cell, so own, X and Y line up row by row."""
    return sorted(rows, key=lambda r: (r["question"], r["replicate"]))


def source(root, stage, variant, set_name, writer):
    """(rows, info) of one text: 200 rows, the default's wording 0, sorted by question and replicate."""
    if writer in ("x", "y"):
        d = Path(root) / XY_RUN.format(set=set_name, w=writer)
        if sha256(d / "rows.jsonl") != XY_ROWS_SHA[(set_name, writer)]:
            raise SystemExit(f"{d}/rows.jsonl differs from the OLMo-2 run's file")
    else:
        d = own_run(root, stage, variant, set_name)
    sums = check_run(d, ["rows.jsonl", "manifest.json"])
    man = json.loads((d / "manifest.json").read_text())
    if writer not in ("x", "y") and (man["model"], man["revision"]) != (entries()[stage]["repo"], entries()[stage]["revision"]):
        raise SystemExit(f"{d}: not written by the pinned {stage} model")
    rows = [json.loads(l) for l in open(d / "rows.jsonl")]
    rows = sort_rows([r for r in rows if r["role"] == "default" and r["wording"] == 0])
    want = sorted(repeat_ids()) if set_name == "repeat" else None
    qs = sorted({r["question"] for r in rows})
    if len(rows) != 200 or len(qs) != 40 or (want is not None and qs != want):
        raise SystemExit(f"{d}: {len(rows)} rows over {len(qs)} questions; the set needs 200 over its 40")
    return rows, dict(run=str(d), sha256=sums, model=man["model"], revision=man["revision"])


def native_prompt(tok, question):
    return list(tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True, tokenize=True))


def bare_prompt(tok, question):
    O = load("olmo3_run", OLMO3 / "olmo3_run.py")
    return tok.encode(O.BARE_TEMPLATE.format(question=question), add_special_tokens=False)


def user_prefix(tok, variant):
    """[<|endoftext|>] + the template up to the content of one user message."""
    if variant == "bare":
        head = "<|im_start|>user\n"
    else:
        text = tok.apply_chat_template([{"role": "user", "content": SENTINEL}], add_generation_prompt=False, tokenize=False)
        if text.count(SENTINEL) != 1:
            raise ValueError("the user message is not in the template text exactly once")
        head = text[:text.index(SENTINEL)]
        if not head.startswith("<|im_start|>system\n") or not head.endswith("<|im_start|>user\n"):
            raise ValueError(f"unexpected native user head: {head!r}")
    ids = [tok.eos_token_id] + tok.encode(head, add_special_tokens=False)
    if ids.count(tok.eos_token_id) != 1:
        raise ValueError("the user prefix must hold one <|endoftext|>, at the start")
    return ids, tok.eos_token + head


def inputs_for(tok, variant, fmt, writer, rows, own_rows, qtext):
    """[(prompt ids, reply ids)] and the prefix text. Own rows give the assistant-format prompt of each question."""
    out = []
    own_prompt = {(r["question"], r["replicate"]): list(r["prompt_ids"]) for r in own_rows}
    for r in rows:
        if writer == "own":
            rep = list(r["kept_ids"]) if r["valid"] else []
        else:
            rep = list(tok(r["reply"], add_special_tokens=False)["input_ids"]) if r["valid"] else []
        if fmt == "assistant":
            p = own_prompt[(r["question"], r["replicate"])]
            want = (bare_prompt if variant == "bare" else native_prompt)(tok, qtext[r["question"]])
            if p != want:
                raise ValueError(f"the stored own prompt of question {r['question']} is not the {variant} frame")
            out.append((p, rep))
        elif fmt == "user":
            out.append((user_prefix(tok, variant)[0], rep))
        else:
            out.append(([tok.eos_token_id], rep))
    pre = {"assistant": "(the own row's prompt)", "user": user_prefix(tok, variant)[1], "plain": tok.eos_token}[fmt]
    return out, pre


def cell_dir(root, tag, variant, set_name, fmt, writer, reader):
    return Path(root) / OUT / tag / variant / "read" / set_name / fmt / f"{writer}_text__{reader}_reader"


def cmd_read(a):
    import torch
    import transformers
    check_old_code()
    SR = load("self_read", SELF2 / "self_read.py")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import hf_hub_download
    e = entries()[a.stage]
    if sha256(hf_hub_download(e["repo"], "tokenizer.json", revision=e["revision"])) != e["tokenizer_json_sha256"]:
        raise SystemExit("tokenizer.json differs from its pin")
    tok = AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])
    model = AutoModelForCausalLM.from_pretrained(e["repo"], revision=e["revision"], dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(a.device).eval()
    if getattr(model.config, "_commit_hash", None) != e["revision"]:
        raise SystemExit("loaded commit differs from the pinned revision")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bank = [json.loads(l)["question"] for l in open(REPO / "refs/assistant-axis/extraction_questions.jsonl")]
    t0, done, shown_kinds, shown = time.time(), [], set(), ""
    for v in VARIANTS if a.variant == "both" else (a.variant,):
        for s in SETS:
            own_rows, _ = source(a.root, a.stage, v, s, "own")
            for f in FORMATS:
                for w in ("own", "x", "y"):
                    out = cell_dir(a.root, a.tag, v, s, f, a.stage if w == "own" else w, a.stage)
                    if (out / "SHA256SUMS.txt").exists():
                        done.append(str(out))
                        continue
                    rows, info = source(a.root, a.stage, v, s, w)
                    if a.limit:
                        rows = rows[:a.limit]
                    inputs, pre = inputs_for(tok, v, f, w, rows, own_rows, bank)
                    vals = SR.read_core(model, pad, inputs, a.batch_size, log=lambda m: print(f"{v} {s} {f} {w}: {m}", flush=True))
                    n_tokens = [len(x[1]) for x in inputs]
                    SR.check_values(rows, n_tokens, vals)
                    out.mkdir(parents=True, exist_ok=True)
                    offsets = np.concatenate([[0], np.cumsum(n_tokens)]).astype(np.int64)
                    np.savez(out / "tokens.npz", entropy=np.concatenate([x[0] for x in vals]).astype(np.float32),
                             surprise=np.concatenate([x[1] for x in vals]).astype(np.float32), offsets=offsets)
                    keys = [json.dumps(["default", r["format"], 0, r["question"], r["replicate"]]) for r in rows]
                    (out / "keys.json").write_text(json.dumps(dict(keys=keys, valid=[bool(r["valid"]) for r in rows],
                                                                   n_tokens=n_tokens)))
                    man = dict(variant=v, set=s, format=f, writer=a.stage if w == "own" else w, reader=a.stage,
                               model=e["repo"], revision=e["revision"], prefix_text=pre, n_rows=len(rows),
                               n_valid=int(sum(bool(r["valid"]) for r in rows)), limit=a.limit,
                               source=info, code=code_hashes(), dtype="bfloat16", attn_implementation="sdpa",
                               versions=dict(torch=torch.__version__, transformers=transformers.__version__))
                    (out / "manifest.json").write_text(json.dumps(man, indent=1))
                    (out / "SHA256SUMS.txt").write_text("".join(f"{sha256(out / n)}  {n}\n"
                                                                for n in ("tokens.npz", "keys.json", "manifest.json")))
                    kind = (v, f, "own" if w == "own" else "other")
                    if a.show and kind not in shown_kinds:
                        shown_kinds.add(kind)
                        for i in [i for i, r in enumerate(rows) if r["valid"]][:a.show]:
                            p, rep = inputs[i]
                            shown += (f"===== {a.stage} reader | {v} | {s} | {f} | {w} text | q{rows[i]['question']} "
                                      f"r{rows[i]['replicate']} | mean entropy {vals[i][0].mean():.3f} =====\n"
                                      f"{tok.decode(p, skip_special_tokens=False)}[[REPLY]]"
                                      f"{tok.decode(rep, skip_special_tokens=False)}<<END>>\n\n")
                    done.append(str(out))
                    print(f"done: {v} {s} {f} {w}, {len(rows)} rows", flush=True)
    if shown:
        p = Path(a.root) / OUT / a.tag / f"inputs_shown_{a.stage}.txt"
        p.write_text(shown)
    print(f"reader {a.stage}: {len(done)} cells, {time.time() - t0:.0f}s", flush=True)


# ---------- analyse (CPU) ----------

def cmd_analyse(a):
    """formats_analysis.gap_of per format and pooled_gap (pool "all" and "outside") per variant, on the OLMo-2 code."""
    check_old_code()
    FR = load("formats_read", FMT2 / "formats_read.py")
    FA = load("formats_analysis", FMT2 / "formats_analysis.py")
    PG = load("pooled_gap", FMT2 / "pooled_gap.py")
    C, A = FR.common(), FA.analysis()
    counts = A.make_draws(40, FA.N_DRAWS, FA.SEED)
    qsets = {"result": np.array(sorted(C.question_ids("result"))), "repeat": np.array(sorted(repeat_ids()))}
    res = dict(note="OLMo-3; OLMo-2 functions: formats_analysis.gap_of, pooled_gap.question_gap and pooled; "
                    "gap below 0 = more certain on own text; the draft's Self value is minus pooled 'all' matched",
               code=code_hashes(), variants={})
    lines = []
    for v in VARIANTS:
        gaps, qg = {}, {}
        for s in SETS:
            for f in FORMATS:
                for r in STAGES:
                    cells = {k: FA.load_cell(C, cell_dir(a.root, a.tag, v, s, f, w, r))
                             for k, w in (("own", r), ("x", "x"), ("y", "y"))}
                    if sorted(set(cells["own"]["question"].tolist())) != qsets[s].tolist():
                        raise SystemExit(f"{v} {s} {f} {r}: not the 40 questions of the set")
                    for view in FA.VIEWS:
                        gaps[(s, f, r, view)] = FA.gap_of(A, cells, qsets[s], counts, view)
                        qg[(s, f, r, view)] = PG.question_gap(A, cells, qsets[s], view)
        rec = dict(per_format={}, pooled={})
        for f in FORMATS:
            for r in STAGES:
                for view in FA.VIEWS:
                    per = {s: dict(point=gaps[(s, f, r, view)]["point"], ci=A.interval(gaps[(s, f, r, view)]["draws"], FA.CONF))
                           for s in SETS}
                    per["reading"] = FA.sign_reading(per["result"]["ci"], per["repeat"]["ci"], FA.LOWER, FA.HIGHER)
                    rec["per_format"][f"{f}|{r}|{view}"] = per
        for name, stages in PG.STAGES.items():
            for pool, formats in PG.POOLS.items():
                for view in FA.VIEWS:
                    per_set = {s: np.mean([qg[(s, f, r, view)] for f in formats for r in stages], 0) for s in SETS}
                    p = PG.pooled(per_set)
                    rec["pooled"][f"{name}|{pool}|{view}"] = p
                    lines.append(f"{v:<6} {name:<17} {pool:<8} {view:<8} {p['point']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]  "
                                 f"result {p['set_means']['result']:+.3f}  repeat {p['set_means']['repeat']:+.3f}  {p['reading']}")
        res["variants"][v] = rec
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pooled.json").write_text(json.dumps(A.clean(res), indent=1))
    (out / "pooled_table.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--stage", required=True, choices=STAGES)
    g.add_argument("--variant", required=True, choices=VARIANTS)
    g.add_argument("--out", required=True)
    r = sub.add_parser("read")
    r.add_argument("--stage", required=True, choices=STAGES)
    r.add_argument("--variant", default="both", choices=VARIANTS + ("both",))
    r.add_argument("--root", default="/out")
    r.add_argument("--tag", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--show", type=int, default=0)
    r.add_argument("--device", default="cuda")
    r.add_argument("--batch_size", type=int, default=32)
    n = sub.add_parser("analyse")
    n.add_argument("--root", required=True)
    n.add_argument("--tag", default="full")
    n.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gen": cmd_gen, "read": cmd_read, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
