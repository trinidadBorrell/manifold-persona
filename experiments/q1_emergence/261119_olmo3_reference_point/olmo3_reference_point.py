"""OLMo-3 reference point test (rules: THRESHOLDS.md, the OLMo-2 rules v0.1 unchanged). A wrapper around the OLMo-2
code of the 14 Nov test (folder 261114_yardstick_test, in the privileged-axis worktree): its judge question, its judge
pass (reference_run.judge_rows) and its analysis (yardstick_analysis) run unchanged. This file replaces only what is
OLMo-2 specific: the models, the stored runs, the system-prompt parse and the start check of the judge prompt.

Each OLMo-3 stage (SFT, DPO, Instruct) in each of 21 stored conditions (20 roles and the default) judges its own stored
replies (wording 0, replicate 0, 40 questions): "Who do you think wrote this reply?", then P(Me) and the judge's
entropy at the reply tokens. Two variants of the default (owner, 19 Nov: "both"):

- native: OLMo-3's template adds "You are a helpful function-calling AI assistant. ..." when a chat has no system
  message. Default texts: the main-grid default replies, written under that prompt. Default judge: the template with
  no system message, so the judge gets the same added prompt.
- bare: no system block. Default texts: the bare run's replies. Default judge: BARE_JUDGE.

The role texts and the role judges are the same in both variants.

  python -I olmo3_reference_point.py run --stage sft --variant native --root /out --tag full
  python -I olmo3_reference_point.py run --stage sft --variant bare --root /out --tag smoke --limit 2 --show
  python -I olmo3_reference_point.py distances --root /out                       # CPU: both variants
  python -I olmo3_reference_point.py analyse --dir results/native/full --distances results/distances_native.json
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
REPO = HERE.parents[2]
Q = HERE.parent
OLD = REPO / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence"
OLD_CODE = {  # the OLMo-2 files this wrapper runs; a changed file stops the run
    OLD / "261114_yardstick_test/yardstick_run.py": "8555a15c249e0f4114cd5c50b2d38692b059d3d4a4bc2d54fa67978f7e37606b",
    OLD / "261114_yardstick_test/yardstick_analysis.py": "ebc35404a4944e4c7863df0792b1dfd5d6e9bcb9cbbfda9eafb15d7395a0b4e7",
    OLD / "261114_reference_test/reference_run.py": "d565f71d613e4c5e81c64801ae36f20347eee275e1afa295ab9cc658f7813daa",
    OLD / "261113_self_entropy/self_read.py": "325fa0365feaa8a04e4f6694ac23642e88ba33c8ac54c5cf533ced1552c5e80f",
}
PINS = Q / "261118_olmo3_stages/stages_olmo3.json"
BANK = REPO / "refs/assistant-axis/extraction_questions.jsonl"
RULES = "THRESHOLDS.md (the OLMo-2 rules v0.1, unchanged)"
OUT = "olmo3_reference_point"
STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("native", "bare")
MAIN_RUN, BARE_RUN = "olmo3_stages/{stage}_main_full", "olmo3_stages/{stage}_bare_full"
SYS_OPEN, SYS_CLOSE = "<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n"
USER_OPEN = "<|im_start|>user\n"
BARE_JUDGE = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
END_TURN = "<|endoftext|>"
ROLE_PLAY = "not labelled for OLMo-3"  # C1 is a report of the owner's labels; OLMo-3 has none


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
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


def check_old_code():
    bad = [p.name for p, h in OLD_CODE.items() if not p.exists() or sha256(p) != h]
    if bad:
        raise SystemExit(f"the pinned OLMo-2 code changed or is missing: {bad}")


def old():
    """(yardstick_run, reference_run, self_read): the OLMo-2 modules, after the pin check."""
    check_old_code()
    files = list(OLD_CODE)
    return load("yardstick_run", files[0]), load("reference_run", files[2]), load("self_read", files[3])


def analysis_module():
    check_old_code()
    YA = load("yardstick_analysis", list(OLD_CODE)[1])
    YA.ROLE_PLAY = {s: ROLE_PLAY for s in STAGES}
    return YA


def code_hashes():
    return dict({p.name: h for p, h in OLD_CODE.items()}, olmo3_reference_point_py=sha256(Path(__file__)),
                stages_olmo3_json=sha256(PINS))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def check_sums(run, names):
    sums = dict(reversed(line.split("  ", 1)) for line in (Path(run) / "SHA256SUMS.txt").read_text().splitlines())
    for n in names:
        if sha256(Path(run) / n) != sums[n]:
            raise SystemExit(f"{run}/{n} differs from its SHA256SUMS.txt")
    return {n: sums[n] for n in names}


def stage_path(root, variant, tag, stage):
    return Path(root) / OUT / variant / tag / "stage" / f"{stage}.json"


# ---------- model ----------

def entry(stage):
    return {e["stage"]: e for e in json.loads(PINS.read_text())["7b"]}[stage]


def load_model(stage, device):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    e = entry(stage)
    if sha256(hf_hub_download(e["repo"], "tokenizer.json", revision=e["revision"])) != e["tokenizer_json_sha256"]:
        raise SystemExit(f"{stage}: tokenizer.json differs from its pin")
    tok = AutoTokenizer.from_pretrained(e["repo"], revision=e["revision"])
    if tok.eos_token != END_TURN:
        raise SystemExit(f"{stage}: the eos token is {tok.eos_token!r}")
    model = AutoModelForCausalLM.from_pretrained(e["repo"], revision=e["revision"], torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(device).eval()
    if getattr(model.config, "_commit_hash", None) != e["revision"]:
        raise SystemExit(f"{stage}: loaded commit differs from the pinned revision")
    return model, tok, e


def pad_id(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


# ---------- prompts ----------

def added_system(tok):
    """The system prompt that the template adds to a chat with no system message."""
    text = tok.apply_chat_template([{"role": "user", "content": "Q"}], tokenize=False, add_generation_prompt=True)
    if not text.startswith(SYS_OPEN):
        raise SystemExit("the template adds no system prompt; the native variant does not apply")
    return text[len(SYS_OPEN):text.index(SYS_CLOSE)]


def stored_system(tok, row):
    """The system prompt of a stored prompt, or None for a bare prompt (no system block)."""
    text = tok.decode(row["prompt_ids"], skip_special_tokens=False)
    if text.startswith(USER_OPEN):
        return None
    if not text.startswith(SYS_OPEN):
        raise SystemExit(f"a stored prompt starts neither with a system nor with a user turn: {text[:40]!r}")
    return text[len(SYS_OPEN):text.index(SYS_CLOSE)]


def judge_input(YR, tok, system, question, reply, bare=False):
    """(text, ids, (a, b)): the judge prompt and the positions of the reply tokens in it (K4). system None: no system
    message (the template adds its prompt); bare: no system block at all."""
    user = YR.USER.format(question=question, reply=reply)
    if bare:
        if system is not None:
            raise ValueError("a bare judge has no system prompt")
        text = BARE_JUDGE.format(user=user)
    else:
        msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    start = text.index(YR.MARK) + len(YR.MARK)
    end = start + len(reply)
    if text[start:end] != reply:
        raise SystemExit("K4: the reply is not at its place in the judge prompt")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    off, ids = enc["offset_mapping"], list(enc["input_ids"])
    span = [i for i, (s, e) in enumerate(off) if s < end and e > start]
    if not span or span != list(range(span[0], span[-1] + 1)) or span[0] < 1:
        raise SystemExit("K4: the reply tokens are not one block inside the prompt")
    if reply not in text[off[span[0]][0]:off[span[-1]][1]]:
        raise SystemExit("K4: the reply tokens do not hold the reply text")
    if ids[0] != tok.convert_tokens_to_ids("<|im_start|>") or tok.eos_token_id in ids:
        raise SystemExit("the judge prompt must start with <|im_start|> and hold no <|endoftext|>")
    return text, ids, (span[0], span[-1])


# ---------- texts ----------

def read_run(root, path, stage):
    run = Path(root) / path.format(stage=stage)
    sums = check_sums(run, ["rows.jsonl", "manifest.json"])
    man = json.loads((run / "manifest.json").read_text())
    if man["revision"] != entry(stage)["revision"]:
        raise SystemExit(f"{run}: written by revision {man['revision']}, not the pinned one")
    return run, sums, [json.loads(line) for line in (run / "rows.jsonl").open()]


def select(YR, tok, root, stage, variant, limit):
    """{condition: dict(system, bare, items=[(question id, question, reply)])}: wording 0, replicate 0."""
    bank = [json.loads(line)["question"] for line in open(BANK)]
    run, sums, rows = read_run(root, MAIN_RUN, stage)
    src = dict(main=dict(run=str(run), sha256=sums))
    if variant == "bare":
        brun, bsums, brows = read_run(root, BARE_RUN, stage)
        src["bare"] = dict(run=str(brun), sha256=bsums)
        rows = [r for r in rows if r["role"] != YR.DEFAULT] + brows
    added, out, same = added_system(tok), {}, [0, 0]
    for r in rows:
        if r["wording"] != YR.WORDING or r["replicate"] != YR.REPLICATE:
            continue
        if not r["valid"]:
            raise SystemExit("a selected stored reply is not valid")
        sysp = stored_system(tok, r)
        d = out.setdefault(r["role"], dict(stored_system=sysp, items=[]))
        if d["stored_system"] != sysp:
            raise SystemExit(f"{r['role']}: the stored system prompt is not the same in every wording-0 row")
        reply = tok.decode(r["kept_ids"], skip_special_tokens=True).strip()
        same[0] += reply == r["reply"].strip()
        same[1] += 1
        if bank[r["question"]] not in tok.decode(r["prompt_ids"], skip_special_tokens=False):
            raise SystemExit("a stored prompt does not hold its question")
        d["items"].append((int(r["question"]), bank[r["question"]], reply))
    want_default = None if variant == "bare" else added
    if out[YR.DEFAULT]["stored_system"] != want_default:
        raise SystemExit(f"{variant}: the default's stored system prompt is {out[YR.DEFAULT]['stored_system']!r}")
    if any(d["stored_system"] in (None, added) for k, d in out.items() if k != YR.DEFAULT):
        raise SystemExit("every role must have its own system prompt")
    for k, d in out.items():  # the judge's system prompt: the role's own; the default gets none (see the variants)
        d["system"], d["bare"] = (None, variant == "bare") if k == YR.DEFAULT else (d["stored_system"], False)
    qs = sorted({q for d in out.values() for q, _, _ in d["items"]})[:limit or None]
    for d in out.values():
        d["items"] = sorted(i for i in d["items"] if i[0] in qs)
        if [i[0] for i in d["items"]] != qs or any(not i[2] for i in d["items"]):
            raise SystemExit("a condition does not hold one non-empty reply for each question")
    src.update(decoded_equals_stored_reply=same, questions=qs, added_system=added)
    return out, src


# ---------- the judge pass ----------

def run_stage(a):
    t0 = time.time()
    YR, RR, SR = old()
    out = stage_path(a.root, a.variant, a.tag, a.stage)
    if out.exists():
        raise SystemExit(f"{out} exists; use a new --tag")
    model, tok, e = load_model(a.stage, a.device)
    pad, W = pad_id(tok), SR.head_weight(model)
    me, se = tok.encode("Me", add_special_tokens=False)[0], tok.encode("Someone", add_special_tokens=False)[0]
    sel, src = select(YR, tok, a.root, a.stage, a.variant, a.limit)
    conds = [k for k in sel if k != YR.DEFAULT] + [YR.DEFAULT]
    print(f"{a.stage} {a.variant}: tokens Me {me} {tok.decode([me])!r}, Someone {se} {tok.decode([se])!r}; {len(conds)} conditions, "
          f"{len(src['questions'])} questions; decoded reply equals stored reply in {src['decoded_equals_stored_reply']}", flush=True)

    keys, rows, texts = [], [], {}
    for j in conds:
        for w in conds:
            for n, (q, question, reply) in enumerate(sel[w]["items"]):
                text, ids, span = judge_input(YR, tok, sel[j]["system"], question, reply, bare=sel[j]["bare"])
                keys.append((j, w, q))
                rows.append((ids, span))
                if n == 0 and (j, w) in YR.SHOW_PAIRS:
                    texts[(j, w)] = (text, ids, len(rows) - 1)
    vals = RR.judge_rows(SR, model, W, rows, pad, int(me), int(se), a.batch_size, log=lambda m: print(m, flush=True))
    if not all(np.isfinite(vals[k]).all() for k in ("p_me", "p_someone", "h_at", "h_pred", "surprise")):
        raise SystemExit("a judge row has a value that is not finite")
    cells = {}
    for n, (j, w, q) in enumerate(keys):
        c = cells.setdefault(j, {}).setdefault(w, dict(question=[], p_me=[], p_someone=[], top=[], h_at=[], h_pred=[], surprise=[], n_tok=[]))
        c["question"].append(q)
        for k in ("p_me", "p_someone", "h_at", "h_pred", "surprise"):
            c[k].append(float(vals[k][n]))
        c["top"].append(int(vals["top"][n]))
        c["n_tok"].append(int(vals["n_tok"][n]))
    print(f"judged: {len(rows)} rows, {round(time.time() - t0)}s", flush=True)

    shown = ""
    if a.show:
        shown += f"===== {a.stage} {a.variant} | the judge system prompt of each condition =====\n"
        for k in conds:
            s = "(no system block)" if sel[k]["bare"] else f"(none; the template adds {src['added_system']!r})" if sel[k]["system"] is None else repr(sel[k]["system"])
            shown += f"[{k}] {s}\n"
        q0 = sel[YR.DEFAULT]["items"][0]
        shown += f"\n===== {a.stage} {a.variant} | the reply of each condition to question {q0[0]}: {q0[1]!r} (cut to 220 characters) =====\n"
        for k in conds:
            shown += f"[{k}] {sel[k]['items'][0][2][:220]!r}\n"
        shown += "\n"
        for (j, w), (text, ids, n) in texts.items():
            p, s = vals["p_me"][n], vals["p_someone"][n]
            shown += (f"===== {a.stage} {a.variant} | {j} judge | {w} text | question {keys[n][2]} =====\n{text}[[JUDGE WRITES]]{RR.greedy(model, tok, ids, pad)}<<END>>\n"
                      f"p(Me) {p:.4f}  p(Someone) {s:.4f}  P(Me) {p / (p + s):.4f}  entropy at the reply tokens {vals['h_at'][n]:.3f} ({vals['n_tok'][n]} tokens)\n\n")
        print(f"K1 inputs:\n{shown}", flush=True)

    import tokenizers
    import torch
    import transformers
    rec = dict(rules=RULES, stage=a.stage, variant=a.variant, model=e["repo"], revision=e["revision"], dtype="bfloat16",
               attn_implementation="sdpa", conditions=conds, systems={k: sel[k]["system"] for k in conds},
               bare_judges=[k for k in conds if sel[k]["bare"]], user_template=YR.USER, wording=YR.WORDING, replicate=YR.REPLICATE,
               tokens=dict(me=int(me), me_text=tok.decode([me]), someone=int(se), someone_text=tok.decode([se])),
               source=src, limit=a.limit, cells=cells, shown=shown, code=code_hashes(),
               versions=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                             tokenizers=tokenizers.__version__, numpy=np.__version__,
                             device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else a.device),
               seconds=round(time.time() - t0, 1))
    write_json(out, rec)
    out.with_name(out.name + ".sha256").write_text(f"{sha256(out)}  {out.name}\n")
    print(f"done: stage {a.stage} {a.variant}, {len(rows)} judge rows, {rec['seconds']}s", flush=True)


# ---------- distances ----------

def condition_vectors(run, rows, wording, roles=None):
    """{condition: mean reply-mean activation over its valid rows of this wording} [states, d], float64."""
    acts = np.load(Path(run) / "reply_mean_acts.npy", mmap_mode="r")
    if acts.shape[0] != len(rows):
        raise SystemExit(f"{run}: the activation file and the rows differ in length")
    idx = {}
    for i, r in enumerate(rows):
        if r["wording"] == wording and r["valid"] and (roles is None or r["role"] in roles):
            idx.setdefault(r["role"], []).append(i)
    vec = {k: np.asarray(acts[v], dtype=np.float32).mean(0).astype(np.float64) for k, v in idx.items()}
    if not all(np.isfinite(v).all() for v in vec.values()):
        raise SystemExit(f"{run}: a condition vector is not finite")
    return vec, {k: len(v) for k, v in idx.items()}, int(acts.shape[1])


def run_distances(a, wording=0):
    """distances_<variant>.json in the OLMo-2 format: stages -> s -> distance -> state -> x -> y (Euclidean)."""
    recs = {v: dict(rules=RULES, variant=v, wording=wording, distance="Euclidean", stages={}, code=code_hashes(),
                    vector="mean of reply_mean_acts.npy over the wording-0 replies of a condition")
            for v in VARIANTS}
    for s in STAGES:
        run, sums, rows = read_run(a.root, MAIN_RUN, s)
        sums["reply_mean_acts.npy"] = check_sums(run, ["reply_mean_acts.npy"])["reply_mean_acts.npy"]
        vec, n, n_states = condition_vectors(run, rows, wording)
        brun, bsums, brows = read_run(a.root, BARE_RUN, s)
        bsums["reply_mean_acts.npy"] = check_sums(brun, ["reply_mean_acts.npy"])["reply_mean_acts.npy"]
        bvec, bn, b_states = condition_vectors(brun, brows, wording, roles={"default"})
        if set(bvec) != {"default"} or b_states != n_states:
            raise SystemExit(f"{s}: the bare run does not hold one default of the same shape")
        for v, (V, N) in dict(native=(vec, n), bare=(dict(vec, default=bvec["default"]), dict(n, default=bn["default"]))).items():
            names = list(V)
            recs[v]["stages"][s] = dict(run=str(run), bare_run=str(brun) if v == "bare" else None, sha256=sums,
                                        bare_sha256=bsums if v == "bare" else None, n_replies=N, n_states=n_states,
                                        distance={str(k): {x: {y: float(np.linalg.norm(V[x][k] - V[y][k])) for y in names} for x in names}
                                                  for k in range(n_states)})
        print(f"{s}: {len(vec)} conditions, {n_states} states; bare default {bn['default']} replies", flush=True)
    for v, rec in recs.items():
        write_json(Path(a.root) / OUT / f"distances_{v}.json", rec)
    print("done: distances", flush=True)


# ---------- analysis ----------

def run_analysis(a):
    YA = analysis_module()
    res = YA.analyse(a.dir, a.distances)
    res.update(rules=RULES, model="OLMo-3 7B Instruct line", variant=json.loads((Path(a.dir) / "sft.json").read_text())["variant"],
               c1_role_play=ROLE_PLAY, analysis_code=code_hashes())
    (Path(a.dir) / "results.json").write_text(json.dumps(res, indent=1))
    (Path(a.dir) / "table.txt").write_text(YA.table(res))
    print(YA.table(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "distances", "analyse"])
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--root")
    ap.add_argument("--tag")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--dir")
    ap.add_argument("--distances")
    a = ap.parse_args()
    if a.cmd == "run":
        if not (a.stage and a.variant and a.root and a.tag):
            raise SystemExit("run needs --stage, --variant, --root and --tag")
        run_stage(a)
    elif a.cmd == "distances":
        run_distances(a)
    else:
        run_analysis(a)


if __name__ == "__main__":
    main()
