"""Cross-read with no role prompt (rules: THRESHOLDS.md). One stage's model reads another stage's stored replies after
the system message is removed: each row's prompt becomes the stored prompt of default wording 0 (no system message)
for the same question, followed by the unchanged kept reply ids. It saves the mean over all kept tokens and over the
first 16, at hidden states 0, 9, 17 and 23. Forward passes only. Re-read and pooling:
../261113_reply_length_control/length_control.py.

G0: every new prompt equals the chat template applied to the question alone.
G1: when reader and writer are the same stage, the rows of default wording 0 (their input does not change) must
reproduce the stored means (pod A's C0 gate).

  python -I noprompt_read.py --reader sft --writer dpo --run /out/own_replies/dpo_full --out /out/cross_read_no_role_prompt/full/dpo_text__sft_reader
"""
import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LC_PY = HERE.parent / "261113_reply_length_control/length_control.py"
CR_PY = HERE.parent / "261113_cross_read/cross_read.py"
QUESTIONS = REPO / "refs/assistant-axis/extraction_questions.jsonl"
CUT = "first16"
SAVED = ("full", CUT)
FRAME = "chat template, user question only, no system message"
SMOKE_UNCHANGED = 32


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def is_unchanged(row):
    """A row of default wording 0 has no system message, so its input stays as stored."""
    return row["role"] == "default" and str(row["wording"]) == "0"


def strip_role_prompt(rows):
    """Every row gets the stored prompt of default wording 0 for its question; the span moves with the new prompt.
    Returns the new rows and {question: prompt ids}."""
    base = {}
    for r in rows:
        if is_unchanged(r) and base.setdefault(r["question"], r["prompt_ids"]) != r["prompt_ids"]:
            raise ValueError(f"question {r['question']}: default wording 0 has more than one prompt")
    missing = sorted({r["question"] for r in rows} - set(base))
    if missing:
        raise ValueError(f"no default wording 0 prompt for questions {missing[:5]}")
    out = []
    for r in rows:
        p = base[r["question"]]
        out.append(dict(r, prompt_ids=p, span=[len(p), len(p) + len(r["kept_ids"])]))
    return out, base


def smoke_selection(rows, limit, seed=0):
    """A fixed random sample plus the first rows of default wording 0, so that the smoke can run G1."""
    unchanged = [i for i, r in enumerate(rows) if is_unchanged(r)]
    return sorted(set(random.Random(seed).sample(range(len(rows)), limit)) | set(unchanged[:SMOKE_UNCHANGED]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True, choices=["sft", "dpo"])
    ap.add_argument("--writer", required=True, choices=["sft", "dpo"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import torch
    import transformers
    t0 = time.time()
    LC = load("length_control", LC_PY)
    CR = load("cross_read", CR_PY)
    R = LC.rows_module()
    reader, writer = LC.STAGES[a.reader], LC.STAGES[a.writer]
    own = a.reader == a.writer
    if reader["tokenizer_json_sha256"] != writer["tokenizer_json_sha256"]:
        raise SystemExit("reader and writer do not share one tokenizer.json")
    run, out = Path(a.run), Path(a.out)
    sums = dict(reversed(line.split("  ", 1)) for line in (run / "SHA256SUMS.txt").read_text().splitlines())
    names = ["rows.jsonl", "manifest.json"] + (["reply_mean_acts.npy"] if own else [])
    for name in names:
        if LC.sha256(run / name) != sums[name]:
            raise SystemExit(f"{name} does not match the run's SHA256SUMS.txt")
    man_in = json.loads((run / "manifest.json").read_text())
    if (man_in["model"], man_in["revision"]) != (writer["repo"], writer["revision"]):
        raise SystemExit("the replies were not written by the writer stage's model and revision")
    stored_rows = [json.loads(line) for line in (run / "rows.jsonl").open()]
    rows, base = strip_role_prompt(stored_rows)
    sel = smoke_selection(rows, a.limit) if a.limit else list(range(len(rows)))
    rows_sel = [rows[i] for i in sel]

    model, tok = LC.load_model(reader, a.device)
    bank = {q["id"]: q["question"] for q in map(json.loads, QUESTIONS.read_text().splitlines())}
    g0_bad = []
    for q, p in base.items():
        ids = list(tok.apply_chat_template([{"role": "user", "content": bank[int(q)]}], add_generation_prompt=True,
                                           tokenize=True))
        if ids != p or p[0] != tok.eos_token_id or p.count(tok.eos_token_id) != 1 or "<|system|>" in tok.decode(p):
            g0_bad.append(q)
    print(f"G0: {len(base)} questions, {len(g0_bad)} prompts differ from the template on the question alone", flush=True)
    if g0_bad:
        raise SystemExit(f"G0 failed for questions {g0_bad[:5]}")

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    res = LC.extract_core(model, pad, rows_sel, a.batch_size, LC.STATES, log=lambda s: print(s, flush=True))

    want = CR.expected_finite(rows_sel, LC.CUTS[CUT])
    out.mkdir(parents=True, exist_ok=True)
    files, n_finite = [], {}
    for name in SAVED:
        x = res[name]
        fin = np.isfinite(x).all(axis=(1, 2))
        if np.isnan(x[~fin]).sum() != x[~fin].size or (fin.any() and np.abs(x[fin]).max() > LC.F16_MAX):
            raise SystemExit(f"{name}: partly non-finite rows or states beyond float16")
        if not (fin == want[name]).all():
            raise SystemExit(f"{name}: finite rows differ from the expected rows at {int((fin != want[name]).sum())} rows")
        np.save(out / f"{name}_acts.npy", x.astype(np.float16))
        files.append(f"{name}_acts.npy")
        n_finite[name] = int(fin.sum())

    same = [i for i, r in enumerate(rows_sel) if is_unchanged(r) and r["valid"]]
    chk = None
    if own:
        if not same:
            raise SystemExit("G1 needs rows of default wording 0")
        stored = np.load(run / "reply_mean_acts.npy", mmap_mode="r")
        gate_states = list(R.C0_GATE["layers"])
        stored_chk = np.stack([np.asarray(stored[[sel[i] for i in same], L]) for L in gate_states], 1)
        got = res["full"][same][:, [LC.STATES.index(L) for L in gate_states]]
        chk = LC.check(R, stored_chk, got, np.ones(len(same), bool), gate_states)
        chk["n_rows"] = len(same)
        print(f"G1 check on {len(same)} unchanged rows:",
              json.dumps({k: dict(min_cos=round(v["min_cos"], 5), median_cos=round(v["median_cos"], 5),
                                  median_rel_norm=round(v["median_rel_norm"], 5), passed=v["pass"])
                          for k, v in chk["cells"].items()}), flush=True)
        (out / "check.json").write_text(json.dumps(chk, indent=1))
        files.append("check.json")

    (out / "keys.json").write_text(json.dumps(dict(row_index=sel, keys=[R.row_key(r) for r in rows_sel])))
    files.append("keys.json")
    man = dict(reader=a.reader, writer=a.writer, frame=FRAME, model=reader["repo"], revision=reader["revision"],
               writer_model=writer["repo"], writer_revision=writer["revision"], dtype="bfloat16",
               attn_implementation="sdpa", states=LC.STATES, saved=list(SAVED), cut_tokens=LC.CUTS[CUT],
               n_rows=len(sel), limit=a.limit, batch_size=a.batch_size, n_finite_rows=n_finite,
               n_questions=len(base), g0_passed=True, n_unchanged_rows=len(same),
               own_check_passed=None if chk is None else chk["passed"],
               act_rows="row i is rows.jsonl line keys.json row_index[i]; NaN where invalid or shorter than the cut",
               inputs=dict(run=str(run), sha256={k: sums[k] for k in names}, questions_sha256=LC.sha256(QUESTIONS)),
               code=dict(noprompt_read_py=LC.sha256(Path(__file__)), cross_read_py=LC.sha256(CR_PY),
                         length_control_py=LC.sha256(LC_PY), rows_py=LC.sha256(LC.ROWS_PY)),
               versions=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                             numpy=np.__version__,
                             device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else a.device),
               seconds=round(time.time() - t0, 1))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    files.append("manifest.json")
    (out / "SHA256SUMS.txt").write_text("".join(f"{LC.sha256(out / n)}  {n}\n" for n in files))
    print(f"done: {a.writer} text, {a.reader} reader, no role prompt, {len(sel)} rows, finite {n_finite}, "
          f"G1 {'not run' if chk is None else ('PASS' if chk['passed'] else 'FAIL')}, {man['seconds']}s", flush=True)
    if chk is not None and not chk["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
