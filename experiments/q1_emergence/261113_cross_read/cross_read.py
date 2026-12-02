"""Cross-read (rules: THRESHOLDS.md). One stage's model reads another stage's stored replies (prompt ids + kept ids,
unchanged) and saves the mean over all kept tokens and over the first 16, at hidden states 0, 9, 17 and 23.
Forward passes only. The re-read and pooling code is ../261113_reply_length_control/length_control.py.

When reader and writer are the same stage, the full mean must reproduce the stored mean (pod A's C0 gate): check G1.

  python -I cross_read.py --reader sft --writer dpo --run /out/own_replies/dpo_full --out /out/cross_read/full/dpo_text__sft_reader
  python -I cross_read.py --reader sft --writer sft --run /out/own_replies/sft_full --out ... --limit 64     # G1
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
LC_PY = HERE.parent / "261113_reply_length_control/length_control.py"
CUT = "first16"
SAVED = ("full", CUT)


def load_lc():
    spec = importlib.util.spec_from_file_location("length_control", LC_PY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["length_control"] = mod
    spec.loader.exec_module(mod)
    return mod


def expected_finite(rows, cut_tokens):
    """G3: a full state is finite exactly on valid rows; a cut state exactly on valid rows with enough kept tokens."""
    valid = np.array([bool(r["valid"]) for r in rows])
    n_kept = np.array([len(r["kept_ids"]) for r in rows])
    return {"full": valid, CUT: valid & (n_kept >= cut_tokens)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True, choices=["sft", "dpo", "instruct"])
    ap.add_argument("--writer", required=True, choices=["sft", "dpo", "instruct"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import torch
    import transformers
    t0 = time.time()
    LC = load_lc()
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
    rows = [json.loads(line) for line in (run / "rows.jsonl").open()]
    sel = sorted(random.Random(0).sample(range(len(rows)), a.limit)) if a.limit else list(range(len(rows)))
    rows_sel = [rows[i] for i in sel]

    model, tok = LC.load_model(reader, a.device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    res = LC.extract_core(model, pad, rows_sel, a.batch_size, LC.STATES, log=lambda s: print(s, flush=True))

    want = expected_finite(rows_sel, LC.CUTS[CUT])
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

    chk = None
    if own:
        stored = np.load(run / "reply_mean_acts.npy", mmap_mode="r")
        gate_states = list(R.C0_GATE["layers"])
        stored_chk = np.stack([np.asarray(stored[sel, L]) for L in gate_states], 1)
        got = res["full"][:, [LC.STATES.index(L) for L in gate_states]]
        chk = LC.check(R, stored_chk, got, want["full"], gate_states)
        print("G1 check:", json.dumps({k: dict(min_cos=round(v["min_cos"], 5), median_cos=round(v["median_cos"], 5),
                                               median_rel_norm=round(v["median_rel_norm"], 5), passed=v["pass"])
                                       for k, v in chk["cells"].items()}), flush=True)
        (out / "check.json").write_text(json.dumps(chk, indent=1))
        files.append("check.json")

    (out / "keys.json").write_text(json.dumps(dict(row_index=sel, keys=[R.row_key(r) for r in rows_sel])))
    files.append("keys.json")
    man = dict(reader=a.reader, writer=a.writer, model=reader["repo"], revision=reader["revision"],
               writer_model=writer["repo"], writer_revision=writer["revision"], dtype="bfloat16",
               attn_implementation="sdpa", states=LC.STATES, saved=list(SAVED), cut_tokens=LC.CUTS[CUT],
               n_rows=len(sel), limit=a.limit, batch_size=a.batch_size, n_finite_rows=n_finite,
               own_check_passed=None if chk is None else chk["passed"],
               act_rows="row i is rows.jsonl line keys.json row_index[i]; NaN where invalid or shorter than the cut",
               inputs=dict(run=str(run), sha256={k: sums[k] for k in names}),
               code=dict(cross_read_py=LC.sha256(Path(__file__)), length_control_py=LC.sha256(LC_PY),
                         rows_py=LC.sha256(LC.ROWS_PY)),
               versions=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                             numpy=np.__version__,
                             device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else a.device),
               seconds=round(time.time() - t0, 1))
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    files.append("manifest.json")
    (out / "SHA256SUMS.txt").write_text("".join(f"{LC.sha256(out / n)}  {n}\n" for n in files))
    print(f"done: {a.writer} text, {a.reader} reader, {len(sel)} rows, finite {n_finite}, "
          f"G1 {'not run' if chk is None else ('PASS' if chk['passed'] else 'FAIL')}, {man['seconds']}s", flush=True)
    if chk is not None and not chk["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
