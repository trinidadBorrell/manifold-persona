"""Live GPU verification (and optional full-pass fallback) of OLMo-2 base reader on all 30 cells
(2 sets x 3 formats x 5 writers) for Task G3: OLMo-2 Base-Subtracted Self Entropy (D).

Mirrors 261127_olmo3_self_base/olmo3_self_base.py and imports the pinned OLMo-2 Self code
(261113_self_entropy/{self_common,self_read}.py and 261114_self_formats/formats_read.py) unchanged.

Never overwrites any existing folder on /out: writes strictly under /out/g3_olmo2_self_base/{smoke,full}/.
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
SELF2 = Q / "261113_self_entropy"
FMT2 = Q / "261114_self_formats"

OUT = "g3_olmo2_self_base"
SETS = ("result", "repeat")
FORMATS = ("assistant", "user", "plain")
WRITERS = ("sft", "dpo", "instruct", "x", "y")
READER = "base"
PINNED_REPO = "allenai/OLMo-2-1124-7B"
PINNED_REV = "7df9a82518afdecae4e8c026b27adccc8c1f0032"
PINNED_TOK_SHA = "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca"
EOS = "<|endoftext|>"
MARKUP = ("<|user|>", "<|assistant|>", "<|system|>", "<|im_start|>", "<|im_end|>")
C2_TOL = 0.02

PINNED_CODE = {
    SELF2 / "self_common.py": "34b42ddd667eda2b751b4c3f5e15f67f8db095e034c77e1404ca66162969562b",
    SELF2 / "self_read.py": "325fa0365feaa8a04e4f6694ac23642e88ba33c8ac54c5cf533ced1552c5e80f",
    FMT2 / "formats_read.py": "d57b9a8c3763d315e1ab2645e3b853e7d6874ab1d5f2a6c55829a583cb3d88df",
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_mod(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_pins():
    bad = [str(p) for p, h in PINNED_CODE.items() if not p.exists() or sha256(p) != h]
    if bad:
        raise SystemExit(f"pinned code missing or changed: {bad}")


def stored_cell_dir(root, set_name, fmt, writer):
    if fmt == "assistant":
        return Path(root) / "self_entropy" / "full" / "read" / f"{set_name}_chat" / f"{writer}_text__base_reader"
    return Path(root) / "self_formats" / "full" / "read" / set_name / fmt / f"{writer}_text__base_reader"


def build_cell_inputs(C, SR, FR, tok, set_name, fmt, writer, rows, bank):
    """Build exact (prompt_ids, reply_ids) for base reader and enforce G1 invariants."""
    eos = tok.eos_token_id
    if tok.eos_token != EOS:
        raise SystemExit(f"unexpected eos token: {tok.eos_token!r}")
    out = []
    if fmt == "assistant":
        for r in rows:
            q = bank[r["question"]]
            p, rep = SR.build_input(C, tok, writer, READER, "chat", r, q)
            want_ids, want_text = C.chat_prompt(tok, READER, q)
            if p != want_ids:
                raise SystemExit(f"G1: assistant prompt mismatch on {set_name} {writer} q{r['question']}")
            decoded = tok.decode(p, skip_special_tokens=False)
            if decoded != want_text:
                raise SystemExit(f"G1: assistant decoded prefix mismatch: {decoded!r}")
            if not p or p[0] != eos or (p + rep).count(eos) != 1:
                raise SystemExit(f"G1: EOS count != 1 on {set_name} assistant {writer} q{r['question']}")
            out.append((p, rep))
    else:
        pre, pre_text = FR.prefix(C, tok, fmt)
        decoded = tok.decode(pre, skip_special_tokens=False)
        if decoded != pre_text:
            raise SystemExit(f"G1: {fmt} decoded prefix mismatch: {decoded!r} != {pre_text!r}")
        if fmt == "plain" and (pre_text != EOS or any(m in pre_text for m in MARKUP)):
            raise SystemExit(f"G1: plain prefix invalid: {pre_text!r}")
        if fmt == "user" and pre_text != "<|endoftext|><|user|>\n":
            raise SystemExit(f"G1: user prefix invalid: {pre_text!r}")
        for r in rows:
            rep = FR.reply_ids(C, tok, writer, r)
            if not pre or pre[0] != eos or (pre + rep).count(eos) != 1:
                raise SystemExit(f"G1: EOS count != 1 on {set_name} {fmt} {writer} q{r['question']}")
            out.append((pre, rep))
    return out


def render_shown(tok, set_name, fmt, writer, key, inp, live_mean, stored_mean):
    diff_str = f"{abs(live_mean - stored_mean):.6f}" if stored_mean is not None else "n/a"
    st_str = f"{stored_mean:.5f}" if stored_mean is not None else "n/a"
    return (
        f"===== {set_name} | {fmt} | {writer} text | base reader | {key} | "
        f"n_prompt={len(inp[0])} n_reply={len(inp[1])} | "
        f"live_H={live_mean:.5f} stored_H={st_str} |diff|={diff_str} =====\n"
        f"{tok.decode(inp[0], skip_special_tokens=False)}[[REPLY]]"
        f"{tok.decode(inp[1], skip_special_tokens=False)}<<END>>\n\n"
    )


def run_verify(root, mode, limit, show, batch_size, device):
    check_pins()
    C = load_mod("self_common", SELF2 / "self_common.py")
    SR = load_mod("self_read", SELF2 / "self_read.py")
    FR = load_mod("formats_read", FMT2 / "formats_read.py")

    t0 = time.time()
    model, tok, entry = C.load_model(READER, root, device)
    if (entry["repo"], entry["revision"], entry["tokenizer_json_sha256"]) != (PINNED_REPO, PINNED_REV, PINNED_TOK_SHA):
        raise SystemExit(f"model pin mismatch: {entry}")
    if getattr(model.config, "_commit_hash", None) != PINNED_REV:
        raise SystemExit(f"loaded commit hash mismatch: {getattr(model.config, '_commit_hash', None)}")

    bank = C.bank()
    out_dir = Path(root) / OUT / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    cell_records = []
    shown_chunks = []
    overall_max_row_diff = 0.0
    overall_max_tok_diff = 0.0
    total_rows = 0
    total_tokens = 0
    all_passed = True

    for s in SETS:
        chat_set = f"{s}_chat"
        for f in FORMATS:
            for w in WRITERS:
                tc = time.time()
                rows, src = SR.source_rows(C, root, "full", chat_set, w, limit if mode == "smoke" else 0)
                inputs = build_cell_inputs(C, SR, FR, tok, s, f, w, rows, bank)
                vals = SR.read_core(model, C.pad_id(tok), inputs, batch_size,
                                    log=lambda m, s=s, f=f, w=w: print(f"{s}/{f}/{w}: {m}", flush=True))
                n_tokens = [len(x[1]) for x in inputs]
                SR.check_values(rows, n_tokens, vals)

                sd = stored_cell_dir(root, s, f, w)
                stored_sums = C.check_sums(sd, ["tokens.npz", "keys.json", "manifest.json"])
                kj = json.loads((sd / "keys.json").read_text())
                z = np.load(sd / "tokens.npz")
                s_off, s_ent = z["offsets"], z["entropy"]

                row_diffs = []
                tok_diffs = []
                stored_means = []
                live_means = []
                for i, (r, n_tok, (l_ent, _)) in enumerate(zip(rows, n_tokens, vals)):
                    if kj["keys"][i] != src["keys"][i]:
                        raise SystemExit(f"key mismatch on {s} {f} {w} row {i}: {kj['keys'][i]} != {src['keys'][i]}")
                    st_slice = s_ent[s_off[i]:s_off[i + 1]]
                    if len(st_slice) != n_tok:
                        raise SystemExit(f"token length mismatch on {s} {f} {w} row {i}: {len(st_slice)} != {n_tok}")
                    if n_tok > 0:
                        lm = float(l_ent.mean())
                        sm = float(st_slice.mean())
                        rd = abs(lm - sm)
                        td = float(np.max(np.abs(l_ent - st_slice)))
                        row_diffs.append(rd)
                        tok_diffs.append(td)
                        live_means.append(lm)
                        stored_means.append(sm)
                    else:
                        live_means.append(float("nan"))
                        stored_means.append(float("nan"))

                max_rd = max(row_diffs) if row_diffs else 0.0
                mean_rd = float(np.mean(row_diffs)) if row_diffs else 0.0
                max_td = max(tok_diffs) if tok_diffs else 0.0
                passed = bool(max_rd <= C2_TOL)
                overall_max_row_diff = max(overall_max_row_diff, max_rd)
                overall_max_tok_diff = max(overall_max_tok_diff, max_td)
                all_passed = all_passed and passed
                total_rows += len(rows)
                total_tokens += int(sum(n_tokens))

                if mode == "full":
                    cd = out_dir / "read" / s / f / f"{w}_text__base_reader"
                    cd.mkdir(parents=True, exist_ok=True)
                    offsets = np.concatenate([[0], np.cumsum(n_tokens)]).astype(np.int64)
                    np.savez(cd / "tokens.npz",
                             entropy=np.concatenate([v[0] for v in vals]).astype(np.float32),
                             surprise=np.concatenate([v[1] for v in vals]).astype(np.float32),
                             offsets=offsets)
                    C.write_json(cd / "keys.json",
                                 dict(keys=src["keys"], valid=[bool(r["valid"]) for r in rows], n_tokens=n_tokens))
                    man = dict(set=s, format=f, writer=w, reader=READER, model=PINNED_REPO, revision=PINNED_REV,
                               dtype="bfloat16", attn_implementation="sdpa", n_rows=len(rows),
                               n_valid=int(sum(bool(r["valid"]) for r in rows)), n_tokens=int(offsets[-1]),
                               source=dict(set=chat_set, run=src["run"], sha256=src["sha256"]),
                               versions=C.versions(device), seconds=round(time.time() - tc, 2))
                    C.write_json(cd / "manifest.json", man)
                    C.write_sums(cd, ["tokens.npz", "keys.json", "manifest.json"])

                n_show = show if s == "result" else min(1, show)
                valid_idx = [i for i, r in enumerate(rows) if r["valid"]][:n_show]
                for i in valid_idx:
                    shown_chunks.append(
                        render_shown(tok, s, f, w, src["keys"][i], inputs[i], live_means[i], stored_means[i])
                    )

                rec = dict(
                    set=s, format=f, writer=w, n_rows=len(rows), n_valid=int(sum(bool(r["valid"]) for r in rows)),
                    n_tokens=int(sum(n_tokens)), mean_reply_tokens=round(float(np.mean(n_tokens)), 2),
                    max_abs_row_mean_diff=max_rd, mean_abs_row_mean_diff=mean_rd,
                    max_abs_token_diff=max_td, tol=C2_TOL, passed=passed,
                    stored_cell=str(sd), stored_sha256=stored_sums,
                    source_rows_sha256=src["sha256"]["rows.jsonl"],
                    seconds=round(time.time() - tc, 2),
                )
                cell_records.append(rec)
                print(f"VERIFY {s}/{f}/{w}: rows={len(rows)} tokens={sum(n_tokens)} "
                      f"max_row_diff={max_rd:.6f} max_tok_diff={max_td:.6f} "
                      f"({'PASS' if passed else 'FAIL'})", flush=True)

    summary = dict(
        task="Wave 2 Task G3: OLMo-2 Base-Subtracted Self Entropy (D) live verification",
        mode=mode,
        limit=limit if mode == "smoke" else 0,
        model=PINNED_REPO,
        revision=PINNED_REV,
        tokenizer_json_sha256=PINNED_TOK_SHA,
        dtype="bfloat16",
        attn_implementation="sdpa",
        g1_passed=True,
        c3_zero_nans=True,
        c2_tol=C2_TOL,
        n_cells=len(cell_records),
        total_rows=total_rows,
        total_tokens=total_tokens,
        overall_max_abs_row_mean_diff=overall_max_row_diff,
        overall_max_abs_token_diff=overall_max_tok_diff,
        all_30_cells_reproduced_stored=all_passed,
        versions=C.versions(device),
        code_hashes={p.name: sha256(p) for p in PINNED_CODE} | {"olmo2_self_base_verify.py": sha256(Path(__file__))},
        seconds=round(time.time() - t0, 2),
        cells=cell_records,
    )
    if shown_chunks:
        (out_dir / "smoke_inputs.txt").write_text("".join(shown_chunks))
    C.write_json(out_dir / f"{mode}_verify.json", summary)
    sum_files = [f"{mode}_verify.json"] + (["smoke_inputs.txt"] if shown_chunks else [])
    C.write_sums(out_dir, sum_files)
    print(f"\nDONE {mode}: {len(cell_records)} cells, {total_rows} rows, {total_tokens} tokens, "
          f"overall max_row_diff={overall_max_row_diff:.6f} nats, max_tok_diff={overall_max_tok_diff:.6f} nats, "
          f"passed={all_passed}, {summary['seconds']}s", flush=True)
    if not all_passed:
        raise SystemExit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/out")
    ap.add_argument("--mode", default="smoke", choices=("smoke", "full"))
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--show", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    run_verify(a.root, a.mode, a.limit, a.show, a.batch_size, a.device)


if __name__ == "__main__":
    main()
