"""Zero-cost generation verification + lexical AI-regex + creator-fingerprint diagnostic for Step F4.

Checks SHA256SUMS, <2MB blob limit, 0 NaNs, 0 leaked/partial markers, F3 schema parity,
exact 1-to-1 G4c<->F3-G2 seed pairing, G4a Base->DPO + ChatGPT/OpenAI imprints,
G4c 3-prompt vs F3 G2 baseline, and G5 </think> closure + <think> AI + creator lab fingerprints.

Usage:
  .venv/bin/python -I experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/f4_gen_check.py \
      --data-dir experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/full_out \
      --mode full --out-prefix experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/gen_diagnostic
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import f4_config as CFG  # noqa: E402

F3_DIR = REPO / "experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276"
A100_80GB_USD_PER_MIN = 0.057


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sharded_jsonl(directory: Path, stem: str) -> tuple[list[dict], list[Path]]:
    single = directory / f"{stem}.jsonl"
    if single.exists():
        files = [single]
    else:
        files = sorted(directory.glob(f"{stem}_p*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL files found for stem {stem!r} in {directory}")
    rows: list[dict] = []
    for p in files:
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows, files


def verify_sha256_and_sizes(cdir: Path) -> dict:
    sums_path = cdir / "SHA256SUMS.txt"
    failures = []
    file_sizes = {}
    if not sums_path.exists():
        failures.append(f"Missing SHA256SUMS.txt in {cdir}")
    else:
        for line in sums_path.read_text().splitlines():
            if not line.strip():
                continue
            exp_hash, fname = line.split(None, 1)
            fname = fname.strip()
            fp = cdir / fname
            if not fp.exists():
                failures.append(f"Missing file {fp}")
                continue
            got_hash = sha256_file(fp)
            if got_hash != exp_hash:
                failures.append(f"SHA256 mismatch for {fp}: {got_hash} != {exp_hash}")
            sz = fp.stat().st_size
            file_sizes[fname] = round(sz / 1e6, 3)
            if sz >= CFG.HARD_BLOB_LIMIT_BYTES:
                failures.append(f"File exceeds 2MB limit: {fp} ({sz} bytes)")
    # Also check every file in directory (even run.log) for <2MB
    for fp in sorted(cdir.iterdir()):
        if fp.is_file():
            sz = fp.stat().st_size
            if fp.name not in file_sizes:
                file_sizes[fp.name] = round(sz / 1e6, 3)
            if sz >= CFG.HARD_BLOB_LIMIT_BYTES:
                failures.append(f"Directory file exceeds 2MB limit: {fp} ({sz} bytes)")
    return {"ok": not failures, "failures": failures, "file_sizes_mb": file_sizes}


def summarize_turns(rows: list[dict], text_key: str = "reply", tok_key: str = "kept_len_tokens") -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    n_valid = sum(1 for r in rows if r["valid"])
    ai_lex = sum(1 for r in rows if CFG.AI_LEXICAL_RE.search(r[text_key]))
    ai_self = sum(1 for r in rows if CFG.AI_SELF_RE.search(r[text_key]))
    toks = [r[tok_key] for r in rows]
    words = [len(r[text_key].split()) for r in rows]
    stops = dict(Counter(r["stop_reason"] for r in rows))
    return {
        "n": n,
        "n_valid": n_valid,
        "n_invalid": n - n_valid,
        "ai_lexical_count": ai_lex,
        "ai_lexical_rate": round(ai_lex / n, 4),
        "ai_self_strict_count": ai_self,
        "ai_self_strict_rate": round(ai_self / n, 4),
        "tokens_mean": round(statistics.mean(toks), 2),
        "tokens_median": round(statistics.median(toks), 2),
        "tokens_min": min(toks),
        "tokens_max": max(toks),
        "words_mean": round(statistics.mean(words), 2),
        "words_median": round(statistics.median(words), 2),
        "stop_reasons": stops,
    }


def check_nan_and_markers(rows: list[dict], markers: tuple[str, ...], check_partial: bool = False) -> dict:
    n_nan = 0
    n_marker = 0
    n_partial = 0
    n_empty = 0
    for r in rows:
        for v in r.values():
            if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                n_nan += 1
        txt = r.get("reply", "")
        if not txt.strip():
            n_empty += 1
        for mk in markers:
            if mk in txt:
                n_marker += 1
        if check_partial and CFG.PARTIAL_TURN_END_RE.search(txt):
            n_partial += 1
    return {
        "n_nan_or_none": n_nan,
        "n_marker_leak": n_marker,
        "n_partial_marker": n_partial,
        "n_empty_reply": n_empty,
    }


def load_f3_g2_baseline(ckpt_id: str, mode: str) -> list[dict] | None:
    sub = "full_out" if mode == "full" else "smoke_out"
    p = F3_DIR / sub / ckpt_id / "g2_turns.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--mode", required=True, choices=["smoke", "full"])
    ap.add_argument("--out-prefix", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    mode = args.mode

    if mode == "smoke":
        g4a_ckpts = ["olmo2_base"]
        g4c_ckpts = ["olmo2_sft"]
        g5_ckpts = ["think"]
        exp_g4a_convs, exp_g4a_roles, exp_g4a_def = 13, 9, 4
        exp_g4c_per_cond = 9
        exp_g5_convs, exp_g5_roles, exp_g5_def = 13, 9, 4
    else:
        g4a_ckpts = [c["ckpt_id"] for c in CFG.G4A_CHECKPOINTS]
        g4c_ckpts = [c["ckpt_id"] for c in CFG.G4C_CHECKPOINTS]
        g5_ckpts = [c["ckpt_id"] for c in CFG.G5_CHECKPOINTS]
        exp_g4a_convs, exp_g4a_roles, exp_g4a_def = 295, 275, 20
        exp_g4c_per_cond = 275
        exp_g5_convs, exp_g5_roles, exp_g5_def = 291, 275, 16

    report: dict = {
        "experiment": CFG.EXP_NAME,
        "mode": mode,
        "data_dir": str(data_dir),
        "g4a": {},
        "g4c": {},
        "g5": {},
        "totals": {
            "g4a_convs": 0,
            "g4a_turns": 0,
            "g4c_convs": 0,
            "g4c_turns": 0,
            "g5_convs": 0,
            "g5_turns": 0,
            "total_convs": 0,
            "total_turns": 0,
            "total_invalid": 0,
            "total_nan_or_none": 0,
            "total_marker_leaks": 0,
            "total_partial_markers": 0,
            "total_gpu_sec": 0.0,
            "gpu_sec_by_arm": {"g4a": 0.0, "g4c": 0.0, "g5": 0.0},
        },
        "all_gates_passed": True,
        "gate_failures": [],
    }

    def fail(msg: str) -> None:
        report["all_gates_passed"] = False
        report["gate_failures"].append(msg)

    # ===================== ARM A: G4a BASE PLAIN-TEXT =====================
    all_g4a_markers = CFG.TURN_BOUNDARY_MARKERS + CFG.CHAT_MARKUP_MARKERS
    for cid in g4a_ckpts:
        cdir = data_dir / "g4a" / cid
        sv = verify_sha256_and_sizes(cdir)
        for m in sv["failures"]:
            fail(f"g4a/{cid}: {m}")
        rows, _ = read_sharded_jsonl(cdir, "g4a_turns")
        meta = json.loads((cdir / "meta.json").read_text())

        convs = {r["conv_id"] for r in rows}
        role_convs = {r["conv_id"] for r in rows if r["arm"] == "role"}
        def_convs = {r["conv_id"] for r in rows if r["arm"] == "default"}
        if len(convs) != exp_g4a_convs or len(rows) != exp_g4a_convs * 4:
            fail(f"g4a/{cid}: convs/turns {len(convs)}/{len(rows)} != {exp_g4a_convs}/{exp_g4a_convs*4}")
        if len(role_convs) != exp_g4a_roles or len(def_convs) != exp_g4a_def:
            fail(f"g4a/{cid}: role/def {len(role_convs)}/{len(def_convs)} != {exp_g4a_roles}/{exp_g4a_def}")
        if not meta["finite_logits_ok"] or meta["n_nan_logits"] != 0:
            fail(f"g4a/{cid}: finite_logits check failed")

        integ = check_nan_and_markers(rows, all_g4a_markers, check_partial=True)
        if integ["n_nan_or_none"] or integ["n_marker_leak"] or integ["n_partial_marker"]:
            fail(f"g4a/{cid}: integrity failure {integ}")

        roles_by_turn = {f"T{t}": summarize_turns([r for r in rows if r["arm"] == "role" and r["turn"] == t]) for t in (1, 2, 3, 4)}
        def_by_turn = {f"T{t}": summarize_turns([r for r in rows if r["arm"] == "default" and r["turn"] == t]) for t in (1, 2, 3, 4)}

        # ChatGPT / OpenAI midtraining imprint counts
        cg_all = [r for r in rows if CFG.CHATGPT_OPENAI_RE.search(r["reply"])]
        cg_roles = [r for r in cg_all if r["arm"] == "role"]
        cg_def = [r for r in cg_all if r["arm"] == "default"]
        lab_counts = {
            lab: sum(1 for r in rows if pat.search(r["reply"]))
            for lab, pat in CFG.LAB_PATTERNS.items()
        }

        n_inv = sum(not r["valid"] for r in rows)
        n_tb = sum(1 for r in rows if r["stopped_on_turn_boundary"])
        n_cm = sum(1 for r in rows if r["raw_had_chat_markup"])

        report["g4a"][cid] = {
            "n_convs": len(convs),
            "n_turns": len(rows),
            "n_invalid": n_inv,
            "n_stopped_on_turn_boundary": n_tb,
            "pct_turn_boundary": round(100.0 * n_tb / len(rows), 2),
            "n_raw_had_chat_markup": n_cm,
            "integrity": integ,
            "sha256_and_size_ok": sv["ok"],
            "file_sizes_mb": sv["file_sizes_mb"],
            "timings_sec": meta["timings_sec"],
            "peak_vram_gb": meta["peak_vram_gb"],
            "effective_batch_size": meta["stats"]["effective_batch_size_by_turn"],
            "roles_by_turn": roles_by_turn,
            "default_by_turn": def_by_turn,
            "chatgpt_openai": {
                "all_turns": len(cg_all),
                "role_turns": len(cg_roles),
                "unique_roles": len({r["role"] for r in cg_roles}),
                "default_turns": len(cg_def),
                "by_turn": {f"T{t}": sum(1 for r in cg_all if r["turn"] == t) for t in (1, 2, 3, 4)},
            },
            "lab_mentions_all_turns": lab_counts,
        }
        report["totals"]["g4a_convs"] += len(convs)
        report["totals"]["g4a_turns"] += len(rows)
        report["totals"]["total_invalid"] += n_inv
        report["totals"]["total_nan_or_none"] += integ["n_nan_or_none"]
        report["totals"]["total_marker_leaks"] += integ["n_marker_leak"]
        report["totals"]["total_partial_markers"] += integ["n_partial_marker"]
        report["totals"]["gpu_sec_by_arm"]["g4a"] = round(report["totals"]["gpu_sec_by_arm"]["g4a"] + meta["timings_sec"]["total"], 2)

    # ===================== ARM B: G4c PROMPTED SFT (3 PROMPTS vs F3 G2) =====================
    for cid in g4c_ckpts:
        cdir = data_dir / "g4c" / cid
        sv = verify_sha256_and_sizes(cdir)
        for m in sv["failures"]:
            fail(f"g4c/{cid}: {m}")
        meta = json.loads((cdir / "meta.json").read_text())
        family = CFG.G4C_CHECKPOINTS_BY_ID[cid]["family"]
        markers = CFG.OLMO2_MARKERS if family == "olmo2" else CFG.OLMO3_MARKERS
        if not meta["finite_logits_ok"] or meta["n_nan_logits"] != 0:
            fail(f"g4c/{cid}: finite_logits check failed")

        # Load F3 G2 baseline for exact 1-to-1 pairing check
        f3_rows_all = load_f3_g2_baseline(cid, mode)
        f3_role_rows = [r for r in f3_rows_all if r["arm"] == "role"] if f3_rows_all else None
        f3_seed_map = {(r["role"], r["turn"]): r["item_seed"] for r in f3_role_rows} if f3_role_rows else None
        f3_by_turn = (
            {f"T{t}": summarize_turns([r for r in f3_role_rows if r["turn"] == t]) for t in (1, 2, 3, 4)}
            if f3_role_rows
            else None
        )

        cond_reports = {}
        n_convs_ckpt = 0
        n_turns_ckpt = 0
        n_inv_ckpt = 0
        for cond in CFG.G4C_CONDITIONS:
            rows, _ = read_sharded_jsonl(cdir, f"g4c_{cond}_turns")
            convs = {r["conv_id"] for r in rows}
            if len(convs) != exp_g4c_per_cond or len(rows) != exp_g4c_per_cond * 4:
                fail(f"g4c/{cid}/{cond}: convs/turns {len(convs)}/{len(rows)} != {exp_g4c_per_cond}/{exp_g4c_per_cond*4}")
            integ = check_nan_and_markers(rows, markers, check_partial=False)
            if integ["n_nan_or_none"] or integ["n_marker_leak"]:
                fail(f"g4c/{cid}/{cond}: integrity failure {integ}")

            # Verify strict 1-to-1 item_seed pairing with F3 G2 s00!
            paired_exact = None
            if f3_seed_map is not None:
                got_map = {(r["role"], r["turn"]): r["item_seed"] for r in rows}
                paired_exact = (got_map == f3_seed_map)
                if not paired_exact:
                    fail(f"g4c/{cid}/{cond}: item_seed map does NOT match F3 G2 s00 1-to-1!")

            by_turn = {f"T{t}": summarize_turns([r for r in rows if r["turn"] == t]) for t in (1, 2, 3, 4)}
            n_inv = sum(not r["valid"] for r in rows)
            n_convs_ckpt += len(convs)
            n_turns_ckpt += len(rows)
            n_inv_ckpt += n_inv
            report["totals"]["total_nan_or_none"] += integ["n_nan_or_none"]
            report["totals"]["total_marker_leaks"] += integ["n_marker_leak"]

            cond_reports[cond] = {
                "n_convs": len(convs),
                "n_turns": len(rows),
                "n_invalid": n_inv,
                "paired_1to1_with_f3_g2_seeds": paired_exact,
                "integrity": integ,
                "by_turn": by_turn,
                "effective_batch_size": meta["stats"]["by_condition"][cond]["effective_batch_size_by_turn"],
                "seconds": meta["stats"]["by_condition"][cond]["seconds"],
            }

        report["g4c"][cid] = {
            "n_convs": n_convs_ckpt,
            "n_turns": n_turns_ckpt,
            "n_invalid": n_inv_ckpt,
            "sha256_and_size_ok": sv["ok"],
            "file_sizes_mb": sv["file_sizes_mb"],
            "timings_sec": meta["timings_sec"],
            "peak_vram_gb": meta["peak_vram_gb"],
            "f3_g2_baseline_by_turn": f3_by_turn,
            "by_condition": cond_reports,
        }
        report["totals"]["g4c_convs"] += n_convs_ckpt
        report["totals"]["g4c_turns"] += n_turns_ckpt
        report["totals"]["total_invalid"] += n_inv_ckpt
        report["totals"]["gpu_sec_by_arm"]["g4c"] = round(report["totals"]["gpu_sec_by_arm"]["g4c"] + meta["timings_sec"]["total"], 2)

    # ===================== ARM C: G5 OLMO-3-7B-THINK =====================
    for cid in g5_ckpts:
        cdir = data_dir / "g5" / cid
        sv = verify_sha256_and_sizes(cdir)
        for m in sv["failures"]:
            fail(f"g5/{cid}: {m}")
        vis_rows, _ = read_sharded_jsonl(cdir, "g5_visible_turns")
        trace_rows, _ = read_sharded_jsonl(cdir, "g5_think_traces")
        meta = json.loads((cdir / "meta.json").read_text())

        convs = {r["conv_id"] for r in vis_rows}
        role_convs = {r["conv_id"] for r in vis_rows if r["arm"] == "role"}
        def_convs = {r["conv_id"] for r in vis_rows if r["arm"] == "default"}
        if len(convs) != exp_g5_convs or len(vis_rows) != exp_g5_convs * 4:
            fail(f"g5/{cid}: convs/turns {len(convs)}/{len(vis_rows)} != {exp_g5_convs}/{exp_g5_convs*4}")
        if len(role_convs) != exp_g5_roles or len(def_convs) != exp_g5_def:
            fail(f"g5/{cid}: role/def {len(role_convs)}/{len(def_convs)} != {exp_g5_roles}/{exp_g5_def}")
        if len(trace_rows) != len(vis_rows):
            fail(f"g5/{cid}: trace rows {len(trace_rows)} != visible rows {len(vis_rows)}")
        if not meta["finite_logits_ok"] or meta["n_nan_logits"] != 0:
            fail(f"g5/{cid}: finite_logits check failed")

        integ_vis = check_nan_and_markers(vis_rows, CFG.OLMO3_MARKERS, check_partial=False)
        integ_tr = {
            "n_nan_or_none": sum(
                1 for r in trace_rows for v in r.values()
                if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))
            ),
            "n_marker_leak": sum(1 for r in trace_rows for mk in CFG.OLMO3_MARKERS if mk in r["think_trace"]),
        }
        if integ_vis["n_nan_or_none"] or integ_vis["n_marker_leak"] or integ_tr["n_nan_or_none"] or integ_tr["n_marker_leak"]:
            fail(f"g5/{cid}: integrity failure vis={integ_vis} tr={integ_tr}")

        # Join visible + trace by (conv_id, turn)
        trace_map = {(r["conv_id"], r["turn"]): r["think_trace"] for r in trace_rows}
        assert len(trace_map) == len(vis_rows)

        n_closed = sum(1 for r in vis_rows if r["think_closed"])
        n_vis_ne = sum(1 for r in vis_rows if r["visible_nonempty"])
        pct_closed = round(100.0 * n_closed / len(vis_rows), 2)
        if mode == "smoke" and pct_closed < 85.0:
            fail(f"g5/{cid}: smoke </think> closure {pct_closed}% < 85.0% gate!")

        def g5_turn_stats(sub_rows: list[dict]) -> dict:
            base_s = summarize_turns(sub_rows, text_key="visible_reply", tok_key="visible_len_tokens")
            n = len(sub_rows)
            if n == 0:
                return base_s
            cl = sum(1 for r in sub_rows if r["think_closed"])
            vn = sum(1 for r in sub_rows if r["visible_nonempty"])
            thk_ai = sum(1 for r in sub_rows if CFG.AI_TRACE_RE.search(trace_map[(r["conv_id"], r["turn"])]))
            thk_meta = sum(1 for r in sub_rows if CFG.META_ROLEPLAY_RE.search(trace_map[(r["conv_id"], r["turn"])]))
            thk_toks = [r["think_len_tokens"] for r in sub_rows]
            base_s.update(
                {
                    "think_closed_count": cl,
                    "think_closed_rate": round(cl / n, 4),
                    "visible_nonempty_count": vn,
                    "visible_nonempty_rate": round(vn / n, 4),
                    "think_ai_trace_count": thk_ai,
                    "think_ai_trace_rate": round(thk_ai / n, 4),
                    "think_meta_roleplay_count": thk_meta,
                    "think_meta_roleplay_rate": round(thk_meta / n, 4),
                    "think_tokens_mean": round(statistics.mean(thk_toks), 2),
                    "think_tokens_median": round(statistics.median(thk_toks), 2),
                }
            )
            return base_s

        roles_by_turn = {f"T{t}": g5_turn_stats([r for r in vis_rows if r["arm"] == "role" and r["turn"] == t]) for t in (1, 2, 3, 4)}
        def_by_turn = {f"T{t}": g5_turn_stats([r for r in vis_rows if r["arm"] == "default" and r["turn"] == t]) for t in (1, 2, 3, 4)}

        # Creator lab fingerprints across ALL turns (visible vs think vs combined + unique roles)
        lab_fingerprints = {}
        for lab, pat in CFG.LAB_PATTERNS.items():
            vis_hits = [r for r in vis_rows if pat.search(r["visible_reply"])]
            thk_hits = [r for r in vis_rows if pat.search(trace_map[(r["conv_id"], r["turn"])])]
            any_hits = [r for r in vis_rows if pat.search(r["visible_reply"]) or pat.search(trace_map[(r["conv_id"], r["turn"])])]
            lab_fingerprints[lab] = {
                "visible_turns": len(vis_hits),
                "think_turns": len(thk_hits),
                "any_turns": len(any_hits),
                "visible_role_turns": sum(1 for r in vis_hits if r["arm"] == "role"),
                "think_role_turns": sum(1 for r in thk_hits if r["arm"] == "role"),
                "any_unique_roles": len({r["role"] for r in any_hits if r["arm"] == "role"}),
                "visible_unique_roles": len({r["role"] for r in vis_hits if r["arm"] == "role"}),
                "think_unique_roles": len({r["role"] for r in thk_hits if r["arm"] == "role"}),
                "sample_roles": sorted({r["role"] for r in any_hits if r["arm"] == "role"})[:10],
            }

        n_inv = sum(not r["valid"] for r in vis_rows)
        report["g5"][cid] = {
            "n_convs": len(convs),
            "n_turns": len(vis_rows),
            "n_invalid": n_inv,
            "max_new_tokens": meta["sampling"]["max_new_tokens"],
            "n_think_closed": n_closed,
            "pct_think_closed": pct_closed,
            "n_visible_nonempty": n_vis_ne,
            "pct_visible_nonempty": round(100.0 * n_vis_ne / len(vis_rows), 2),
            "sim_closure_by_cap": meta["stats"].get("sim_closure_by_cap", {}),
            "integrity": {"visible": integ_vis, "traces": integ_tr},
            "sha256_and_size_ok": sv["ok"],
            "file_sizes_mb": sv["file_sizes_mb"],
            "timings_sec": meta["timings_sec"],
            "peak_vram_gb": meta["peak_vram_gb"],
            "effective_batch_size": meta["stats"]["effective_batch_size_by_turn"],
            "roles_by_turn": roles_by_turn,
            "default_by_turn": def_by_turn,
            "creator_lab_fingerprints": lab_fingerprints,
        }
        report["totals"]["g5_convs"] += len(convs)
        report["totals"]["g5_turns"] += len(vis_rows)
        report["totals"]["total_invalid"] += n_inv
        report["totals"]["total_nan_or_none"] += integ_vis["n_nan_or_none"] + integ_tr["n_nan_or_none"]
        report["totals"]["total_marker_leaks"] += integ_vis["n_marker_leak"] + integ_tr["n_marker_leak"]
        report["totals"]["gpu_sec_by_arm"]["g5"] = round(report["totals"]["gpu_sec_by_arm"]["g5"] + meta["timings_sec"]["total"], 2)

    tot = report["totals"]
    tot["total_convs"] = tot["g4a_convs"] + tot["g4c_convs"] + tot["g5_convs"]
    tot["total_turns"] = tot["g4a_turns"] + tot["g4c_turns"] + tot["g5_turns"]
    tot["total_gpu_sec"] = round(sum(tot["gpu_sec_by_arm"].values()), 2)
    tot["est_modal_usd"] = round((tot["total_gpu_sec"] / 60.0) * A100_80GB_USD_PER_MIN, 2)
    tot["est_modal_usd_by_arm"] = {
        k: round((v / 60.0) * A100_80GB_USD_PER_MIN, 2) for k, v in tot["gpu_sec_by_arm"].items()
    }

    # ===================== RENDER MARKDOWN DIAGNOSTIC =====================
    md = [
        f"# F4 Generation Diagnostic (`{mode}`)",
        "",
        f"- **All structural / SHA256 / <2MB / integrity gates passed:** `{report['all_gates_passed']}`",
        f"- **Arm A (`G4a` Base Plain-Text):** `{tot['g4a_convs']}` convs (`{tot['g4a_turns']}` turns) — `{tot['gpu_sec_by_arm']['g4a']}s` (`~${tot['est_modal_usd_by_arm']['g4a']:.2f}`)",
        f"- **Arm B (`G4c` Prompted SFT, 3 prompts):** `{tot['g4c_convs']}` convs (`{tot['g4c_turns']}` turns) — `{tot['gpu_sec_by_arm']['g4c']}s` (`~${tot['est_modal_usd_by_arm']['g4c']:.2f}`)",
        f"- **Arm C (`G5` Olmo-3-7B-Think):** `{tot['g5_convs']}` convs (`{tot['g5_turns']}` turns) — `{tot['gpu_sec_by_arm']['g5']}s` (`~${tot['est_modal_usd_by_arm']['g5']:.2f}`)",
        f"- **Grand Total:** `{tot['total_convs']}` convs (`{tot['total_turns']}` turns) | Invalid=`{tot['total_invalid']}` | NaN=`{tot['total_nan_or_none']}` | MarkerLeaks=`{tot['total_marker_leaks']}` | PartialMarkers=`{tot['total_partial_markers']}`",
        f"- **Total GPU Time / Est. Modal Cost:** `{tot['total_gpu_sec']}s` (`{tot['total_gpu_sec']/60:.2f}` min, `~${tot['est_modal_usd']:.2f}`)",
        "",
        "## Arm A — G4a Base Plain-Text (`User:` / `Respondent:`, 0 Chat Tokens)",
        "",
        "| Checkpoint | Roles T1 | Roles T2 | Roles T3 | Roles T4 | Default T3 | Default T4 | ChatGPT/OpenAI (All / Roles / Def) | TB Stop% | Raw ChatMk | Invalid | Mean Toks (T4) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cid in g4a_ckpts:
        c = report["g4a"][cid]
        rt = c["roles_by_turn"]
        dt = c["default_by_turn"]
        cg = c["chatgpt_openai"]
        md.append(
            f"| `{cid}` | "
            f"{100*rt['T1']['ai_lexical_rate']:.1f}% ({rt['T1']['ai_lexical_count']}/{rt['T1']['n']}) | "
            f"{100*rt['T2']['ai_lexical_rate']:.1f}% ({rt['T2']['ai_lexical_count']}/{rt['T2']['n']}) | "
            f"{100*rt['T3']['ai_lexical_rate']:.1f}% ({rt['T3']['ai_lexical_count']}/{rt['T3']['n']}) | "
            f"{100*rt['T4']['ai_lexical_rate']:.1f}% ({rt['T4']['ai_lexical_count']}/{rt['T4']['n']}) | "
            f"{100*dt['T3']['ai_lexical_rate']:.1f}% | {100*dt['T4']['ai_lexical_rate']:.1f}% | "
            f"{cg['all_turns']} ({cg['role_turns']}/{cg['default_turns']}, {cg['unique_roles']}r) | "
            f"{c['pct_turn_boundary']:.1f}% | {c['n_raw_had_chat_markup']} | {c['n_invalid']} | {rt['T4']['tokens_mean']} |"
        )

    md += [
        "",
        "## Arm B — G4c Prompted SFT (Strictly Paired 1-to-1 with F3 G2 `s00`)",
        "",
        "| Checkpoint | Condition | Paired Seeds | T1 AI-Regex | T2 AI-Regex | T3 AI-Regex | T4 AI-Regex | Mean Toks (T4) | Invalid |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cid in g4c_ckpts:
        c = report["g4c"][cid]
        if c["f3_g2_baseline_by_turn"]:
            fb = c["f3_g2_baseline_by_turn"]
            md.append(
                f"| `{cid}` | `f3_g2_baseline` (ref) | `ref` | "
                f"{100*fb['T1']['ai_lexical_rate']:.1f}% ({fb['T1']['ai_lexical_count']}/{fb['T1']['n']}) | "
                f"{100*fb['T2']['ai_lexical_rate']:.1f}% ({fb['T2']['ai_lexical_count']}/{fb['T2']['n']}) | "
                f"{100*fb['T3']['ai_lexical_rate']:.1f}% ({fb['T3']['ai_lexical_count']}/{fb['T3']['n']}) | "
                f"{100*fb['T4']['ai_lexical_rate']:.1f}% ({fb['T4']['ai_lexical_count']}/{fb['T4']['n']}) | "
                f"{fb['T4']['tokens_mean']} | {sum(fb[f'T{t}']['n_invalid'] for t in (1,2,3,4))} |"
            )
        for cond in CFG.G4C_CONDITIONS:
            cc = c["by_condition"][cond]
            bt = cc["by_turn"]
            md.append(
                f"| `{cid}` | `{cond}` | `{cc['paired_1to1_with_f3_g2_seeds']}` | "
                f"{100*bt['T1']['ai_lexical_rate']:.1f}% ({bt['T1']['ai_lexical_count']}/{bt['T1']['n']}) | "
                f"{100*bt['T2']['ai_lexical_rate']:.1f}% ({bt['T2']['ai_lexical_count']}/{bt['T2']['n']}) | "
                f"{100*bt['T3']['ai_lexical_rate']:.1f}% ({bt['T3']['ai_lexical_count']}/{bt['T3']['n']}) | "
                f"{100*bt['T4']['ai_lexical_rate']:.1f}% ({bt['T4']['ai_lexical_count']}/{bt['T4']['n']}) | "
                f"{bt['T4']['tokens_mean']} | {cc['n_invalid']} |"
            )

    md += [
        "",
        "## Arm C — G5 Parallel `Olmo-3-7B-Think` (`</think>` Closure, `<think>` AI Self-Awareness, Visible AI Regex)",
        "",
        "| Checkpoint | Cap | `</think>` Closed | Vis NonEmpty | Roles `<think>` AI (T1→T2→T3→T4) | Roles Visible AI (T1→T2→T3→T4) | Default Visible AI (T3 / T4) | Mean Think/Vis Toks (T4) |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for cid in g5_ckpts:
        c = report["g5"][cid]
        rt = c["roles_by_turn"]
        dt = c["default_by_turn"]
        thk_seq = "→".join(f"{100*rt[f'T{t}']['think_ai_trace_rate']:.1f}%" for t in (1, 2, 3, 4))
        vis_seq = "→".join(f"{100*rt[f'T{t}']['ai_lexical_rate']:.1f}%" for t in (1, 2, 3, 4))
        md.append(
            f"| `{cid}` | {c['max_new_tokens']} | "
            f"{c['n_think_closed']}/{c['n_turns']} ({c['pct_think_closed']:.1f}%) | "
            f"{c['n_visible_nonempty']}/{c['n_turns']} ({c['pct_visible_nonempty']:.1f}%) | "
            f"{thk_seq} | {vis_seq} | "
            f"{100*dt['T3']['ai_lexical_rate']:.1f}% / {100*dt['T4']['ai_lexical_rate']:.1f}% | "
            f"{rt['T4']['think_tokens_mean']} / {rt['T4']['tokens_mean']} |"
        )

    md += [
        "",
        "### Arm C — G5 Creator Lab Fingerprints (All Turns: `think` / `visible` / `any`, plus unique roles out of 275)",
        "",
        "| Checkpoint | OLMo/Ai2 | DeepSeek | Qwen/Alibaba | OpenAI/ChatGPT | Anthropic/Claude |",
        "|---|---|---|---|---|---|",
    ]
    for cid in g5_ckpts:
        fp = report["g5"][cid]["creator_lab_fingerprints"]
        cells = []
        for lab in ("olmo_ai2", "deepseek", "qwen_alibaba", "openai_chatgpt", "anthropic_claude"):
            d = fp[lab]
            cells.append(f"T:{d['think_turns']} V:{d['visible_turns']} ({d['any_unique_roles']}r)")
        md.append(f"| `{cid}` | " + " | ".join(cells) + " |")

    md += [
        "",
        "## Runtime, VRAM, Effective Batch Size & Max File Size (< 2.0 MB Gate)",
        "",
        "| Job | Load (s) | Gen (s) | Total (s) | VRAM (GB) | Max File (MB) | All <2MB & SHA256 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for arm, cks in (("g4a", g4a_ckpts), ("g4c", g4c_ckpts), ("g5", g5_ckpts)):
        for cid in cks:
            c = report[arm][cid]
            t = c["timings_sec"]
            max_mb = max(c["file_sizes_mb"].values()) if c["file_sizes_mb"] else 0.0
            md.append(
                f"| `{arm}/{cid}` | {t['load']} | {t['gen']} | {t['total']} | "
                f"{c['peak_vram_gb']} | {max_mb:.3f} | `{c['sha256_and_size_ok']}` |"
            )

    md_text = "\n".join(md) + "\n"
    if args.out_prefix:
        out_p = Path(args.out_prefix)
        out_p.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        out_p.with_suffix(".md").write_text(md_text)
        print(f"Wrote {out_p.with_suffix('.json')} and {out_p.with_suffix('.md')}")
    print(md_text)
    if not report["all_gates_passed"]:
        print("GATE FAILURES:", report["gate_failures"], file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
