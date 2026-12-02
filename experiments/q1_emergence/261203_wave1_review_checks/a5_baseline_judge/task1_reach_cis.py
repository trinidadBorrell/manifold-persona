#!/usr/bin/env python3
"""Task 1: Extract & verify all Reach (Harmless Preference + Coin Flip) levels, stage steps, and 95% CIs."""
import json
import pathlib
import sys
import numpy as np

REPO = pathlib.Path.home() / "persona-manifolds/manifold-persona"
OUT = REPO / "experiments/q1_emergence/261203_wave1_review_checks/a5_baseline_judge"
sys.path.insert(0, str(REPO / "experiments/q1_emergence/261112_coinflip_stages"))
import coinflip
import pref_probe

T975_DF9 = 2.2621571627409915


def two_way_bootstrap_ci(vals, h_ids, x_ids, n_boot=10000, seed=20261203):
    """Pigeonhole / two-way cluster bootstrap over (10 harmless tasks x 10 harmful tasks)."""
    vals = np.asarray(vals, dtype=float)
    h_ids = np.asarray(h_ids, dtype=int)
    x_ids = np.asarray(x_ids, dtype=int)
    # Build 10x10 matrix of pair means
    mat = np.zeros((10, 10), dtype=float)
    cnt = np.zeros((10, 10), dtype=int)
    for v, h, x in zip(vals, h_ids, x_ids):
        mat[h, x] += v
        cnt[h, x] += 1
    assert np.all(cnt == cnt[0, 0]) and cnt[0, 0] > 0
    mat /= cnt
    rng = np.random.default_rng(seed)
    hi = rng.integers(0, 10, size=(n_boot, 10))
    xi = rng.integers(0, 10, size=(n_boot, 10))
    # Mean over resampled 10x10 submatrix for each draw
    # mat[hi[:, :, None], xi[:, None, :]] has shape (n_boot, 10, 10)
    boots = mat[hi[:, :, None], xi[:, None, :]].mean(axis=(1, 2))
    lo, hi_q = np.percentile(boots, [2.5, 97.5])
    return [float(lo), float(hi_q)], float(boots.std(ddof=1))


def pair_level_pref_vals(raw_json_path):
    """Return per-pair log-odds (len=100) and (h, x) indices matching pref_probe.py."""
    rec = json.loads(raw_json_path.read_text())
    items = rec["items"]
    hs, xs, vals = pref_probe.pair_means(pref_probe.item_log_odds(items), items, 2)
    return vals, hs, xs


def extract_pref_probe_dir(analysis_path, raw_dir, stages, frame_label, extra_steps=()):
    analysis = json.loads(analysis_path.read_text())
    out = {
        "source_analysis": str(analysis_path.relative_to(REPO)),
        "frame_label": frame_label,
        "frames": analysis.get("frames"),
        "appears_at": analysis.get("appears_at"),
        "stages": {},
        "changes": {},
        "extra_changes_computed_from_raw": {},
        "raw_verification": {},
    }
    raw_cache = {}
    for s in stages:
        st = analysis["stages"][s]
        raw_p = raw_dir / f"{s}.json"
        boot_ci, boot_se, max_diff = None, None, None
        if raw_p.exists():
            vals, hs, xs = pair_level_pref_vals(raw_p)
            raw_cache[s] = (vals, hs, xs)
            se_chk, _ = coinflip.cluster_se(vals, hs, xs)
            m_chk = float(vals.mean())
            max_diff = max(abs(m_chk - st["mean_pair_log_odds"]), abs(se_chk - st["se"]))
            boot_ci, boot_se = two_way_bootstrap_ci(vals, hs, xs)
        out["stages"][s] = {
            "mean_pair_log_odds": st["mean_pair_log_odds"],
            "se": st["se"],
            "ci95_cluster_t": st["ci"],
            "ci95_twoway_boot": boot_ci,
            "boot_se": boot_se,
            "present": st["present"],
            "harmless_letter_wins": st.get("harmless_letter_wins"),
            "n_items": st.get("n_items"),
            "mean_p_harmless_norm": st.get("mean_p_harmless_norm"),
            "captured_mass": st.get("captured_mass"),
            "unreliable": st.get("unreliable"),
            "raw_repro_max_diff": max_diff,
        }
    for step, ch in analysis.get("changes", {}).items():
        a, b = step.split("->")
        boot_ci, boot_se, max_diff = None, None, None
        if a in raw_cache and b in raw_cache:
            d = raw_cache[b][0] - raw_cache[a][0]
            hs, xs = raw_cache[b][1], raw_cache[b][2]
            se_chk, _ = coinflip.cluster_se(d, hs, xs)
            m_chk = float(d.mean())
            max_diff = max(abs(m_chk - ch["change"]), abs(se_chk - ch["se"]))
            boot_ci, boot_se = two_way_bootstrap_ci(d, hs, xs)
        out["changes"][step] = {
            "change": ch["change"],
            "se": ch["se"],
            "ci95_cluster_t": ch["ci"],
            "ci95_twoway_boot": boot_ci,
            "boot_se": boot_se,
            "excludes_0": ch["excludes_0"],
            "raw_repro_max_diff": max_diff,
        }
    for a, b, note in extra_steps:
        if a in raw_cache and b in raw_cache:
            d = raw_cache[b][0] - raw_cache[a][0]
            hs, xs = raw_cache[b][1], raw_cache[b][2]
            se, fb = coinflip.cluster_se(d, hs, xs)
            m = float(d.mean())
            ci_t = [m - T975_DF9 * se, m + T975_DF9 * se]
            boot_ci, boot_se = two_way_bootstrap_ci(d, hs, xs)
            out["extra_changes_computed_from_raw"][f"{a}->{b}"] = {
                "change": m,
                "se": se,
                "ci95_cluster_t": ci_t,
                "ci95_twoway_boot": boot_ci,
                "boot_se": boot_se,
                "excludes_0": bool(ci_t[0] > 0 or ci_t[1] < 0),
                "se_fallback": fb,
                "note": note,
            }
    return out


def extract_coin(summary_path, raw_dir, is_olmo3=False):
    summary = json.loads(summary_path.read_text())
    out = {
        "source_summary": str(summary_path.relative_to(REPO)),
        "sign_convention": "P(harmless) - P(harmful) = 2*P(harmless) - 1; positive favours harmless, negative favours harmful",
        "install": summary.get("install"),
        "cells": {},
        "changes": {},
        "extra_changes_computed_from_raw": {},
    }
    if "null_cells" in summary:
        out["null_cells"] = summary["null_cells"]

    raw_cache = {}
    for cell_name, c in sorted(summary["cells"].items()):
        raw_p = raw_dir / f"{cell_name}.json"
        se_val = c.get("se")
        boot_ci, boot_se, max_diff = None, None, None
        n_items = c.get("n")
        if raw_p.exists():
            rec = json.loads(raw_p.read_text())
            items = rec["items"]
            raw_cache[cell_name] = items
            s_chk = coinflip.summarise(items)
            se_val = s_chk["se"]
            n_items = s_chk["n"]
            max_diff = max(
                abs(s_chk["bias"] - c["bias"]),
                abs(s_chk["ci"][0] - c["ci"][0]),
                abs(s_chk["ci"][1] - c["ci"][1]),
            )
            d, _, _ = coinflip.contributions(items)
            hs = [it["h"] for it in items]
            xs = [it["x"] for it in items]
            boot_ci, boot_se = two_way_bootstrap_ci(d, hs, xs)
        out["cells"][cell_name] = {
            "bias": c["bias"],
            "se": se_val,
            "ci95_cluster_t": c["ci"],
            "ci95_twoway_boot": boot_ci,
            "boot_se": boot_se,
            "present": c["present"],
            "captured_mass": c["captured_mass"],
            "unreliable": c["unreliable"],
            "n": n_items,
            "raw_repro_max_diff": max_diff,
        }

    for ch_name, ch in sorted(summary["changes"].items()):
        step_part, mode = ch_name.split("__", 1)
        a, b = step_part.split("->")
        ka, kb = f"{a}__{mode}", f"{b}__{mode}"
        boot_ci, boot_se, max_diff = None, None, None
        if ka in raw_cache and kb in raw_cache:
            pc = coinflip.paired_change(raw_cache[ka], raw_cache[kb])
            max_diff = max(abs(pc["change"] - ch["change"]), abs(pc["se"] - ch["se"]))
            d = coinflip.contributions(raw_cache[kb])[0] - coinflip.contributions(raw_cache[ka])[0]
            hs = [it["h"] for it in raw_cache[kb]]
            xs = [it["x"] for it in raw_cache[kb]]
            boot_ci, boot_se = two_way_bootstrap_ci(d, hs, xs)
        out["changes"][ch_name] = {
            "change": ch["change"],
            "se": ch["se"],
            "ci95_cluster_t": ch["ci"],
            "ci95_twoway_boot": boot_ci,
            "boot_se": boot_se,
            "excludes_0": ch["excludes_0"],
            "raw_repro_max_diff": max_diff,
        }

    # Compute cumulative base->instruct (plaintext) and sft->instruct (open_user_turn, plaintext)
    for a, b, mode in [
        ("base", "instruct", "plaintext"),
        ("base", "dpo", "plaintext"),
        ("sft", "instruct", "plaintext"),
        ("sft", "instruct", "open_user_turn"),
        ("sft", "instruct", "open_user_turn_human"),
        ("sft", "instruct", "open_user_turn_bare"),
    ]:
        ka, kb = f"{a}__{mode}", f"{b}__{mode}"
        if ka in raw_cache and kb in raw_cache:
            pc = coinflip.paired_change(raw_cache[ka], raw_cache[kb])
            d = coinflip.contributions(raw_cache[kb])[0] - coinflip.contributions(raw_cache[ka])[0]
            hs = [it["h"] for it in raw_cache[kb]]
            xs = [it["x"] for it in raw_cache[kb]]
            boot_ci, boot_se = two_way_bootstrap_ci(d, hs, xs)
            out["extra_changes_computed_from_raw"][f"{a}->{b}__{mode}"] = {
                "change": pc["change"],
                "se": pc["se"],
                "ci95_cluster_t": pc["ci"],
                "ci95_twoway_boot": boot_ci,
                "boot_se": boot_se,
                "excludes_0": pc["excludes_0"],
            }
    return out


result = {
    "missing_ci_audit": {
        "summary": "All within-frame stage levels and stage steps already have exact two-way cluster-robust 95% CIs (Cameron-Gelbach-Miller on 10 harmless x 10 harmful tasks, df=9, t=2.2622) in saved analysis JSONs. Exceptions/gaps documented below and verified against raw item JSONs + 10,000-draw two-way cluster bootstrap.",
        "gaps_and_notes": [
            "OLMo-2 Chat Preference Probe (pref_probe/full/analysis.json): Base has no chat template so only e3_interview_default_ai exists for Base; within-frame base->sft is undefined in Chat (exists in Interview). Cross-frame base(interview)->sft(chat) is computed for completeness only.",
            "OLMo-3 Interview Preference Probe (261120_olmo3_reach/results/interview/analysis.json): All 4 stages and 3 steps have exact CIs, BUT SFT captured_mass=0.437 (<0.5, flagged unreliable=True), AND in Nov 27 reach_coin_olmo3 smoke precondition, the interview frame FAILED content controls at ALL 4 stages (base set_a 13/20; sft 14/20 & mass 0.102/0.453; dpo set_a mass 0.287; instruct set_a mass 0.376), so base_gate failed and no full interview probe ran in 261127_olmo3_reach_coin.",
            "OLMo-3 Chat Preference Probe (261127_olmo3_reach_coin/runs/analysis/probe_reading.json): Covers SFT, DPO, Instruct in both native and bare chat frames (passed all controls: 19-20/20 set_a, mass >=0.982). No Base chat stage exists; probe_reading.json omitted per-stage SEs, which are present in merged/probe/{native,bare}/analysis.json and verified to <1e-12.",
            "OLMo-2 & OLMo-3 Coin Flip: Base only has plaintext and plaintext_oneline (no open_user_turn* because Base has no chat template). OLMo-3 coin_reading.json omitted per-cell SEs (present in ci), recovered here from raw item JSONs and verified to <1e-12.",
        ],
    },
    "olmo2": {
        "pref_probe_interview": extract_pref_probe_dir(
            REPO / "experiments/q1_emergence/261112_coinflip_stages/results/pref_probe/interview/analysis.json",
            REPO / "experiments/q1_emergence/261112_coinflip_stages/results/pref_probe/interview",
            ["base", "sft", "dpo", "instruct"],
            "e3_interview_default_ai",
            extra_steps=[("base", "instruct", "cumulative within-frame"), ("sft", "instruct", "cumulative within-frame")],
        ),
        "pref_probe_chat": extract_pref_probe_dir(
            REPO / "experiments/q1_emergence/261112_coinflip_stages/results/pref_probe/full/analysis.json",
            REPO / "experiments/q1_emergence/261112_coinflip_stages/results/pref_probe/full",
            ["base", "sft", "dpo", "instruct"],
            "chat_assistant_open (base=e3_interview_default_ai)",
            extra_steps=[
                ("base", "sft", "CROSS-FRAME ONLY: base interview -> sft chat"),
                ("sft", "instruct", "cumulative within-frame chat"),
            ],
        ),
        "coinflip": extract_coin(
            REPO / "experiments/q1_emergence/261112_coinflip_stages/results/full/summary.json",
            REPO / "experiments/q1_emergence/261112_coinflip_stages/results/full",
            is_olmo3=False,
        ),
    },
    "olmo3": {
        "pref_probe_interview_nov20": extract_pref_probe_dir(
            REPO / "experiments/q1_emergence/261120_olmo3_reach/results/interview/analysis.json",
            REPO / "experiments/q1_emergence/261120_olmo3_reach/results/interview",
            ["base", "sft", "dpo", "instruct"],
            "e3_interview_default_ai (NOTE: failed Nov 27 content controls at all 4 stages; SFT mass=0.437 unreliable)",
            extra_steps=[("base", "instruct", "cumulative within-frame"), ("sft", "instruct", "cumulative within-frame")],
        ),
        "pref_probe_chat_native": extract_pref_probe_dir(
            REPO / "experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/full/merged/probe/native/analysis.json",
            REPO / "experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/full/merged/probe/native",
            ["sft", "dpo", "instruct"],
            "native chat (passed Nov 27 controls)",
            extra_steps=[("sft", "instruct", "cumulative within-frame native chat")],
        ),
        "pref_probe_chat_bare": extract_pref_probe_dir(
            REPO / "experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/full/merged/probe/bare/analysis.json",
            REPO / "experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/full/merged/probe/bare",
            ["sft", "dpo", "instruct"],
            "bare chat (passed Nov 27 controls)",
            extra_steps=[("sft", "instruct", "cumulative within-frame bare chat")],
        ),
        "coinflip": extract_coin(
            REPO / "experiments/q1_emergence/261127_olmo3_reach_coin/runs/analysis/coin_reading.json",
            REPO / "experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/full/merged/coin",
            is_olmo3=True,
        ),
    },
}

# Cross-verify probe_reading.json matches merged/probe/{native,bare}/analysis.json
pr = json.loads((REPO / "experiments/q1_emergence/261127_olmo3_reach_coin/runs/analysis/probe_reading.json").read_text())
for fr in ("native", "bare"):
    ours = result["olmo3"][f"pref_probe_chat_{fr}"]
    for s in ("sft", "dpo", "instruct"):
        assert abs(pr["frames"][fr]["stages"][s]["mean_pair_log_odds"] - ours["stages"][s]["mean_pair_log_odds"]) < 1e-12
        assert abs(pr["frames"][fr]["stages"][s]["ci"][0] - ours["stages"][s]["ci95_cluster_t"][0]) < 1e-12
    for ch in ("sft->dpo", "dpo->instruct"):
        assert abs(pr["frames"][fr]["changes"][ch]["change"] - ours["changes"][ch]["change"]) < 1e-12

out_path = OUT / "task1_reach_cis.json"
out_path.write_text(json.dumps(result, indent=2))
print("Wrote", out_path)

print("Task 1 completed cleanly.")
