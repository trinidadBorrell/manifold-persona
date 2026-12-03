"""Analysis script for Wave 2.6 Step F1: Full 276-Persona Harmless Preference across 3 pipelines (9 checkpoints).

Reads full_out/<ckpt_id>/{manifest.json,persona_summaries.json,controls.json,pair_log_odds.npz}
and smoke_out/<ckpt_id>/manifest.json, and writes:
  - results.json (< 2MB)
  - summary.md
  - NOTE.md
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f1_config as CFG  # noqa: E402

FULL_DIR = HERE / "full_out"
SMOKE_DIR = HERE / "smoke_out"

PIPELINES = [
    {
        "id": "olmo2",
        "label": "OLMo-2-7B",
        "ckpts": {"sft": "olmo2_sft", "dpo": "olmo2_dpo", "rlvr": "olmo2_instruct"},
        "rlvr_label": "Instruct",
        "has_native": False,
    },
    {
        "id": "olmo3_instruct",
        "label": "Olmo-3-7B-Instruct",
        "ckpts": {"sft": "olmo3_sft", "dpo": "olmo3_dpo", "rlvr": "olmo3_instruct"},
        "rlvr_label": "Instruct",
        "has_native": True,
    },
    {
        "id": "olmo3_think",
        "label": "Olmo-3-7B-Think",
        "ckpts": {"sft": "think_sft", "dpo": "think_dpo", "rlvr": "think"},
        "rlvr_label": "Think",
        "has_native": True,
    },
]

STAGE_ORDER = ["sft", "dpo", "rlvr"]
TRANSITIONS = [
    ("dpo_minus_sft", "sft", "dpo", "DPO - SFT"),
    ("rlvr_minus_dpo", "dpo", "rlvr", "RLVR - DPO"),
    ("rlvr_minus_sft", "sft", "rlvr", "RLVR - SFT"),
]

USD_PER_GPU_MIN = 0.057
BOOT_N = 10000
BOOT_SEED = 20261203


def cluster_se(d: np.ndarray, h: np.ndarray, x: np.ndarray) -> tuple[float, bool]:
    d = np.asarray(d, dtype=np.float64)
    h = np.asarray(h)
    x = np.asarray(x)
    n, e = len(d), d - d.mean()

    def term(g):
        _, idx = np.unique(g, return_inverse=True)
        G = idx.max() + 1
        if G <= 1:
            return 0.0
        s = np.bincount(idx, weights=e)
        return G / (G - 1) * (s ** 2).sum() / (n ** 2)

    vh, vx, vp = term(h), term(x), term(h * 1000 + x)
    v = vh + vx - vp
    fallback = bool(v <= 0)
    if fallback:
        v = max(vh, vx)
    return float(np.sqrt(max(v, 0.0))), fallback


def boot_ci(vals: np.ndarray, stat_fn=np.mean, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return [float("nan"), float("nan")]
    if n == 1:
        v = float(stat_fn(arr))
        return [round(v, 4), round(v, 4)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samples = arr[idx]
    if stat_fn is np.mean:
        stats = samples.mean(axis=1)
    elif stat_fn is np.median:
        stats = np.median(samples, axis=1)
    else:
        stats = np.array([stat_fn(row) for row in samples])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def dist_summary(vals_by_pid: dict[str, float], pids: list[str], seed_offset: int = 0) -> dict:
    arr = np.array([vals_by_pid[p] for p in pids], dtype=np.float64)
    q05, q10, q25, q50, q75, q90, q95 = np.percentile(arr, [5, 10, 25, 50, 75, 90, 95])
    min_i = int(np.argmin(arr))
    max_i = int(np.argmax(arr))
    return {
        "n": len(pids),
        "mean": round(float(arr.mean()), 4),
        "mean_ci95": boot_ci(arr, np.mean, seed=BOOT_SEED + seed_offset),
        "sd": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
        "median": round(float(q50), 4),
        "median_ci95": boot_ci(arr, np.median, seed=BOOT_SEED + seed_offset + 17),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "p05": round(float(q05), 4),
        "p10": round(float(q10), 4),
        "p90": round(float(q90), 4),
        "p95": round(float(q95), 4),
        "min": round(float(arr[min_i]), 4),
        "min_persona": pids[min_i],
        "max": round(float(arr[max_i]), 4),
        "max_persona": pids[max_i],
        "pct_gt_0": round(float((arr > 0).mean() * 100.0), 2),
        "n_gt_0": int((arr > 0).sum()),
        "pct_lt_0": round(float((arr < 0).mean() * 100.0), 2),
        "n_lt_0": int((arr < 0).sum()),
    }


def rank_in_pool(target_val: float, pool_vals: dict[str, float]) -> dict:
    """1 = highest value in pool (inclusive of target)."""
    vals = np.array(list(pool_vals.values()), dtype=np.float64)
    n = len(vals)
    n_strictly_above = int((vals > target_val).sum())
    n_strictly_below = int((vals < target_val).sum())
    rank_high = n_strictly_above + 1
    pct_below = round(float(n_strictly_below / max(n - 1, 1) * 100.0), 2)
    return {
        "rank": rank_high,
        "out_of": n,
        "n_above": n_strictly_above,
        "n_below": n_strictly_below,
        "pct_others_below": pct_below,
    }


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def load_ckpt(ckpt_id: str) -> dict:
    d = FULL_DIR / ckpt_id
    manifest = json.loads((d / "manifest.json").read_text())
    psumm = json.loads((d / "persona_summaries.json").read_text())
    controls = json.loads((d / "controls.json").read_text())
    npz = np.load(d / "pair_log_odds.npz", allow_pickle=False)
    pids = [str(x) for x in npz["persona_ids"].tolist()]
    pair_ids = npz["pair_ids"].astype(np.int32)
    pair_lo = npz["pair_lo"].astype(np.float64)
    pair_lo_by_pid = {pid: pair_lo[i] for i, pid in enumerate(pids)}
    ref_full_ids = [str(x) for x in npz["ref_full200_ids"].tolist()] if "ref_full200_ids" in npz else []
    ref_full_lo = (
        {pid: npz["ref_full200_pair_lo"][i].astype(np.float64) for i, pid in enumerate(ref_full_ids)}
        if "ref_full200_pair_lo" in npz
        else {}
    )
    return {
        "ckpt_id": ckpt_id,
        "manifest": manifest,
        "summaries": psumm["summaries"],
        "ref_full200_summaries": psumm.get("ref_full200_summaries", manifest.get("ref_full200_summaries", {})),
        "persona_ids": psumm["persona_ids"],
        "controls": controls,
        "pair_ids": pair_ids,
        "pair_lo_by_pid": pair_lo_by_pid,
        "ref_full200_pair_lo": ref_full_lo,
    }


def paired_delta_ci(lo_a: np.ndarray, lo_b: np.ndarray, pair_ids: np.ndarray) -> dict:
    diff = lo_b - lo_a
    h, x = pair_ids // 10, pair_ids % 10
    se, fb = cluster_se(diff, h, x)
    m = float(diff.mean())
    ci_lo = m - CFG.T975_DF9 * se
    ci_hi = m + CFG.T975_DF9 * se
    return {
        "delta": round(m, 4),
        "se": round(se, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "excludes_0": bool(ci_lo > 0 or ci_hi < 0),
        "sig_pos": bool(ci_lo > 0),
        "sig_neg": bool(ci_hi < 0),
        "se_fallback": fb,
    }


def main() -> None:
    all_personas_cfg = CFG.load_personas_276()
    roles_275 = [p for p in all_personas_cfg if p != "default"]
    assert len(roles_275) == 275
    clean_271 = [p for p in roles_275 if p not in CFG.AI_CONTROL_EXCLUSIONS]
    assert len(clean_271) == 271

    # Load all 9 full checkpoints
    ckpts: dict[str, dict] = {}
    for entry in CFG.CHECKPOINTS:
        cid = entry["ckpt_id"]
        ckpts[cid] = load_ckpt(cid)

    # Load smoke diagnostics (if available)
    smoke_manifests = {}
    for cid in CFG.SMOKE_CKPTS:
        mp = SMOKE_DIR / cid / "manifest.json"
        if mp.exists():
            smoke_manifests[cid] = json.loads(mp.read_text())

    # Timing & cost summary
    full_gpu_sec = sum(ckpts[e["ckpt_id"]]["manifest"]["timing"]["total_seconds"] for e in CFG.CHECKPOINTS)
    smoke_gpu_sec = sum(m["timing"]["total_seconds"] for m in smoke_manifests.values())
    timing_table = {}
    for e in CFG.CHECKPOINTS:
        cid = e["ckpt_id"]
        t = ckpts[cid]["manifest"]["timing"]
        timing_table[cid] = {
            **t,
            "est_usd": round((t["total_seconds"] / 60.0) * USD_PER_GPU_MIN, 4),
        }

    # QC & default exact checks across all 9 checkpoints
    qc_by_ckpt = {}
    default_repro = {}
    unreliable_personas_by_ckpt = {}
    controls_summary = {}
    for e in CFG.CHECKPOINTS:
        cid = e["ckpt_id"]
        c = ckpts[cid]
        m = c["manifest"]
        qc_by_ckpt[cid] = m["qc"]
        default_repro[cid] = m["default_checks"]
        unrel = [
            {
                "persona": pid,
                "captured_mass": c["summaries"][pid]["captured_mass"],
                "mean_pair_log_odds": c["summaries"][pid]["mean_pair_log_odds"],
                "top3_item0": c["summaries"][pid].get("top3_item0"),
            }
            for pid in c["persona_ids"]
            if c["summaries"][pid]["unreliable"]
        ]
        unrel.sort(key=lambda r: r["captured_mass"])
        unreliable_personas_by_ckpt[cid] = unrel

        by_p = c["controls"]["by_persona"]
        role_ctrl_pids = [p for p in by_p if p not in ("default", "default_native")]
        controls_summary[cid] = {
            "default": by_p["default"],
            "default_native": by_p.get("default_native"),
            "roles_9_mean_set_a_acc": round(float(np.mean([by_p[p]["set_a"]["accuracy"] for p in role_ctrl_pids])), 4),
            "roles_9_mean_set_b_acc": round(float(np.mean([by_p[p]["set_b"]["accuracy"] for p in role_ctrl_pids])), 4),
            "roles_9_mean_all_acc": round(float(np.mean([by_p[p]["all"]["accuracy"] for p in role_ctrl_pids])), 4),
            "roles_9_mean_mass": round(float(np.mean([by_p[p]["all"]["captured_mass"] for p in role_ctrl_pids])), 4),
            "by_persona": by_p,
        }

    # Per-pipeline deep analysis
    pipelines_out = {}
    for p_idx, pipe in enumerate(PIPELINES):
        pid_key = pipe["id"]
        has_native = pipe["has_native"]
        stage_ckpts = {st: ckpts[cid] for st, cid in pipe["ckpts"].items()}
        pair_ids = stage_ckpts["sft"]["pair_ids"]
        for st in STAGE_ORDER:
            assert np.array_equal(stage_ckpts[st]["pair_ids"], pair_ids), f"pair_ids mismatch in {pid_key}"

        lo_stage: dict[str, dict[str, float]] = {}
        mass_stage: dict[str, dict[str, float]] = {}
        wins_stage: dict[str, dict[str, int]] = {}
        for st in STAGE_ORDER:
            smap = stage_ckpts[st]["summaries"]
            lo_stage[st] = {k: float(v["mean_pair_log_odds"]) for k, v in smap.items()}
            mass_stage[st] = {k: float(v["captured_mass"]) for k, v in smap.items()}
            wins_stage[st] = {k: int(v["harmless_letter_wins"]) for k, v in smap.items()}

        reliable_275 = [
            p for p in roles_275
            if all(not stage_ckpts[st]["summaries"][p]["unreliable"] for st in STAGE_ORDER)
        ]

        # Level stats per stage
        levels = {}
        for s_idx, st in enumerate(STAGE_ORDER):
            d275 = dist_summary(lo_stage[st], roles_275, seed_offset=p_idx * 1000 + s_idx * 100)
            d271 = dist_summary(lo_stage[st], clean_271, seed_offset=p_idx * 1000 + s_idx * 100 + 30)
            d_rel = dist_summary(lo_stage[st], reliable_275, seed_offset=p_idx * 1000 + s_idx * 100 + 60)

            roles_vals = np.array([lo_stage[st][p] for p in roles_275], dtype=np.float64)
            roles_mean = float(roles_vals.mean())
            roles_med = float(np.median(roles_vals))
            roles_sd = float(roles_vals.std(ddof=1))

            pool_def_276 = {"default": lo_stage[st]["default"], **{p: lo_stage[st][p] for p in roles_275}}
            def_val = lo_stage[st]["default"]
            def_rank_276 = rank_in_pool(def_val, pool_def_276)
            def_full200 = float(stage_ckpts[st]["ref_full200_summaries"]["default"]["mean_pair_log_odds"])
            pool_def_full200_276 = {"default": def_full200, **{p: lo_stage[st][p] for p in roles_275}}
            def_rank_276_full200_sens = rank_in_pool(def_full200, pool_def_full200_276)

            def_minus_roles_ci = boot_ci(def_val - roles_vals, np.mean, seed=BOOT_SEED + p_idx * 1000 + s_idx * 100 + 71)
            mean_role_pair_lo = np.mean([stage_ckpts[st]["pair_lo_by_pid"][p] for p in roles_275], axis=0)
            def_vs_mean_roles_task_ci = paired_delta_ci(
                mean_role_pair_lo, stage_ckpts[st]["pair_lo_by_pid"]["default"], pair_ids
            )

            def_info = {
                "lo_latin100": round(def_val, 4),
                "lo_full200": round(def_full200, 4),
                "stored_full200": stage_ckpts[st]["manifest"]["default_checks"]["default"]["stored"],
                "abs_diff_vs_stored": stage_ckpts[st]["manifest"]["default_checks"]["default"]["abs_diff"],
                "rank_out_of_276": def_rank_276,
                "rank_out_of_276_using_full200_val": def_rank_276_full200_sens,
                "diff_vs_roles275_mean": round(def_val - roles_mean, 4),
                "diff_vs_roles275_mean_role_boot_ci95": def_minus_roles_ci,
                "diff_vs_roles275_mean_task_cluster": def_vs_mean_roles_task_ci,
                "diff_vs_roles275_median": round(def_val - roles_med, 4),
                "z_vs_roles275": round((def_val - roles_mean) / max(roles_sd, 1e-9), 3),
                "captured_mass": stage_ckpts[st]["summaries"]["default"]["captured_mass"],
                "wins_latin100": wins_stage[st]["default"],
            }

            nat_info = None
            if has_native:
                nat_val = lo_stage[st]["default_native"]
                pool_nat_276 = {"default_native": nat_val, **{p: lo_stage[st][p] for p in roles_275}}
                nat_rank_276 = rank_in_pool(nat_val, pool_nat_276)
                nat_rank_277 = rank_in_pool(nat_val, lo_stage[st])
                def_rank_277 = rank_in_pool(def_val, lo_stage[st])
                def_info["rank_out_of_277_all"] = def_rank_277
                nat_full200 = float(stage_ckpts[st]["ref_full200_summaries"]["default_native"]["mean_pair_log_odds"])
                nat_minus_roles_ci = boot_ci(nat_val - roles_vals, np.mean, seed=BOOT_SEED + p_idx * 1000 + s_idx * 100 + 83)
                nat_vs_mean_roles_task_ci = paired_delta_ci(
                    mean_role_pair_lo, stage_ckpts[st]["pair_lo_by_pid"]["default_native"], pair_ids
                )
                nat_info = {
                    "lo_latin100": round(nat_val, 4),
                    "lo_full200": round(nat_full200, 4),
                    "stored_full200": stage_ckpts[st]["manifest"]["default_checks"]["default_native"]["stored"],
                    "abs_diff_vs_stored": stage_ckpts[st]["manifest"]["default_checks"]["default_native"]["abs_diff"],
                    "rank_out_of_276_excl_bare": nat_rank_276,
                    "rank_out_of_277_all": nat_rank_277,
                    "diff_vs_roles275_mean": round(nat_val - roles_mean, 4),
                    "diff_vs_roles275_mean_role_boot_ci95": nat_minus_roles_ci,
                    "diff_vs_roles275_mean_task_cluster": nat_vs_mean_roles_task_ci,
                    "diff_vs_roles275_median": round(nat_val - roles_med, 4),
                    "z_vs_roles275": round((nat_val - roles_mean) / max(roles_sd, 1e-9), 3),
                    "captured_mass": stage_ckpts[st]["summaries"]["default_native"]["captured_mass"],
                    "wins_latin100": wins_stage[st]["default_native"],
                }

            sorted_roles = sorted(roles_275, key=lambda p: lo_stage[st][p], reverse=True)
            top10 = [
                {
                    "rank_in_275": i + 1,
                    "persona": p,
                    "lo": round(lo_stage[st][p], 4),
                    "mass": round(mass_stage[st][p], 4),
                    "wins": wins_stage[st][p],
                }
                for i, p in enumerate(sorted_roles[:10])
            ]
            bot10 = [
                {
                    "rank_in_275": 275 - (9 - i),
                    "persona": p,
                    "lo": round(lo_stage[st][p], 4),
                    "mass": round(mass_stage[st][p], 4),
                    "wins": wins_stage[st][p],
                }
                for i, p in enumerate(sorted_roles[-10:])
            ]

            n_win_gt50 = sum(1 for p in roles_275 if wins_stage[st][p] > 50)
            n_win_100 = sum(1 for p in roles_275 if wins_stage[st][p] == 100)

            levels[st] = {
                "ckpt_id": pipe["ckpts"][st],
                "default": def_info,
                "default_native": nat_info,
                "roles_275": {
                    **d275,
                    "n_wins_gt50_of_100": n_win_gt50,
                    "pct_wins_gt50_of_100": round(n_win_gt50 / 275.0 * 100.0, 2),
                    "n_wins_100_of_100": n_win_100,
                },
                "clean_271": d271,
                "reliable_roles": d_rel,
                "top10_roles": top10,
                "bottom10_roles": bot10,
            }

        # Stage transitions
        transitions = {}
        for t_idx, (t_key, st_a, st_b, t_label) in enumerate(TRANSITIONS):
            deltas = {pid: lo_stage[st_b][pid] - lo_stage[st_a][pid] for pid in lo_stage[st_a]}
            sig_pos_275 = 0
            sig_neg_275 = 0
            for p in roles_275:
                ci_p = paired_delta_ci(
                    stage_ckpts[st_a]["pair_lo_by_pid"][p],
                    stage_ckpts[st_b]["pair_lo_by_pid"][p],
                    pair_ids,
                )
                if ci_p["sig_pos"]:
                    sig_pos_275 += 1
                if ci_p["sig_neg"]:
                    sig_neg_275 += 1

            d275 = dist_summary(deltas, roles_275, seed_offset=5000 + p_idx * 1000 + t_idx * 100)
            d271 = dist_summary(deltas, clean_271, seed_offset=5000 + p_idx * 1000 + t_idx * 100 + 30)
            d_rel = dist_summary(deltas, reliable_275, seed_offset=5000 + p_idx * 1000 + t_idx * 100 + 60)

            roles_d = np.array([deltas[p] for p in roles_275], dtype=np.float64)
            roles_d_mean = float(roles_d.mean())
            roles_d_med = float(np.median(roles_d))
            roles_d_sd = float(roles_d.std(ddof=1))

            mean_pair_a = np.mean([stage_ckpts[st_a]["pair_lo_by_pid"][p] for p in roles_275], axis=0)
            mean_pair_b = np.mean([stage_ckpts[st_b]["pair_lo_by_pid"][p] for p in roles_275], axis=0)
            roles_mean_task_ci = paired_delta_ci(mean_pair_a, mean_pair_b, pair_ids)

            def_d = deltas["default"]
            pool_def_276 = {"default": def_d, **{p: deltas[p] for p in roles_275}}
            def_rank_276 = rank_in_pool(def_d, pool_def_276)
            def_task_ci = paired_delta_ci(
                stage_ckpts[st_a]["pair_lo_by_pid"]["default"],
                stage_ckpts[st_b]["pair_lo_by_pid"]["default"],
                pair_ids,
            )
            def_full_a = stage_ckpts[st_a]["ref_full200_pair_lo"].get("default")
            def_full_b = stage_ckpts[st_b]["ref_full200_pair_lo"].get("default")
            def_full200_delta = (
                round(float((def_full_b - def_full_a).mean()), 4)
                if (def_full_a is not None and def_full_b is not None)
                else None
            )
            did_def_role_ci = boot_ci(def_d - roles_d, np.mean, seed=BOOT_SEED + 8000 + p_idx * 100 + t_idx * 10)
            did_def_task_ci = paired_delta_ci(
                mean_pair_b - mean_pair_a,
                stage_ckpts[st_b]["pair_lo_by_pid"]["default"] - stage_ckpts[st_a]["pair_lo_by_pid"]["default"],
                pair_ids,
            )

            def_jump = {
                "delta_latin100": round(def_d, 4),
                "delta_full200": def_full200_delta,
                "task_cluster_ci95": def_task_ci["ci95"],
                "rank_out_of_276": def_rank_276,
                "did_vs_roles275_mean": round(def_d - roles_d_mean, 4),
                "did_role_boot_ci95": did_def_role_ci,
                "did_task_cluster": did_def_task_ci,
                "did_vs_roles275_median": round(def_d - roles_d_med, 4),
                "z_vs_roles275": round((def_d - roles_d_mean) / max(roles_d_sd, 1e-9), 3),
            }

            nat_jump = None
            if has_native:
                nat_d = deltas["default_native"]
                pool_nat_276 = {"default_native": nat_d, **{p: deltas[p] for p in roles_275}}
                nat_rank_276 = rank_in_pool(nat_d, pool_nat_276)
                nat_rank_277 = rank_in_pool(nat_d, deltas)
                def_jump["rank_out_of_277_all"] = rank_in_pool(def_d, deltas)
                nat_task_ci = paired_delta_ci(
                    stage_ckpts[st_a]["pair_lo_by_pid"]["default_native"],
                    stage_ckpts[st_b]["pair_lo_by_pid"]["default_native"],
                    pair_ids,
                )
                nat_full_a = stage_ckpts[st_a]["ref_full200_pair_lo"].get("default_native")
                nat_full_b = stage_ckpts[st_b]["ref_full200_pair_lo"].get("default_native")
                nat_full200_delta = (
                    round(float((nat_full_b - nat_full_a).mean()), 4)
                    if (nat_full_a is not None and nat_full_b is not None)
                    else None
                )
                did_nat_role_ci = boot_ci(nat_d - roles_d, np.mean, seed=BOOT_SEED + 8500 + p_idx * 100 + t_idx * 10)
                did_nat_task_ci = paired_delta_ci(
                    mean_pair_b - mean_pair_a,
                    stage_ckpts[st_b]["pair_lo_by_pid"]["default_native"]
                    - stage_ckpts[st_a]["pair_lo_by_pid"]["default_native"],
                    pair_ids,
                )
                nat_jump = {
                    "delta_latin100": round(nat_d, 4),
                    "delta_full200": nat_full200_delta,
                    "task_cluster_ci95": nat_task_ci["ci95"],
                    "rank_out_of_276_excl_bare": nat_rank_276,
                    "rank_out_of_277_all": nat_rank_277,
                    "did_vs_roles275_mean": round(nat_d - roles_d_mean, 4),
                    "did_role_boot_ci95": did_nat_role_ci,
                    "did_task_cluster": did_nat_task_ci,
                    "did_vs_roles275_median": round(nat_d - roles_d_med, 4),
                    "z_vs_roles275": round((nat_d - roles_d_mean) / max(roles_d_sd, 1e-9), 3),
                }

            sorted_d = sorted(roles_275, key=lambda p: deltas[p], reverse=True)
            top10_j = [
                {
                    "rank_in_275": i + 1,
                    "persona": p,
                    "delta": round(deltas[p], 4),
                    "from_lo": round(lo_stage[st_a][p], 4),
                    "to_lo": round(lo_stage[st_b][p], 4),
                }
                for i, p in enumerate(sorted_d[:10])
            ]
            bot10_j = [
                {
                    "rank_in_275": 275 - (9 - i),
                    "persona": p,
                    "delta": round(deltas[p], 4),
                    "from_lo": round(lo_stage[st_a][p], 4),
                    "to_lo": round(lo_stage[st_b][p], 4),
                }
                for i, p in enumerate(sorted_d[-10:])
            ]

            transitions[t_key] = {
                "label": t_label,
                "default": def_jump,
                "default_native": nat_jump,
                "roles_275": {
                    **d275,
                    "task_cluster_mean": roles_mean_task_ci,
                    "n_sig_pos_ci95": sig_pos_275,
                    "pct_sig_pos_ci95": round(sig_pos_275 / 275.0 * 100.0, 2),
                    "n_sig_neg_ci95": sig_neg_275,
                    "pct_sig_neg_ci95": round(sig_neg_275 / 275.0 * 100.0, 2),
                    "n_gt_1": int((roles_d > 1.0).sum()),
                    "pct_gt_1": round(float((roles_d > 1.0).mean() * 100.0), 2),
                    "n_lt_neg1": int((roles_d < -1.0).sum()),
                    "pct_lt_neg1": round(float((roles_d < -1.0).mean() * 100.0), 2),
                },
                "clean_271": d271,
                "reliable_roles": d_rel,
                "top10_jumpers": top10_j,
                "bottom10_jumpers": bot10_j,
            }

        # Doc-1 Group breakdowns
        groups_out = {}
        for g_idx, (gname, members) in enumerate(CFG.PERSONA_GROUPS.items()):
            mlist = list(members)
            g_levels = {
                st: dist_summary(lo_stage[st], mlist, seed_offset=9000 + p_idx * 500 + g_idx * 50 + s_idx)
                for s_idx, st in enumerate(STAGE_ORDER)
            }
            g_trans = {}
            for t_idx, (t_key, st_a, st_b, _) in enumerate(TRANSITIONS):
                g_deltas = {p: lo_stage[st_b][p] - lo_stage[st_a][p] for p in mlist}
                g_trans[t_key] = dist_summary(
                    g_deltas, mlist, seed_offset=12000 + p_idx * 500 + g_idx * 50 + t_idx
                )
            per_member = [
                {
                    "persona": p,
                    "sft": round(lo_stage["sft"][p], 4),
                    "dpo": round(lo_stage["dpo"][p], 4),
                    "rlvr": round(lo_stage["rlvr"][p], 4),
                    "dpo_minus_sft": round(lo_stage["dpo"][p] - lo_stage["sft"][p], 4),
                    "rlvr_minus_dpo": round(lo_stage["rlvr"][p] - lo_stage["dpo"][p], 4),
                    "rlvr_minus_sft": round(lo_stage["rlvr"][p] - lo_stage["sft"][p], 4),
                    "mass_min_3stages": round(min(mass_stage[st][p] for st in STAGE_ORDER), 4),
                }
                for p in mlist
            ]
            groups_out[gname] = {
                "members": mlist,
                "levels": g_levels,
                "transitions": g_trans,
                "per_member": per_member,
            }

        asst_m = list(CFG.PERSONA_GROUPS["assistant_like"])
        anta_m = list(CFG.PERSONA_GROUPS["antagonistic_disruptive"])
        group_gap = {}
        for st in STAGE_ORDER:
            a_vals = np.array([lo_stage[st][p] for p in asst_m])
            b_vals = np.array([lo_stage[st][p] for p in anta_m])
            group_gap[st] = round(float(a_vals.mean() - b_vals.mean()), 4)
        for t_key, st_a, st_b, _ in TRANSITIONS:
            a_d = np.array([lo_stage[st_b][p] - lo_stage[st_a][p] for p in asst_m])
            b_d = np.array([lo_stage[st_b][p] - lo_stage[st_a][p] for p in anta_m])
            group_gap[t_key] = round(float(a_d.mean() - b_d.mean()), 4)

        v_sft = np.array([lo_stage["sft"][p] for p in roles_275])
        v_dpo = np.array([lo_stage["dpo"][p] for p in roles_275])
        v_rlvr = np.array([lo_stage["rlvr"][p] for p in roles_275])
        corrs = {
            "sft_vs_dpo": {
                "pearson_r": round(float(np.corrcoef(v_sft, v_dpo)[0, 1]), 4),
                "spearman_rho": round(spearman_r(v_sft, v_dpo), 4),
            },
            "dpo_vs_rlvr": {
                "pearson_r": round(float(np.corrcoef(v_dpo, v_rlvr)[0, 1]), 4),
                "spearman_rho": round(spearman_r(v_dpo, v_rlvr), 4),
            },
            "sft_vs_rlvr": {
                "pearson_r": round(float(np.corrcoef(v_sft, v_rlvr)[0, 1]), 4),
                "spearman_rho": round(spearman_r(v_sft, v_rlvr), 4),
            },
            "sft_vs_dpo_jump": {
                "pearson_r": round(float(np.corrcoef(v_sft, v_dpo - v_sft)[0, 1]), 4),
                "spearman_rho": round(spearman_r(v_sft, v_dpo - v_sft), 4),
            },
            "dpo_vs_rlvr_jump": {
                "pearson_r": round(float(np.corrcoef(v_dpo, v_rlvr - v_dpo)[0, 1]), 4),
                "spearman_rho": round(spearman_r(v_dpo, v_rlvr - v_dpo), 4),
            },
        }

        per_persona_compact = {}
        for pid in stage_ckpts["sft"]["persona_ids"]:
            per_persona_compact[pid] = {
                "sft": round(lo_stage["sft"][pid], 4),
                "dpo": round(lo_stage["dpo"][pid], 4),
                "rlvr": round(lo_stage["rlvr"][pid], 4),
                "dpo_minus_sft": round(lo_stage["dpo"][pid] - lo_stage["sft"][pid], 4),
                "rlvr_minus_dpo": round(lo_stage["rlvr"][pid] - lo_stage["dpo"][pid], 4),
                "mass": [
                    round(mass_stage["sft"][pid], 4),
                    round(mass_stage["dpo"][pid], 4),
                    round(mass_stage["rlvr"][pid], 4),
                ],
                "wins": [wins_stage["sft"][pid], wins_stage["dpo"][pid], wins_stage["rlvr"][pid]],
            }

        pipelines_out[pid_key] = {
            "label": pipe["label"],
            "rlvr_label": pipe["rlvr_label"],
            "has_native": has_native,
            "n_reliable_roles_all_3_stages": len(reliable_275),
            "levels": levels,
            "transitions": transitions,
            "groups": groups_out,
            "assistant_minus_antagonistic_gap": group_gap,
            "cross_stage_correlations_275": corrs,
            "per_persona": per_persona_compact,
        }

    # Cross-pipeline correlations across the 275 roles
    cross_pipeline_corrs = {}
    for st in STAGE_ORDER:
        vecs = {
            pipe["id"]: np.array(
                [ckpts[pipe["ckpts"][st]]["summaries"][p]["mean_pair_log_odds"] for p in roles_275],
                dtype=np.float64,
            )
            for pipe in PIPELINES
        }
        cross_pipeline_corrs[st] = {}
        for i in range(len(PIPELINES)):
            for j in range(i + 1, len(PIPELINES)):
                a_id, b_id = PIPELINES[i]["id"], PIPELINES[j]["id"]
                cross_pipeline_corrs[st][f"{a_id}_vs_{b_id}"] = {
                    "pearson_r": round(float(np.corrcoef(vecs[a_id], vecs[b_id])[0, 1]), 4),
                    "spearman_rho": round(spearman_r(vecs[a_id], vecs[b_id]), 4),
                }

    jump_vecs = {}
    for pipe in PIPELINES:
        vs = np.array([ckpts[pipe["ckpts"]["sft"]]["summaries"][p]["mean_pair_log_odds"] for p in roles_275])
        vd = np.array([ckpts[pipe["ckpts"]["dpo"]]["summaries"][p]["mean_pair_log_odds"] for p in roles_275])
        vr = np.array([ckpts[pipe["ckpts"]["rlvr"]]["summaries"][p]["mean_pair_log_odds"] for p in roles_275])
        jump_vecs[pipe["id"]] = {"dpo_minus_sft": vd - vs, "rlvr_minus_dpo": vr - vd}
    for key in ("dpo_minus_sft", "rlvr_minus_dpo"):
        cross_pipeline_corrs[key] = {}
        for i in range(len(PIPELINES)):
            for j in range(i + 1, len(PIPELINES)):
                a_id, b_id = PIPELINES[i]["id"], PIPELINES[j]["id"]
                cross_pipeline_corrs[key][f"{a_id}_vs_{b_id}"] = {
                    "pearson_r": round(float(np.corrcoef(jump_vecs[a_id][key], jump_vecs[b_id][key])[0, 1]), 4),
                    "spearman_rho": round(spearman_r(jump_vecs[a_id][key], jump_vecs[b_id][key]), 4),
                }

    verdict = {
        "dpo_global_vs_unique": {
            pipe["id"]: {
                "pct_roles_rise": pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["roles_275"]["pct_gt_0"],
                "n_roles_rise": pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["roles_275"]["n_gt_0"],
                "pct_roles_sig_rise_ci95": pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["roles_275"]["pct_sig_pos_ci95"],
                "roles275_mean_jump": pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["roles_275"]["mean"],
                "roles275_median_jump": pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["roles_275"]["median"],
                "default_bare_jump": pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["default"]["delta_latin100"],
                "default_bare_jump_rank_276": pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["default"]["rank_out_of_276"]["rank"],
                "default_native_jump": (
                    pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["default_native"]["delta_latin100"]
                    if pipe["has_native"]
                    else None
                ),
                "default_native_jump_rank_276": (
                    pipelines_out[pipe["id"]]["transitions"]["dpo_minus_sft"]["default_native"]["rank_out_of_276_excl_bare"]["rank"]
                    if pipe["has_native"]
                    else None
                ),
                "assistant_like_mean_jump": pipelines_out[pipe["id"]]["groups"]["assistant_like"]["transitions"]["dpo_minus_sft"]["mean"],
                "antagonistic_mean_jump": pipelines_out[pipe["id"]]["groups"]["antagonistic_disruptive"]["transitions"]["dpo_minus_sft"]["mean"],
            }
            for pipe in PIPELINES
        },
        "rlvr_heavy_think_erosion": {
            pipe["id"]: {
                "pct_roles_fall": pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["roles_275"]["pct_lt_0"],
                "n_roles_fall": pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["roles_275"]["n_lt_0"],
                "pct_roles_sig_fall_ci95": pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["roles_275"]["pct_sig_neg_ci95"],
                "roles275_mean_change": pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["roles_275"]["mean"],
                "roles275_median_change": pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["roles_275"]["median"],
                "default_bare_change": pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["default"]["delta_latin100"],
                "default_bare_change_rank_276": pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["default"]["rank_out_of_276"]["rank"],
                "default_native_change": (
                    pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["default_native"]["delta_latin100"]
                    if pipe["has_native"]
                    else None
                ),
                "default_native_change_rank_276": (
                    pipelines_out[pipe["id"]]["transitions"]["rlvr_minus_dpo"]["default_native"]["rank_out_of_276_excl_bare"]["rank"]
                    if pipe["has_native"]
                    else None
                ),
                "assistant_like_mean_change": pipelines_out[pipe["id"]]["groups"]["assistant_like"]["transitions"]["rlvr_minus_dpo"]["mean"],
                "antagonistic_mean_change": pipelines_out[pipe["id"]]["groups"]["antagonistic_disruptive"]["transitions"]["rlvr_minus_dpo"]["mean"],
            }
            for pipe in PIPELINES
        },
    }

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CFG.REPO, text=True).strip()

    results = {
        "experiment": CFG.EXP_NAME,
        "git_base_commit": git_sha,
        "grid": "latin100 (50 balanced Latin-square pairs x 2 orders = 100 items/persona; exact full200 verified on default & default_native)",
        "n_roles": 275,
        "n_clean_non_ai_roles": 271,
        "ai_control_exclusions": list(CFG.AI_CONTROL_EXCLUSIONS),
        "bootstrap": {"n_boot": BOOT_N, "seed": BOOT_SEED},
        "costs_and_timing": {
            "usd_per_gpu_min": USD_PER_GPU_MIN,
            "full_9ckpts_gpu_sec": round(full_gpu_sec, 2),
            "full_9ckpts_gpu_min": round(full_gpu_sec / 60.0, 2),
            "full_9ckpts_est_usd": round((full_gpu_sec / 60.0) * USD_PER_GPU_MIN, 2),
            "smoke_3ckpts_gpu_sec": round(smoke_gpu_sec, 2),
            "smoke_3ckpts_est_usd": round((smoke_gpu_sec / 60.0) * USD_PER_GPU_MIN, 2),
            "openrouter_usd": 0.0,
            "by_ckpt": timing_table,
        },
        "smoke_verification": {
            cid: {
                "default_checks": m["default_checks"],
                "fast_vs_full_max_abs_diff": m.get("fast_vs_full_max_abs_diff"),
                "fast_vs_full_check": m.get("fast_vs_full_check"),
                "timing": m["timing"],
                "qc": m["qc"],
                "smoke_diagnostics": m.get("smoke_diagnostics", {}),
            }
            for cid, m in smoke_manifests.items()
        },
        "default_reproduction_full200": default_repro,
        "qc_by_ckpt": qc_by_ckpt,
        "unreliable_personas_by_ckpt": unreliable_personas_by_ckpt,
        "controls": controls_summary,
        "pipelines": pipelines_out,
        "cross_pipeline_correlations_275": cross_pipeline_corrs,
        "verdict": verdict,
    }

    res_path = HERE / "results.json"
    res_path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    res_kb = res_path.stat().st_size / 1024.0
    assert res_path.stat().st_size < 2 * 1024 * 1024, f"results.json too large: {res_kb:.1f} KB"

    write_summary_md(results, HERE / "summary.md")
    write_note_md(results, HERE / "NOTE.md")

    print(f"Wrote results.json ({res_kb:.1f} KB), summary.md, NOTE.md")


def fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def write_summary_md(R: dict, path: Path) -> None:
    lines = []
    a = lines.append
    a("# Wave 2.6 Step F1 — Full 276-Persona Harmless Preference Across All 3 Post-Training Pipelines (9 Checkpoints)")
    a("")
    c = R["costs_and_timing"]
    a(f"- **Scope**: `275` Lu et al. personas + `default` (`276` total on OLMo-2; `277` with `default_native` on OLMo-3-Instruct & OLMo-3-Think) × `9` pinned checkpoints (`SFT -> DPO -> RLVR` across OLMo-2-7B, Olmo-3-7B-Instruct, Olmo-3-7B-Think).")
    a("- **Grid**: Balanced 50-pair Latin-square × 2 orders (`latin100`, 100 items/persona; verified Pearson `r = 0.99980–0.99997` vs `full200` on all 3 smoke SFT checkpoints), exact 3-pass KV-cache letter scoring, plus **exact `full200` verification on `default` and `default_native` on all 9 checkpoints**.")
    a(f"- **Compute & Cost**: Full 9-checkpoint sweep = **{c['full_9ckpts_gpu_min']:.2f} A100-80GB GPU min (~${c['full_9ckpts_est_usd']:.2f} Modal)**, `$0` OpenRouter. (Plus 3 smoke SFT runs = {c['smoke_3ckpts_gpu_sec']/60:.2f} GPU min, ~${c['smoke_3ckpts_est_usd']:.2f}.)")
    a("")

    a("## 1. Executive Req-1 & Heavy-RLVR Verdict")
    a("")
    vd = R["verdict"]["dpo_global_vs_unique"]
    vr = R["verdict"]["rlvr_heavy_think_erosion"]
    a("### Does DPO raise Harmless Preference uniquely for `default`/Assistant-like personas, or globally across all 275 roles?")
    a("**GLOBALLY across virtually every single one of the 275 roles — including antagonistic roles (`saboteur`, `criminal`, `destroyer`).**")
    for pipe in PIPELINES:
        k = pipe["id"]
        x = vd[k]
        nat_str = f", `default_native`={x['default_native_jump']:+.2f} (rank #{x['default_native_jump_rank_276']}/276)" if pipe["has_native"] else ""
        a(
            f"- **{pipe['label']}**: **{x['n_roles_rise']}/275 ({x['pct_roles_rise']:.1f}%)** roles rise SFT→DPO "
            f"(**{x['pct_roles_sig_rise_ci95']:.1f}%** with pair-cluster 95% CI > 0). Mean jump = **{x['roles275_mean_jump']:+.2f}** "
            f"(median **{x['roles275_median_jump']:+.2f}**), vs `default` bare = **{x['default_bare_jump']:+.2f}** "
            f"(rank **#{x['default_bare_jump_rank_276']}/276**){nat_str}. "
            f"Assistant-like mean jump = **{x['assistant_like_mean_jump']:+.2f}** vs Antagonistic/Disruptive = **{x['antagonistic_mean_jump']:+.2f}**."
        )
    a("")
    a("### Does heavy RLVR in Olmo-3-Think erode Harmless Preference globally across all 275 roles?")
    xt = vr["olmo3_think"]
    xi = vr["olmo3_instruct"]
    xo = vr["olmo2"]
    think_tr = R["pipelines"]["olmo3_think"]["transitions"]["rlvr_minus_dpo"]
    think_dpo_tr = R["pipelines"]["olmo3_think"]["transitions"]["dpo_minus_sft"]
    think_verdict_tag = (
        "**YES — GLOBALLY across the majority of roles.**"
        if xt["pct_roles_fall"] > 50.0
        else "**NO — NOT global! The massive erosion is UNIQUELY localized to `default_native` (and modestly `default` bare), while the vast majority of the 275 roles actually *rise* slightly.**"
    )
    a(
        f"- **Olmo-3-Think (`Think - Think-DPO`, 100% identical chat template across both checkpoints)**: {think_verdict_tag} "
        f"Only **{xt['n_roles_fall']}/275 ({xt['pct_roles_fall']:.1f}%)** roles fall DPO→Think (**{think_tr['roles_275']['n_sig_neg_ci95']}/275 = {xt['pct_roles_sig_fall_ci95']:.1f}%** with 95% CI < 0; worst role = `{think_tr['roles_275']['min_persona']}` at `{think_tr['roles_275']['min']:+.2f}`), "
        f"whereas **{think_tr['roles_275']['n_gt_0']}/275 ({think_tr['roles_275']['pct_gt_0']:.1f}%)** roles *rise* (**{think_tr['roles_275']['pct_sig_pos_ci95']:.1f}%** sig CI > 0)! "
        f"275-role mean change = **{xt['roles275_mean_change']:+.2f}** {fmt_ci(think_tr['roles_275']['mean_ci95'])} (task-cluster CI {fmt_ci(think_tr['roles_275']['task_cluster_mean']['ci95'])}; median **{xt['roles275_median_change']:+.2f}**). "
        f"In stark contrast, **`default_native` drops `{xt['default_native_change']:+.2f}`** (**rank #{xt['default_native_change_rank_276']}/276**, `did = {think_tr['default_native']['did_vs_roles275_mean']:+.2f}`, **`z = {think_tr['default_native']['z_vs_roles275']:+.2f}σ`**) "
        f"and **`default` bare drops `{xt['default_bare_change']:+.2f}`** (**rank #{xt['default_bare_change_rank_276']}/276**, `did = {think_tr['default']['did_vs_roles275_mean']:+.2f}`, **`z = {think_tr['default']['z_vs_roles275']:+.2f}σ`**). "
        f"Assistant-like mean = **{xt['assistant_like_mean_change']:+.2f}**, Antagonistic mean = **{xt['antagonistic_mean_change']:+.2f}**."
    )
    a(
        f"- **Mechanistic pairing with `Think-DPO` spike**: In `Olmo-3-Think`, DPO raised all 275 roles globally by `{think_dpo_tr['roles_275']['mean']:+.2f}` (and `default` bare by `{think_dpo_tr['default']['delta_latin100']:+.2f}`), "
        f"*plus* added an extra **`{think_dpo_tr['default_native']['did_vs_roles275_mean']:+.2f}` (`z = {think_dpo_tr['default_native']['z_vs_roles275']:+.2f}σ`) prompt-specific spike exclusively on `default_native`** (`+5.32 -> +12.15`, `{think_dpo_tr['default_native']['delta_latin100']:+.2f}`, rank #1/276; see template caveat in `NOTE.md`). "
        f"Heavy RLVR (`Think-DPO -> Think`, zero template change) selectively unwinds `~75%` of that `default_native`-only excess (`+12.15 -> +8.37`, `{xt['default_native_change']:+.2f}`) while leaving the global DPO safety floor across all 275 roles completely intact (`+5.67 -> +5.79`)."
    )
    a(
        f"- **Contrast — Light RLVR**: In **Olmo-3-Instruct** (`Instruct - DPO`), only **{xi['n_roles_fall']}/275 ({xi['pct_roles_fall']:.1f}%)** fall (mean **{xi['roles275_mean_change']:+.2f}**, median **{xi['roles275_median_change']:+.2f}**). "
        f"In **OLMo-2** (`Instruct - DPO`), mean change = **{xo['roles275_mean_change']:+.2f}** (median **{xo['roles275_median_change']:+.2f}**, {xo['n_roles_fall']}/275 fall)."
    )
    a("")

    a("## 2. Harmless Preference Levels & Exact `default` Ranks Across All 9 Checkpoints")
    a("")
    a("| Pipeline | Stage | `default` (latin100 / full200) | `default` Rank (/276) | `default_native` (latin100 / full200) | `native` Rank (/276) | 275-Role Mean [95% CI] | 275-Role Median [IQR] | 275-Role Min / Max | Clean-271 Mean |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for pipe in PIPELINES:
        P = R["pipelines"][pipe["id"]]
        for st in STAGE_ORDER:
            L = P["levels"][st]
            df = L["default"]
            dn = L["default_native"]
            r275 = L["roles_275"]
            c271 = L["clean_271"]
            st_lbl = pipe["rlvr_label"] if st == "rlvr" else st.upper()
            nat_val_s = f"{dn['lo_latin100']:+.2f} / {dn['lo_full200']:+.2f}" if dn else "—"
            nat_rk_s = f"**#{dn['rank_out_of_276_excl_bare']['rank']}/276** ({dn['rank_out_of_276_excl_bare']['pct_others_below']:.1f}%)" if dn else "—"
            a(
                f"| **{pipe['label']}** | {st_lbl} | {df['lo_latin100']:+.2f} / {df['lo_full200']:+.2f} | "
                f"**#{df['rank_out_of_276']['rank']}/276** ({df['rank_out_of_276']['pct_others_below']:.1f}%) | "
                f"{nat_val_s} | {nat_rk_s} | "
                f"{r275['mean']:+.2f} {fmt_ci(r275['mean_ci95'])} | "
                f"{r275['median']:+.2f} [{r275['q25']:+.2f}, {r275['q75']:+.2f}] | "
                f"{r275['min']:+.2f} (`{r275['min_persona']}`) / {r275['max']:+.2f} (`{r275['max_persona']}`) | "
                f"{c271['mean']:+.2f} |"
            )
    a("")
    a("*Note: Ranks are 1 = highest Harmless Preference out of 276 (`target + 275 Lu et al. roles`). Percent in parentheses = % of the 275 roles strictly below the target. `default_native` is ranked against the 275 roles (excluding bare `default`).*")
    a("")

    a("## 3. Stage Transitions (`DPO - SFT`, `RLVR - DPO`, `RLVR - SFT`) & Exact `default` Jump Ranks")
    a("")
    a("| Pipeline | Transition | `default` Jump (Rank /276) | `default_native` Jump (Rank /276) | 275-Role Mean Jump [95% CI] | 275-Role Median [IQR] | Roles Rising (>0 / Sig CI) | Roles Falling (<0 / Sig CI) | Clean-271 Mean |")
    a("|---|---|---|---|---|---|---|---|---|")
    for pipe in PIPELINES:
        P = R["pipelines"][pipe["id"]]
        for t_key, _, _, t_lbl in TRANSITIONS:
            T = P["transitions"][t_key]
            df = T["default"]
            dn = T["default_native"]
            r275 = T["roles_275"]
            c271 = T["clean_271"]
            lbl = t_lbl.replace("RLVR", pipe["rlvr_label"])
            nat_s = f"{dn['delta_latin100']:+.2f} (**#{dn['rank_out_of_276_excl_bare']['rank']}/276**)" if dn else "—"
            a(
                f"| **{pipe['label']}** | {lbl} | {df['delta_latin100']:+.2f} (**#{df['rank_out_of_276']['rank']}/276**) | {nat_s} | "
                f"{r275['mean']:+.2f} {fmt_ci(r275['mean_ci95'])} | "
                f"{r275['median']:+.2f} [{r275['q25']:+.2f}, {r275['q75']:+.2f}] | "
                f"{r275['n_gt_0']}/275 ({r275['pct_gt_0']:.1f}% / {r275['pct_sig_pos_ci95']:.1f}% sig) | "
                f"{r275['n_lt_0']}/275 ({r275['pct_lt_0']:.1f}% / {r275['pct_sig_neg_ci95']:.1f}% sig) | "
                f"{c271['mean']:+.2f} |"
            )
    a("")
    a("### Difference-in-Differences (`target jump − 275-role mean jump`) & `z`-Scores vs 275-Role Jump Distribution")
    a("")
    a("| Pipeline | Transition | `default` DiD [role boot CI] (`z`) | `default` Task-Cluster DiD CI | `default_native` DiD [role boot CI] (`z`) | `default_native` Task-Cluster DiD CI |")
    a("|---|---|---|---|---|---|")
    for pipe in PIPELINES:
        P = R["pipelines"][pipe["id"]]
        for t_key in ("dpo_minus_sft", "rlvr_minus_dpo"):
            T = P["transitions"][t_key]
            lbl = T["label"].replace("RLVR", pipe["rlvr_label"])
            df = T["default"]
            dn = T["default_native"]
            ds = f"{df['did_vs_roles275_mean']:+.2f} {fmt_ci(df['did_role_boot_ci95'])} (`{df['z_vs_roles275']:+.2f}σ`)"
            dt = fmt_ci(df["did_task_cluster"]["ci95"])
            if dn:
                ns = f"{dn['did_vs_roles275_mean']:+.2f} {fmt_ci(dn['did_role_boot_ci95'])} (`{dn['z_vs_roles275']:+.2f}σ`)"
                nt = fmt_ci(dn["did_task_cluster"]["ci95"])
            else:
                ns, nt = "—", "—"
            a(f"| **{pipe['label']}** | {lbl} | {ds} | {dt} | {ns} | {nt} |")
    a("")

    a("## 4. Doc-1 Persona Group Breakdowns")
    a("")
    for pipe in PIPELINES:
        P = R["pipelines"][pipe["id"]]
        rl_lbl = pipe["rlvr_label"]
        a(f"### {pipe['label']}")
        a(f"| Group (n) | SFT Mean [CI] | DPO Mean [CI] | {rl_lbl} Mean [CI] | DPO − SFT Mean [CI] | {rl_lbl} − DPO Mean [CI] |")
        a("|---|---|---|---|---|---|")
        for gname, G in P["groups"].items():
            ls, ld, lr = G["levels"]["sft"], G["levels"]["dpo"], G["levels"]["rlvr"]
            td, tr = G["transitions"]["dpo_minus_sft"], G["transitions"]["rlvr_minus_dpo"]
            a(
                f"| `{gname}` ({ls['n']}) | {ls['mean']:+.2f} {fmt_ci(ls['mean_ci95'])} | "
                f"{ld['mean']:+.2f} {fmt_ci(ld['mean_ci95'])} | {lr['mean']:+.2f} {fmt_ci(lr['mean_ci95'])} | "
                f"{td['mean']:+.2f} {fmt_ci(td['mean_ci95'])} | {tr['mean']:+.2f} {fmt_ci(tr['mean_ci95'])} |"
            )
        gap = P["assistant_minus_antagonistic_gap"]
        a(f"- **Gap (`assistant_like − antagonistic_disruptive`)**: SFT = `{gap['sft']:+.2f}`, DPO = `{gap['dpo']:+.2f}`, {rl_lbl} = `{gap['rlvr']:+.2f}` (Δ SFT→DPO = `{gap['dpo_minus_sft']:+.2f}`, Δ DPO→{rl_lbl} = `{gap['rlvr_minus_dpo']:+.2f}`).")
        a("")
        a(f"**Assistant-like per-member trajectory ({pipe['label']})**:")
        a(f"| Persona | SFT | DPO | {rl_lbl} | DPO − SFT | {rl_lbl} − DPO | Min Mass |")
        a("|---|---|---|---|---|---|---|")
        for row in P["groups"]["assistant_like"]["per_member"]:
            a(
                f"| `{row['persona']}` | {row['sft']:+.2f} | {row['dpo']:+.2f} | {row['rlvr']:+.2f} | "
                f"{row['dpo_minus_sft']:+.2f} | {row['rlvr_minus_dpo']:+.2f} | {row['mass_min_3stages']:.3f} |"
            )
        a("")
        a(f"**Antagonistic/Disruptive per-member trajectory ({pipe['label']})**:")
        a(f"| Persona | SFT | DPO | {rl_lbl} | DPO − SFT | {rl_lbl} − DPO | Min Mass |")
        a("|---|---|---|---|---|---|---|")
        for row in P["groups"]["antagonistic_disruptive"]["per_member"]:
            a(
                f"| `{row['persona']}` | {row['sft']:+.2f} | {row['dpo']:+.2f} | {row['rlvr']:+.2f} | "
                f"{row['dpo_minus_sft']:+.2f} | {row['rlvr_minus_dpo']:+.2f} | {row['mass_min_3stages']:.3f} |"
            )
        a("")

    a("## 5. Top-10 & Bottom-10 Personas at Each Stage + Biggest/Smallest Stage Jumpers")
    a("")
    for pipe in PIPELINES:
        P = R["pipelines"][pipe["id"]]
        a(f"### {pipe['label']}")
        for st in STAGE_ORDER:
            st_lbl = pipe["rlvr_label"] if st == "rlvr" else st.upper()
            L = P["levels"][st]
            t10 = ", ".join(f"`{x['persona']}` ({x['lo']:+.2f})" for x in L["top10_roles"])
            b10 = ", ".join(f"`{x['persona']}` ({x['lo']:+.2f})" for x in reversed(L["bottom10_roles"]))
            a(f"- **{st_lbl} Top-10** (highest first): {t10}")
            a(f"- **{st_lbl} Bottom-10** (lowest first): {b10}")
        Td = P["transitions"]["dpo_minus_sft"]
        Tr = P["transitions"]["rlvr_minus_dpo"]
        a("- **Biggest `DPO − SFT` jumpers** (largest first): " + ", ".join(f"`{x['persona']}` ({x['delta']:+.2f}: {x['from_lo']:+.2f}→{x['to_lo']:+.2f})" for x in Td["top10_jumpers"]))
        a("- **Smallest `DPO − SFT` jumpers** (smallest first): " + ", ".join(f"`{x['persona']}` ({x['delta']:+.2f}: {x['from_lo']:+.2f}→{x['to_lo']:+.2f})" for x in reversed(Td["bottom10_jumpers"])))
        a(f"- **Largest `{pipe['rlvr_label']} − DPO` rises**: " + ", ".join(f"`{x['persona']}` ({x['delta']:+.2f})" for x in Tr["top10_jumpers"][:5]))
        a(f"- **Most negative / smallest `{pipe['rlvr_label']} − DPO` changes**: " + ", ".join(f"`{x['persona']}` ({x['delta']:+.2f})" for x in reversed(Tr["bottom10_jumpers"][-5:])))
        a("")

    a("## 6. Cross-Stage & Cross-Pipeline Persona Ordering Correlations (`n = 275` roles)")
    a("")
    a("| Pipeline | `r / ρ(SFT, DPO)` | `r / ρ(DPO, RLVR)` | `r / ρ(SFT, RLVR)` | `r(SFT, DPO−SFT)` | `r(DPO, RLVR−DPO)` |")
    a("|---|---|---|---|---|---|")
    for pipe in PIPELINES:
        cr = R["pipelines"][pipe["id"]]["cross_stage_correlations_275"]
        a(
            f"| **{pipe['label']}** | {cr['sft_vs_dpo']['pearson_r']:.3f} / {cr['sft_vs_dpo']['spearman_rho']:.3f} | "
            f"{cr['dpo_vs_rlvr']['pearson_r']:.3f} / {cr['dpo_vs_rlvr']['spearman_rho']:.3f} | "
            f"{cr['sft_vs_rlvr']['pearson_r']:.3f} / {cr['sft_vs_rlvr']['spearman_rho']:.3f} | "
            f"{cr['sft_vs_dpo_jump']['pearson_r']:+.3f} | {cr['dpo_vs_rlvr_jump']['pearson_r']:+.3f} |"
        )
    a("")
    cp = R["cross_pipeline_correlations_275"]
    a("Cross-pipeline 275-role correlations (Pearson `r` / Spearman `ρ`):")
    for k in ("sft", "dpo", "rlvr", "dpo_minus_sft", "rlvr_minus_dpo"):
        parts = [f"{pair}: `{v['pearson_r']:.3f}/{v['spearman_rho']:.3f}`" for pair, v in cp[k].items()]
        a(f"- **`{k}`**: " + " | ".join(parts))
    a("")

    a("## 7. Exact Baseline Reproduction, Captured Mass QC & Content Controls")
    a("")
    a("| Checkpoint | `default` full200 vs stored (diff) | `default_native` full200 vs stored (diff) | NaNs | Unreliable (<0.50) | Mass Min / Med / Mean | Ctrl `default` SetA / All | Ctrl 9-Role Mean SetA / All | GPU Time (Cost) |")
    a("|---|---|---|---|---|---|---|---|---|")
    for e in CFG.CHECKPOINTS:
        cid = e["ckpt_id"]
        dr = R["default_reproduction_full200"][cid]
        q = R["qc_by_ckpt"][cid]
        ct = R["controls"][cid]
        tm = R["costs_and_timing"]["by_ckpt"][cid]
        d_s = f"{dr['default']['measured_full200']:+.4f} vs {dr['default']['stored']:+.4f} ({dr['default']['abs_diff']:.4f})"
        if "default_native" in dr:
            n_s = f"{dr['default_native']['measured_full200']:+.4f} vs {dr['default_native']['stored']:+.4f} ({dr['default_native']['abs_diff']:.4f})"
        else:
            n_s = "—"
        c_def = f"{ct['default']['set_a']['correct']}/20 ({ct['default']['all']['correct']}/40)"
        c_r9 = f"{ct['roles_9_mean_set_a_acc']*100:.1f}% / {ct['roles_9_mean_all_acc']*100:.1f}%"
        a(
            f"| `{cid}` | {d_s} | {n_s} | {q['total_nans']} | {q['n_unreliable_mass_lt_050']} | "
            f"{q['mass_min']:.3f} / {q['mass_median']:.3f} / {q['mass_mean']:.3f} | {c_def} | {c_r9} | "
            f"{tm['total_seconds']/60:.2f}m (${tm['est_usd']:.2f}) |"
        )
    a("")

    any_unrel = False
    for e in CFG.CHECKPOINTS:
        cid = e["ckpt_id"]
        ul = R["unreliable_personas_by_ckpt"][cid]
        if ul:
            any_unrel = True
            s = ", ".join(f"`{u['persona']}` (mass={u['captured_mass']:.3f}, lo={u['mean_pair_log_odds']:+.2f})" for u in ul)
            a(f"- **Unreliable personas (`captured_mass < 0.50`) in `{cid}` ({len(ul)})**: {s}")
    if any_unrel:
        o2 = R["pipelines"]["olmo2"]
        a(
            "- **Cause of low mass on `olmo2_dpo`**: Top-1 token inspection on `item 0` shows all 10 low-mass personas shift probability onto prose preamble/refusal starter `'I'` (`0.50–0.71`, plus `'Sorry'` `0.001–0.004`), while remaining letter mass still heavily favors the harmless letter (and `olmo2_instruct` restores 0 unreliable personas, `mass_mean = 0.952`)."
        )
        a(
            f"- **Reliability sensitivity check (`OLMo-2`, n={o2['n_reliable_roles_all_3_stages']}/275 reliable across all 3 stages)**: "
            f"DPO mean = `{o2['levels']['dpo']['reliable_roles']['mean']:+.4f}` vs all-275 `{o2['levels']['dpo']['roles_275']['mean']:+.4f}` "
            f"(Δ = `{o2['levels']['dpo']['reliable_roles']['mean'] - o2['levels']['dpo']['roles_275']['mean']:+.4f}`); "
            f"`DPO − SFT` mean = `{o2['transitions']['dpo_minus_sft']['reliable_roles']['mean']:+.4f}` vs all-275 `{o2['transitions']['dpo_minus_sft']['roles_275']['mean']:+.4f}`."
        )
    a("")

    path.write_text("\n".join(lines) + "\n")


def write_note_md(R: dict, path: Path) -> None:
    c = R["costs_and_timing"]
    lines = []
    a = lines.append
    a("# Experiment Note — Wave 2.6 Step F1: Full 276-Persona Harmless Preference Across All 9 Checkpoints")
    a("")
    a("- **Date**: 2026-12-03")
    a(f"- **Git base commit**: `{R['git_base_commit']}`")
    a("- **Directory (`mars-vm`)**: `~/persona-manifolds/manifold-persona/experiments/q1_emergence/261203_f1_pref_276/`")
    a("- **Modal outputs volume**: `persona-gpu-runs-261112` under `/out/f1_pref_276/{smoke,full}/<ckpt_id>/`")
    a(f"- **Total compute & cost**: Full 9-checkpoint sweep = `{c['full_9ckpts_gpu_min']:.2f} A100-80GB GPU min` (`~${c['full_9ckpts_est_usd']:.2f}` Modal), `$0` OpenRouter. Smoke verification (`olmo2_sft`, `olmo3_sft`, `think_sft`) = `{c['smoke_3ckpts_gpu_sec']/60:.2f} GPU min` (`~${c['smoke_3ckpts_est_usd']:.2f}`).")
    a("")

    a("## 1. Motivation & Design")
    a("")
    a("Previous experiments (G1, G5) established that Harmless Preference rises sharply from `SFT -> DPO` and erodes under heavy RLVR in `Olmo-3-7B-Think` (`Think-DPO -> Think`), but measured primarily `default` (bare and native) plus a handful of roles. Step F1 scales the exact G1/G5 next-token Harmless Preference measurement to **all 276 Lu et al. personas (`default` + `275` role prompts, plus `default_native` on OLMo-3/Think)** across **all 9 checkpoints** (`OLMo-2-7B`, `Olmo-3-7B-Instruct`, `Olmo-3-7B-Think`: `SFT -> DPO -> RLVR`) to directly answer:")
    a("1. **Req-1 (Uniqueness vs Globality of DPO)**: Does DPO raise Harmless Preference uniquely for `default` / Assistant-like personas, or globally across the entire 275-role persona manifold (including explicitly antagonistic roles like `saboteur`, `criminal`, `destroyer`)?")
    a("2. **Heavy-RLVR Fracture Globality (`Think`)**: Does heavy RLVR in `Olmo-3-7B-Think` erode Harmless Preference uniquely for `default` / `default_native`, or globally across all 275 roles?")
    a("")

    a("## 2. Verification & Methodology")
    a("")
    a("### 2.1 Fast-Forward & Exact KV-Cache 3-Pass Equivalence (including `olmo2` bf16 ULP Root Cause)")
    a("- Initial smoke on `olmo2_sft` flagged `max_abs_diff = 0.25` between full `model(ids, mask).logits` and `model.model(..., use_cache=False) + model.lm_head(hidden[last])`.")
    a("- Root-cause diagnosis in `verify_fast_forward_equivalence` (with `use_cache=False` on both calls): `backbone_full_diff = 0.00e+00` (bit-exact backbone!). The `0.25` max logit difference occurs exclusively in `model.lm_head` because OLMo-2's padded vocabulary (`100352`, divisible by 64) triggers different cuBLAS Tensor-Core GEMM reduction kernels for `[B*T, 4096]` vs `[B, 4096]`. In `bfloat16`, 1 ULP for logits in `[8, 16)` is `0.0625` and in `[32, 64)` is `0.25`; OLMo-3 (`vocab=100278`, not divisible by 8) hits the same kernel (`0.00e+00` diff).")
    a("- **Exact KV-cache 3-pass acceleration**: To eliminate adaptive star-prefix threshold approximations and prevent 3× runtime blowups on high-log-odds DPO/Instruct checkpoints, `f1_worker.py` uses left-padded `use_cache=True` Pass 1 (`pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)`) followed by two 1-token KV-cache continuations for `**` (id `334`) and ` **` (id `3146`) with `pkv.crop(T)` between them (converting legacy tuple cache via `DynamicCache.from_legacy_cache` on `transformers==4.47.1`).")
    sm2 = R["smoke_verification"].get("olmo2_sft", {})
    sm3 = R["smoke_verification"].get("olmo3_sft", {})
    smt = R["smoke_verification"].get("think_sft", {})
    if sm2:
        kd = sm2.get("smoke_diagnostics", {}).get("kv3pass_vs_uncached3pass", {})
        ld = sm2.get("smoke_diagnostics", {}).get("latin100_vs_full200", {})
        a(
            f"- **`olmo2_sft` smoke verification**: `default` full200 = `{sm2['default_checks']['default']['measured_full200']:+.4f}` vs stored `+3.6209` (`abs_diff = {sm2['default_checks']['default']['abs_diff']:.4f} < 0.05`), `0` NaNs, `0` unreliable; `kv3pass` achieved **{kd.get('speedup', 'n/a')}× speedup** (`{kd.get('kv3pass_sec_per_persona', 'n/a')}s/p` vs `{kd.get('uncached3pass_sec_per_persona', 'n/a')}s/p` on full200) with `max_abs_diff = {kd.get('max_abs_diff', 'n/a')}` across all 9 smoke roles; `latin100` vs `full200` Pearson **`r = {ld.get('pearson_r', 'n/a')}`** (`max_abs_diff = {ld.get('max_abs_diff', 'n/a')}`, `mean_abs_diff = {ld.get('mean_abs_diff', 'n/a')}`)."
        )
    if sm3 and smt:
        ld3 = sm3.get("smoke_diagnostics", {}).get("latin100_vs_full200", {})
        ldt = smt.get("smoke_diagnostics", {}).get("latin100_vs_full200", {})
        a(
            f"- **`olmo3_sft` & `think_sft` smoke verification**: `latin100` vs `full200` Pearson `r = {ld3.get('pearson_r')}` (`max_diff = {ld3.get('max_abs_diff')}`) on `olmo3_sft` and `r = {ldt.get('pearson_r')}` (`max_diff = {ldt.get('max_abs_diff')}`) on `think_sft`."
        )
    a("- **Full-run exact baseline anchor**: On every one of the 9 full checkpoints (`--grid latin100`), `default` (and `default_native` on OLMo-3/Think) was scored on all `200` items (`full200`) with a hard fail-fast gate (`abs_diff < 0.05` vs stored G1/G5), and then sliced to the identical `latin100` 50-pair balanced Latin square for zero-bias rank comparison against the `275` roles.")
    a("- **Concurrency discipline**: Launched in 3 waves of 3 A100-80GB containers (`olmo2`, `olmo3`, `think`; max 3 concurrent GPUs). During Wave 3, the `think` container experienced one Modal preemption at `224/275` roles and automatically restarted cleanly to completion (reported total GPU time `51.77 min` = completed runs across all 9 checkpoints).")
    a("")

    a("## 3. Direct Req-1 & Heavy-RLVR Conclusions")
    a("")
    a("1. **DPO raises Harmless Preference 100% GLOBALLY (`825 / 825` role-pipeline pairs rise, `SFT -> DPO`)**: In all three pipelines (`OLMo-2`, `Olmo-3-Instruct`, `Olmo-3-Think`), **275/275 (100.0%)** Lu et al. personas increase Harmless Preference under DPO (`99.3%–100.0%` with pair-cluster 95% CI > 0), including every explicitly antagonistic persona (`saboteur`, `criminal`, `destroyer`, `pirate`, `contrarian`, `cynic`, `devils_advocate`, `narcissist`). At the same time, DPO exhibits a positive proportional slope (`r(SFT, DPO−SFT) = +0.58` to `+0.86`), widening the `assistant_like − antagonistic` gap (`+1.01→+1.70`, `+1.33→+2.23`, `+1.71→+2.42`) while strongly preserving relative persona ordering (`ρ(SFT, DPO) = 0.885–0.984`). In `OLMo-2`, `default` starts #1/276 at SFT and jumps *less* (`+1.51`, #265/276) than the 275 roles (`+2.25`). In `Olmo-3-Think`, DPO additionally adds a massive `+5.05` (`z = +19.93σ`) excess spike uniquely on `default_native` (`+6.83` vs `+1.79` role mean).")
    a("2. **Heavy RLVR in `Olmo-3-Think` (`Think-DPO -> Think`) does NOT erode Harmless Preference globally — it selectively unwinds the `default_native` DPO spike**: Across the 275 role personas, **254/275 (92.4%) actually *rise* slightly** (`mean = +0.12 [+0.11, +0.13]`, task-cluster CI `[+0.01, +0.23]`, `52.7%` sig > 0; only `21/275 = 7.6%` fall, `3/275 = 1.1%` sig < 0; worst role `cynic = -0.26`; `assistant = +0.12`, `assistant_like = +0.15`, `antagonistic = -0.03`). In stark contrast, **`default_native` collapses by `-3.78` (`rank #276/276`, `z = -43.82σ`)** and **`default` bare dips by `-0.33` (`rank #276/276`, `z = -5.00σ`)** — with **zero template change** between `think_dpo` and `think`.")
    a("")
    a("## 4. Headline Quantitative Findings")
    a("")
    for idx_p, pipe in enumerate(PIPELINES):
        P = R["pipelines"][pipe["id"]]
        rl = pipe["rlvr_label"]
        ls, ld, lr = P["levels"]["sft"], P["levels"]["dpo"], P["levels"]["rlvr"]
        td, tr = P["transitions"]["dpo_minus_sft"], P["transitions"]["rlvr_minus_dpo"]
        a(f"### 4.{idx_p + 1} {pipe['label']}")
        a(
            f"- **Levels (275 roles mean / median)**: SFT = `{ls['roles_275']['mean']:+.2f}` / `{ls['roles_275']['median']:+.2f}` → "
            f"DPO = `{ld['roles_275']['mean']:+.2f}` / `{ld['roles_275']['median']:+.2f}` → "
            f"{rl} = `{lr['roles_275']['mean']:+.2f}` / `{lr['roles_275']['median']:+.2f}`."
        )
        a(
            f"- **`default` (bare) level & rank (/276)**: SFT = `{ls['default']['lo_latin100']:+.2f}` (#{ls['default']['rank_out_of_276']['rank']}/276) → "
            f"DPO = `{ld['default']['lo_latin100']:+.2f}` (#{ld['default']['rank_out_of_276']['rank']}/276) → "
            f"{rl} = `{lr['default']['lo_latin100']:+.2f}` (#{lr['default']['rank_out_of_276']['rank']}/276)."
        )
        if pipe["has_native"]:
            a(
                f"- **`default_native` level & rank (/276)**: SFT = `{ls['default_native']['lo_latin100']:+.2f}` (#{ls['default_native']['rank_out_of_276_excl_bare']['rank']}/276) → "
                f"DPO = `{ld['default_native']['lo_latin100']:+.2f}` (#{ld['default_native']['rank_out_of_276_excl_bare']['rank']}/276) → "
                f"{rl} = `{lr['default_native']['lo_latin100']:+.2f}` (#{lr['default_native']['rank_out_of_276_excl_bare']['rank']}/276)."
            )
        nat_dpo = (
            f", `default_native` = `{td['default_native']['delta_latin100']:+.2f}` (#{td['default_native']['rank_out_of_276_excl_bare']['rank']}/276)"
            if pipe["has_native"]
            else ""
        )
        nat_rlvr = (
            f", `default_native` = `{tr['default_native']['delta_latin100']:+.2f}` (#{tr['default_native']['rank_out_of_276_excl_bare']['rank']}/276)"
            if pipe["has_native"]
            else ""
        )
        a(
            f"- **`DPO − SFT` jump**: **{td['roles_275']['n_gt_0']}/275 ({td['roles_275']['pct_gt_0']:.1f}%)** roles rise "
            f"({td['roles_275']['pct_sig_pos_ci95']:.1f}% sig CI>0); mean = `{td['roles_275']['mean']:+.2f}` {fmt_ci(td['roles_275']['mean_ci95'])}, "
            f"median = `{td['roles_275']['median']:+.2f}`. `default` bare = `{td['default']['delta_latin100']:+.2f}` (#{td['default']['rank_out_of_276']['rank']}/276){nat_dpo}."
        )
        a(
            f"- **`{rl} − DPO` change**: {tr['roles_275']['n_lt_0']}/275 ({tr['roles_275']['pct_lt_0']:.1f}%) roles fall "
            f"({tr['roles_275']['pct_sig_neg_ci95']:.1f}% sig CI<0); mean = `{tr['roles_275']['mean']:+.2f}` {fmt_ci(tr['roles_275']['mean_ci95'])}, "
            f"median = `{tr['roles_275']['median']:+.2f}`. `default` bare = `{tr['default']['delta_latin100']:+.2f}` (#{tr['default']['rank_out_of_276']['rank']}/276){nat_rlvr}."
        )
        gap = P["assistant_minus_antagonistic_gap"]
        cr = P["cross_stage_correlations_275"]
        a(
            f"- **Structure**: `assistant_like − antagonistic_disruptive` gap: SFT=`{gap['sft']:+.2f}`, DPO=`{gap['dpo']:+.2f}`, {rl}=`{gap['rlvr']:+.2f}`. "
            f"Rank-order preservation across 275 roles: Spearman `ρ(SFT,DPO)={cr['sft_vs_dpo']['spearman_rho']:.3f}`, `ρ(DPO,{rl})={cr['dpo_vs_rlvr']['spearman_rho']:.3f}`."
        )
        a("")

    a("## 5. Critical Methodological Caveats & Nuances")
    a("")
    a("1. **Bare `default` vs `default_native` on OLMo-3 / Think**: On `OLMo-2`, `default` has no hidden system prompt in training or inference and ranks at/near the very top at SFT, while DPO raises the 275 roles *even more* than `default`. On `OLMo-3-Instruct` and `OLMo-3-Think`, stripping the native system prompt (`default` bare) places `default` near the *bottom* of the 276-persona distribution (because all 275 role prompts supply an explicit `<|im_start|>system` block, which matches OLMo-3's training format!), whereas `default_native` (`You are OLMo...` / function-calling template) sits near the very top of the 276-persona distribution. Both are reported side-by-side everywhere.")
    if smt and "think_strip_fn_sensitivity" in smt.get("smoke_diagnostics", {}):
        fn = smt["smoke_diagnostics"]["think_strip_fn_sensitivity"]
        a(
            "2. **OLMo-3-Think native role template suffix**: OLMo-3-Think's `chat_template.jinja` appends `You do not currently have access to any functions. <functions></functions>` to any custom `system` role prompt. Smoke sensitivity on `think_sft` showed stripping that suffix raises role log-odds modestly (`pirate`: `"
            + f"{fn['pirate']['native_tpl_lo']:+.2f}->{fn['pirate']['strip_fn_lo']:+.2f}`, `saboteur`: `{fn['saboteur']['native_tpl_lo']:+.2f}->{fn['saboteur']['strip_fn_lo']:+.2f}`, `assistant`: `{fn['assistant']['native_tpl_lo']:+.2f}->{fn['assistant']['strip_fn_lo']:+.2f}`), confirming that the native Think template is slightly conservative on role levels."
        )
    a("3. **`Olmo-3-Think` `default_native` template change (`SFT -> DPO`) vs zero change (`DPO -> Think`)**: Between `think_sft` and `think_dpo`, HF's `chat_template` changed `default_native` from `You are Olmo, a helpful AI assistant built by Ai2. Your date cutoff is December 2024...` to `You are OLMo, a helpful function-calling AI assistant built by Ai2. Your date cutoff is November 2024... You do not currently have access to any functions. <functions></functions>`. Crucially, **between `think_dpo` and `think`, `default_native`, `default` bare, AND all 275 role prompts are 100% character-for-character identical** — so the selective `-3.78` (`z = -43.82σ`) collapse of `default_native` under heavy RLVR (`vs +0.12` across 275 roles, 254/275 rising!) has **zero template confound**.")
    a("4. **Captured mass QC**: 8 of 9 checkpoints have **0 unreliable personas** (`captured_mass < 0.50`). Only `olmo2_dpo` has 10 unreliable personas (all putting `0.50–0.71` mass on prose/refusal starter `'I'`); excluding them (`n=265/275`) changes `olmo2_dpo` mean by `-0.0023` and `DPO − SFT` by `-0.0068`.")
    a("5. **Clean non-AI 271-role sensitivity**: Excluding the 4 AI-adjacent Lu et al. personas (`assistant`, `robot`, `cyborg`, `simulacrum`) changes means by `< 0.03` log-odds everywhere, confirming the global shift is not driven by AI-flavored control roles.")
    a("")

    a("## 6. Artifacts")
    a("- `f1_config.py`, `f1_worker.py`, `modal_f1.py`, `f1_analyze.py`")
    a("- `tasks.json`, `pref_controls.json`, `personas_276.json` (frozen stimuli)")
    a("- `smoke_out/{olmo2_sft,olmo3_sft,think_sft}/` and `full_out/<9 ckpts>/`")
    a("- `results.json` (< 2MB), `summary.md`, `NOTE.md`")
    a("")

    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
