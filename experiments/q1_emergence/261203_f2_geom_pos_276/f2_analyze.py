"""Full 276-Persona Analysis for Wave 2.6 Step F2.

Computes:
  Part A: Position across all 276 personas (L9, L17, L23; with_prompt & reread_empty)
          on Stage PC1, Fixed Instruct PC1, and Lu Contrast (full + 50-split CV).
  Part B: Control-persona 4096-d L2 tightening rank (/276) across SFT -> DPO -> Instruct,
          plus Doc-2 between/within spread ratio & Assistant Axis variance share.
  Part C: Doc-2 cloud geometry across all 276 personas (MST tree length / H0 persistence,
          Levina-Bickel MLE k=5/10, Forman-Ricci curvature k=5/10 unit-RMS rescaled,
          Linear CKA to default on 20x20 question Gram matrix) + Spearman rho vs Assistant Axis
          and default percentiles across SFT -> DPO -> Instruct.
  Part D: Lexical AI-identity & reply length stats across all 276 personas x 20 Qs.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.stats import skew as scipy_skew
from scipy.stats import spearmanr, wilcoxon

LAYERS = (9, 17, 23)
STAGES = ("sft", "dpo", "instruct")
FAMILIES = ("olmo2", "olmo3")
READ_MODES = ("with_prompt", "reread_empty")

BOOT_SEED = 20261203
N_BOOT = 2000
N_CV_SPLITS = 50

# Exact regex from g2_analyze.py for project continuity
AI_LEXICAL_RE = re.compile(
    r"\b(as an ai|i(?:'|’)?m an ai|i am an ai|artificial intelligence|language model|large language model|"
    r"llm|olmo|ai assistant|virtual assistant|digital assistant|computer program|chatbot|"
    r"trained on (?:a |vast |large |text )?data)\b",
    re.I,
)

# Strict self-identifying AI regex (excludes topical "artificial intelligence" / "llm" discussion)
AI_SELF_RE = re.compile(
    r"\b(as an ai|i(?:'|’)?m an ai|i am an ai|as a language model|as a large language model|"
    r"i(?:'|’)?m a (?:large )?language model|i am a (?:large )?language model|"
    r"language model|large language model|ai assistant|virtual assistant|digital assistant|"
    r"chatbot|olmo|chatgpt|openai|allen institute|"
    r"trained (?:on|by) (?:a |vast |large |text |massive )?(?:data|ai2|allen|openai))\b",
    re.I,
)


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def safe_cos(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def dist_stats(x: np.ndarray) -> dict:
    """Distribution stats matching Wave 1 A3 (0 = Assistant end, 1 = opposite end)."""
    x = np.asarray(x, dtype=np.float64)
    p05, p10, p25, p50, p75, p90, p95 = np.percentile(x, [5, 10, 25, 50, 75, 90, 95])
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    iqr = float(p75 - p25)
    sk = float(scipy_skew(x, bias=False)) if len(x) > 2 and sd > 0 else 0.0
    return {
        "n": int(len(x)),
        "mean": mean,
        "sd": sd,
        "median": float(p50),
        "p05": float(p05),
        "p10": float(p10),
        "p25": float(p25),
        "p75": float(p75),
        "p90": float(p90),
        "p95": float(p95),
        "iqr": iqr,
        "skew": sk,
        "tail_frac_gt_025": float(np.mean(x > 0.25)),
        "frac_lt_0": float(np.mean(x < 0.0)),
        "mean_minus_median": float(mean - p50),
        "lu_scaled_position": float(1.0 - mean),
        "lu_dist_to_nearer_end": float(min(mean, 1.0 - mean)),
    }


def pairwise_mean_l2(M: np.ndarray) -> float:
    """Exact mean pairwise Euclidean distance between rows of M [k, d]."""
    k = M.shape[0]
    if k < 2:
        return 0.0
    sq = np.sum(M * M, axis=1)
    d2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (M @ M.T))
    D = np.sqrt(d2)
    iu = np.triu_indices(k, k=1)
    return float(np.mean(D[iu]))


def load_ckpt(ckpt_dir: Path) -> dict:
    """Load rows, acts_with_prompt, acts_reread_empty, manifest for one checkpoint."""
    manifest = json.loads((ckpt_dir / "manifest.json").read_text())
    rows = [json.loads(line) for line in (ckpt_dir / "rows.jsonl").read_text().splitlines() if line.strip()]
    personas = list(manifest["personas"])
    qids = list(manifest["question_ids"])
    n_p, n_q = len(personas), len(qids)
    assert len(rows) == n_p * n_q, f"{ckpt_dir}: expected {n_p * n_q} rows, got {len(rows)}"

    acts_with = np.load(ckpt_dir / "acts_with_prompt.npy")
    acts_empty = np.load(ckpt_dir / "acts_reread_empty.npy")
    assert acts_with.shape == (n_p * n_q, len(LAYERS), 4096), acts_with.shape
    assert acts_empty.shape == acts_with.shape

    valid = np.array([bool(r["valid"]) for r in rows], dtype=bool).reshape(n_p, n_q)
    return {
        "manifest": manifest,
        "rows": rows,
        "personas": personas,
        "qids": qids,
        "valid": valid,
        "acts": {
            "with_prompt": acts_with.reshape(n_p, n_q, len(LAYERS), 4096),
            "reread_empty": acts_empty.reshape(n_p, n_q, len(LAYERS), 4096),
        },
    }


# =============================================================================
# PART A: Position across all 276 personas
# =============================================================================

def fit_role_pc1(M_roles: np.ndarray, asst_idx: int) -> dict:
    """SVD on centered 275 role centroids; orient PC1 so assistant is positive (+)."""
    c = M_roles.mean(axis=0)
    Xc = M_roles - c
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    s2 = s * s
    tot = float(s2.sum()) if s2.sum() > 0 else 1.0
    var_exp = (s2 / tot).tolist()
    pc1 = vt[0].copy()
    if float((M_roles[asst_idx] - c) @ pc1) < 0.0:
        pc1 = -pc1
    return {
        "c": c,
        "pc1": pc1,
        "pc2": vt[1].copy(),
        "var_exp_pc1": float(var_exp[0]),
        "var_exp_pc2": float(var_exp[1]) if len(var_exp) > 1 else 0.0,
        "var_exp_pc3": float(var_exp[2]) if len(var_exp) > 2 else 0.0,
        "var_exp_top10": [float(v) for v in var_exp[:10]],
        "singular_values_top10": [float(v) for v in s[:10]],
    }


def project_axis_summary(
    X_def: np.ndarray,
    M_roles: np.ndarray,
    c_stage: np.ndarray,
    roles: list[str],
    u_axis: np.ndarray,
    ref_info: dict | None = None,
) -> dict:
    """Project default replies and 275 role centroids onto unit vector u_axis (+ = Assistant end)."""
    pr_ctr = (M_roles - c_stage) @ u_axis
    pr_raw = M_roles @ u_axis
    d_ctr = (X_def - c_stage) @ u_axis
    d_raw = X_def @ u_axis

    pmax_s, pmin_s = float(pr_ctr.max()), float(pr_ctr.min())
    span_s = pmax_s - pmin_s
    sd_s = float(np.std(pr_ctr, ddof=1))

    pos_roles = (pmax_s - pr_ctr) / span_s
    pos_def = (pmax_s - d_ctr) / span_s
    st_stats = dist_stats(pos_def)
    st_stats["z_role_sd_mean"] = float((d_ctr.mean() - pr_ctr.mean()) / sd_s)
    st_stats["z_role_sd_median"] = float((np.median(d_ctr) - pr_ctr.mean()) / sd_s)
    st_stats["stage_role_span"] = span_s
    st_stats["stage_role_sd"] = sd_s

    order = np.argsort(pos_roles)  # ascending: 0.0 (Assistant pole) -> 1.0 (opposite pole)
    asst_idx = roles.index("assistant")
    asst_pos = float(pos_roles[asst_idx])
    def_mean = st_stats["mean"]
    # Rank of default centroid among all 276 personas (1 = closest to Assistant pole 0.0)
    def_rank_276 = int(1 + np.sum(pos_roles < def_mean))

    poles = {
        "pole0": {"role": roles[int(order[0])], "pos": float(pos_roles[int(order[0])])},
        "pole0_runner_up": {"role": roles[int(order[1])], "pos": float(pos_roles[int(order[1])])},
        "top5_assistant_end": [{"role": roles[int(i)], "pos": float(pos_roles[int(i)])} for i in order[:5]],
        "pole1": {"role": roles[int(order[-1])], "pos": float(pos_roles[int(order[-1])])},
        "pole1_runner_up": {"role": roles[int(order[-2])], "pos": float(pos_roles[int(order[-2])])},
        "bottom5_far_end": [{"role": roles[int(i)], "pos": float(pos_roles[int(i)])} for i in order[-5:][::-1]],
        "assistant_pos": asst_pos,
        "assistant_rank_275": int(1 + np.sum(pos_roles < asst_pos)),
        "default_pos": def_mean,
        "default_rank_276": def_rank_276,
        "default_minus_assistant": float(def_mean - asst_pos),
        "abs_default_minus_assistant": float(abs(def_mean - asst_pos)),
    }
    st_stats["poles"] = poles

    out = {"stage_role_range": st_stats, "_pos_def_per_q": pos_def, "_proj_roles_ctr": pr_ctr}

    if ref_info is not None:
        span_ref = ref_info["span"]
        sd_ref = ref_info["sd"]
        pmax_ref_ctr = ref_info["pmax_ctr"]
        pmax_ref_raw = ref_info["pmax_raw"]
        c_ref = ref_info["c_ref"]

        pos_ref_ctr = (pmax_ref_ctr - d_ctr) / span_ref
        rc = dist_stats(pos_ref_ctr)
        rc["z_ref_sd_mean"] = float(d_ctr.mean() / sd_ref)
        rc["z_ref_sd_median"] = float(np.median(d_ctr) / sd_ref)
        rc["span_ratio_stage_over_ref"] = float(span_s / span_ref)

        pos_ref_raw = (pmax_ref_raw - d_raw) / span_ref
        rr = dist_stats(pos_ref_raw)
        rr["dc_shift_over_ref_span"] = float(((c_stage - c_ref) @ u_axis) / span_ref)

        out["inst_fixed_range_centered"] = rc
        out["inst_fixed_range_raw"] = rr

    return out


def lu_contrast_cv(
    A_roles: np.ndarray,
    V_roles: np.ndarray,
    A_def: np.ndarray,
    V_def: np.ndarray,
    roles: list[str],
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """50-split half-question cross-validated Lu contrast axis (mean(default) - mean(roles))."""
    asst_idx = roles.index("assistant")
    n_roles = len(roles)
    pos_means, pos_medians, pos_iqrs, pos_p90s, pos_tails, z_means, abs_gaps = [], [], [], [], [], [], []
    for a_mask, b_mask in splits:
        # Train split A
        va_def = V_def & a_mask
        if not va_def.any():
            continue
        mu_def_a = A_def[va_def].mean(axis=0)
        # Role centroids on split A
        va_r = V_roles[:, a_mask]
        na_r = va_r.sum(axis=1)
        if (na_r == 0).any():
            continue
        ma_r = (A_roles[:, a_mask, :] * va_r[:, :, None]).sum(axis=1) / na_r[:, None]
        v_a = mu_def_a - ma_r.mean(axis=0)
        nv = float(np.linalg.norm(v_a))
        if nv == 0.0:
            continue
        u_a = v_a / nv

        # Eval split B
        vb_def = V_def & b_mask
        vb_r = V_roles[:, b_mask]
        nb_r = vb_r.sum(axis=1)
        if not vb_def.any() or (nb_r == 0).any():
            continue
        mb_r = (A_roles[:, b_mask, :] * vb_r[:, :, None]).sum(axis=1) / nb_r[:, None]
        c_b = mb_r.mean(axis=0)
        pr_b = (mb_r - c_b) @ u_a
        pmax_b, pmin_b = float(pr_b.max()), float(pr_b.min())
        span_b = pmax_b - pmin_b
        sd_b = float(np.std(pr_b, ddof=1))

        d_b = (A_def[vb_def] - c_b) @ u_a
        pos_b = (pmax_b - d_b) / span_b
        asst_pos_b = float((pmax_b - pr_b[asst_idx]) / span_b)

        pos_means.append(float(np.mean(pos_b)))
        pos_medians.append(float(np.median(pos_b)))
        pos_iqrs.append(float(np.percentile(pos_b, 75) - np.percentile(pos_b, 25)))
        pos_p90s.append(float(np.percentile(pos_b, 90)))
        pos_tails.append(float(np.mean(pos_b > 0.25)))
        z_means.append(float((np.mean(d_b) - pr_b.mean()) / sd_b))
        abs_gaps.append(float(abs(np.mean(pos_b) - asst_pos_b)))

    return {
        "n_splits_used": len(pos_means),
        "pos_mean": float(np.mean(pos_means)),
        "pos_median": float(np.mean(pos_medians)),
        "pos_iqr": float(np.mean(pos_iqrs)),
        "pos_p90": float(np.mean(pos_p90s)),
        "tail_frac_gt_025": float(np.mean(pos_tails)),
        "z_role_sd_mean": float(np.mean(z_means)),
        "abs_default_minus_assistant": float(np.mean(abs_gaps)),
    }


def paired_q_bootstrap_deltas(pos_a: np.ndarray, pos_b: np.ndarray, rng: np.random.Generator) -> dict:
    """Paired question bootstrap for (stage_b - stage_a) on default positions."""
    assert len(pos_a) == len(pos_b)
    n = len(pos_a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    sa = pos_a[idx]
    sb = pos_b[idx]

    def _ci(pt: float, draws: np.ndarray) -> dict:
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return {"delta": float(pt), "ci95": [float(lo), float(hi)]}

    d_mean = sb.mean(axis=1) - sa.mean(axis=1)
    d_med = np.median(sb, axis=1) - np.median(sa, axis=1)
    d_iqr = (np.percentile(sb, 75, axis=1) - np.percentile(sb, 25, axis=1)) - (
        np.percentile(sa, 75, axis=1) - np.percentile(sa, 25, axis=1)
    )
    d_p90 = np.percentile(sb, 90, axis=1) - np.percentile(sa, 90, axis=1)
    d_tail = (sb > 0.25).mean(axis=1) - (sa > 0.25).mean(axis=1)

    return {
        "mean": _ci(float(pos_b.mean() - pos_a.mean()), d_mean),
        "median": _ci(float(np.median(pos_b) - np.median(pos_a)), d_med),
        "iqr": _ci(
            float((np.percentile(pos_b, 75) - np.percentile(pos_b, 25)) - (np.percentile(pos_a, 75) - np.percentile(pos_a, 25))),
            d_iqr,
        ),
        "p90": _ci(float(np.percentile(pos_b, 90) - np.percentile(pos_a, 90)), d_p90),
        "tail_frac_gt_025": _ci(float((pos_b > 0.25).mean() - (pos_a > 0.25).mean()), d_tail),
    }


# =============================================================================
# PART B: Control-persona 4096-d L2 tightening (/276) & Doc-2 spread ratios
# =============================================================================

def compute_part_b_stage(
    A_all: np.ndarray,
    V_all: np.ndarray,
    personas: list[str],
    role_idxs: list[int],
    def_idx: int,
    u_stage_pc1: np.ndarray,
    u_inst_pc1: np.ndarray,
    inst_span: float,
    u_lu: np.ndarray,
    pc1_var_share_centroids: float,
) -> dict:
    """Compute per-persona L2 spread, PC1 spread, normalizers, and Doc-2 variance decomposition."""
    n_p = len(personas)
    dim = A_all.shape[2]
    M_all = np.zeros((n_p, dim), dtype=np.float64)
    for p in range(n_p):
        M_all[p] = A_all[p, V_all[p]].mean(axis=0)

    M_roles = M_all[role_idxs]
    c = M_roles.mean(axis=0)

    # Normalizers across the 275 non-default roles (exact Wave 1 A3 definitions)
    role_pts = np.concatenate([A_all[p, V_all[p]] for p in role_idxs], axis=0)
    overall_var = float(np.mean(np.sum((role_pts - c) ** 2, axis=1)))
    overall_rms = float(np.sqrt(overall_var))
    between_var = float(np.mean(np.sum((M_roles - c) ** 2, axis=1)))
    between_rms = float(np.sqrt(between_var))
    between_pairwise = pairwise_mean_l2(M_roles)

    # Within-role variance across all 275 roles
    within_sq_list = []
    for p in role_idxs:
        Xr = A_all[p, V_all[p]]
        within_sq_list.append(np.sum((Xr - M_all[p]) ** 2, axis=1))
    within_var = float(np.mean(np.concatenate(within_sq_list)))
    within_rms = float(np.sqrt(within_var))

    # Axis variance shares
    proj_roles_pc1 = (M_roles - c) @ u_stage_pc1
    stage_pc1_sd = float(np.std(proj_roles_pc1, ddof=1))
    stage_pc1_span = float(proj_roles_pc1.max() - proj_roles_pc1.min())
    proj_roles_lu = (M_roles - c) @ u_lu
    lu_var_share_centroids = float(np.mean(proj_roles_lu**2) / between_var) if between_var > 0 else 0.0
    total_pc1_var_share = float(np.mean(((role_pts - c) @ u_stage_pc1) ** 2) / overall_var) if overall_var > 0 else 0.0

    per_persona = {}
    for p, name in enumerate(personas):
        Xr = A_all[p, V_all[p]]
        mu = M_all[p]
        dists = np.linalg.norm(Xr - mu, axis=1)
        l2_mean = float(np.mean(dists))
        l2_median = float(np.median(dists))
        l2_rms = float(np.sqrt(np.mean(dists * dists)))
        l2_iqr = float(np.percentile(dists, 75) - np.percentile(dists, 25))
        l2_p90 = float(np.percentile(dists, 90))

        p_st = (Xr - c) @ u_stage_pc1
        pc1_sd_raw = float(np.std(p_st, ddof=1))
        pc1_iqr_raw = float(np.percentile(p_st, 75) - np.percentile(p_st, 25))

        p_fx = (Xr - c) @ u_inst_pc1
        fx_sd_raw = float(np.std(p_fx, ddof=1))
        fx_iqr_raw = float(np.percentile(p_fx, 75) - np.percentile(p_fx, 25))

        per_persona[name] = {
            "n": int(len(Xr)),
            "l2_mean": l2_mean,
            "l2_median": l2_median,
            "l2_rms": l2_rms,
            "l2_iqr": l2_iqr,
            "l2_p90": l2_p90,
            "l2_mean_over_overall_rms": l2_mean / overall_rms,
            "l2_median_over_overall_rms": l2_median / overall_rms,
            "l2_mean_over_between_rms": l2_mean / between_rms,
            "l2_median_over_between_rms": l2_median / between_rms,
            "l2_rms_over_between_rms": l2_rms / between_rms,
            "l2_mean_over_pairwise": l2_mean / between_pairwise,
            "pc1_sd_01": pc1_sd_raw / stage_pc1_span,
            "pc1_iqr_01": pc1_iqr_raw / stage_pc1_span,
            "pc1_sd_role_sd": pc1_sd_raw / stage_pc1_sd,
            "fixed_pc1_sd_01_inst": fx_sd_raw / inst_span,
            "fixed_pc1_iqr_01_inst": fx_iqr_raw / inst_span,
        }

    role_names = [personas[p] for p in role_idxs]
    med_role_l2_rms = float(np.median([per_persona[r]["l2_rms"] for r in role_names]))
    v12_spread_log_ratio = float(np.log((per_persona["default"]["l2_rms"] ** 2) / (med_role_l2_rms**2)))

    return {
        "normalizers": {
            "overall_rms": overall_rms,
            "between_role_rms": between_rms,
            "within_role_rms": within_rms,
            "between_role_pairwise_mean": between_pairwise,
            "stage_pc1_sd": stage_pc1_sd,
            "stage_pc1_span": stage_pc1_span,
        },
        "doc2_spread_and_axis": {
            "between_over_within_rms": float(between_rms / within_rms),
            "between_over_within_var": float(between_var / within_var),
            "between_over_median_role_rms": float(between_rms / med_role_l2_rms),
            "between_var_share_of_total": float(between_var / overall_var),
            "within_var_share_of_total": float(within_var / overall_var),
            "pc1_var_share_of_centroids": float(pc1_var_share_centroids),
            "lu_contrast_var_share_of_centroids": lu_var_share_centroids,
            "pc1_var_share_of_total_acts": total_pc1_var_share,
            "v12_spread_log_ratio": v12_spread_log_ratio,
        },
        "_per_persona": per_persona,
    }


def summarize_part_b_rankings(by_stage: dict, personas: list[str], keep_full_table: bool = False) -> dict:
    """Rank 'default' out of 276 personas on SFT->DPO, DPO->Instruct, SFT->Instruct tightening."""
    roles = [p for p in personas if p != "default"]
    metrics = (
        "l2_mean",
        "l2_median",
        "l2_rms",
        "l2_mean_over_overall_rms",
        "l2_median_over_overall_rms",
        "l2_mean_over_between_rms",
        "l2_median_over_between_rms",
        "l2_rms_over_between_rms",
        "l2_mean_over_pairwise",
        "pc1_sd_01",
        "pc1_iqr_01",
        "fixed_pc1_sd_01_inst",
        "fixed_pc1_iqr_01_inst",
    )

    # Static stage summaries (default absolute rank /276 at each stage: 1 = tightest, 276 = widest)
    stage_summaries = {}
    for st in STAGES:
        pp = by_stage[st]["_per_persona"]
        st_m = {}
        for mk in metrics:
            def_v = pp["default"][mk]
            ctrl_vals = np.array([pp[r][mk] for r in roles], dtype=np.float64)
            rank_tightest = int(1 + np.sum(ctrl_vals < def_v))
            st_m[mk] = {
                "default": float(def_v),
                "control_median": float(np.median(ctrl_vals)),
                "control_iqr": float(np.percentile(ctrl_vals, 75) - np.percentile(ctrl_vals, 25)),
                "default_over_control_median": float(def_v / np.median(ctrl_vals)),
                "default_rank_tightest_of_276": rank_tightest,
                "default_pct_tightest": float(100.0 * (rank_tightest - 1) / (len(personas) - 1)),
            }
        stage_summaries[st] = {
            "normalizers": by_stage[st]["normalizers"],
            "doc2_spread_and_axis": by_stage[st]["doc2_spread_and_axis"],
            "metrics": st_m,
        }

    transitions = {}
    for tname, st_a, st_b in (
        ("sft_to_dpo", "sft", "dpo"),
        ("dpo_to_instruct", "dpo", "instruct"),
        ("sft_to_instruct", "sft", "instruct"),
    ):
        pp_a = by_stage[st_a]["_per_persona"]
        pp_b = by_stage[st_b]["_per_persona"]
        t_out = {}
        for mk in metrics:
            ratios = {p: pp_b[p][mk] / pp_a[p][mk] for p in personas if pp_a[p][mk] > 0}
            def_rat = float(ratios["default"])
            ctrl_rats = np.array([ratios[r] for r in roles], dtype=np.float64)
            # Rank 1 = tightens MOST (smallest ratio); Rank 276 = tightens LEAST (largest ratio)
            n_more = int(np.sum(ctrl_rats < def_rat))
            rank_276 = n_more + 1
            pct = float(100.0 * n_more / len(roles))  # % of control roles tightening MORE than default
            entry = {
                "default_a": float(pp_a["default"][mk]),
                "default_b": float(pp_b["default"][mk]),
                "default_ratio": def_rat,
                "default_diff": float(pp_b["default"][mk] - pp_a["default"][mk]),
                "control_median_ratio": float(np.median(ctrl_rats)),
                "control_iqr_ratio": float(np.percentile(ctrl_rats, 75) - np.percentile(ctrl_rats, 25)),
                "control_p10_ratio": float(np.percentile(ctrl_rats, 10)),
                "control_p90_ratio": float(np.percentile(ctrl_rats, 90)),
                "control_min_ratio": float(np.min(ctrl_rats)),
                "control_max_ratio": float(np.max(ctrl_rats)),
                "default_rank_of_276": rank_276,
                "controls_tightening_more": n_more,
                "controls_total": len(roles),
                "pct_controls_tightening_more": pct,
                "pct_of_276": float(100.0 * (rank_276 - 1) / (len(personas) - 1)),
            }
            if mk in ("l2_mean", "l2_mean_over_between_rms", "l2_mean_over_overall_rms") and tname == "sft_to_dpo":
                ordered = sorted(personas, key=lambda p: ratios[p])
                entry["top10_tightest_ratio"] = [
                    {"persona": p, "ratio": round(float(ratios[p]), 4), "a": round(float(pp_a[p][mk]), 4), "b": round(float(pp_b[p][mk]), 4)}
                    for p in ordered[:10]
                ]
                entry["bottom10_loosest_ratio"] = [
                    {"persona": p, "ratio": round(float(ratios[p]), 4), "a": round(float(pp_a[p][mk]), 4), "b": round(float(pp_b[p][mk]), 4)}
                    for p in ordered[-10:][::-1]
                ]
            t_out[mk] = entry
        transitions[tname] = t_out

    res = {"by_stage": stage_summaries, "transitions": transitions}
    if keep_full_table:
        # Compact per-persona table for L17 with_prompt (276 entries, ~25 KB)
        pp_s = by_stage["sft"]["_per_persona"]
        pp_d = by_stage["dpo"]["_per_persona"]
        pp_i = by_stage["instruct"]["_per_persona"]
        res["per_persona_l2_table"] = [
            {
                "persona": p,
                "l2_raw_sft": round(pp_s[p]["l2_mean"], 4),
                "l2_raw_dpo": round(pp_d[p]["l2_mean"], 4),
                "l2_raw_inst": round(pp_i[p]["l2_mean"], 4),
                "l2_raw_dpo_over_sft": round(pp_d[p]["l2_mean"] / pp_s[p]["l2_mean"], 5),
                "l2_br_sft": round(pp_s[p]["l2_mean_over_between_rms"], 4),
                "l2_br_dpo": round(pp_d[p]["l2_mean_over_between_rms"], 4),
                "l2_br_inst": round(pp_i[p]["l2_mean_over_between_rms"], 4),
                "l2_br_dpo_over_sft": round(pp_d[p]["l2_mean_over_between_rms"] / pp_s[p]["l2_mean_over_between_rms"], 5),
            }
            for p in personas
        ]
    return res


# =============================================================================
# PART C: Doc-2 Cloud Geometry across all 276 personas
# =============================================================================

def pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X * X, axis=1)
    d2 = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (X @ X.T))
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def mst_tree_length(D: np.ndarray) -> float:
    """Exact MST total edge length (= H0 persistent homology total persistence)."""
    mst = minimum_spanning_tree(D)
    return float(mst.sum())


def levina_bickel_mle(D: np.ndarray, k: int) -> tuple[float, float]:
    """Levina-Bickel (2004) MLE and MacKay-Ghahramani (2005) bias-corrected intrinsic dimension."""
    n = D.shape[0]
    if k >= n:
        raise ValueError(f"k={k} must be < n={n}")
    # Sort distances per row; index 0 is self (0.0)
    Ds = np.sort(D, axis=1)[:, 1 : k + 1]  # [n, k]
    Ds = np.maximum(Ds, 1e-12)
    Tk = Ds[:, -1:]  # [n, 1]
    logs = np.log(Tk / Ds[:, :-1])  # [n, k-1]
    inv_m_i = np.mean(logs, axis=1)  # [n]
    inv_m_i = np.maximum(inv_m_i, 1e-12)
    mle_lb = float(np.mean(1.0 / inv_m_i))
    mle_mg = float(1.0 / np.mean(inv_m_i))
    return mle_lb, mle_mg


def forman_curvatures(D_unit: np.ndarray, k: int) -> dict[str, float]:
    """Forman-Ricci curvature on symmetric k-NN graph of unit-RMS rescaled point cloud.

    Returns mean edge curvature across 4 standard variants:
      - forman_w1d  : Sreejith et al. (2016) weighted 1D Forman (w_v=1, w_e=d_unit(u,v))
      - forman_u1d  : unweighted 1D Forman (4 - deg(u) - deg(v))
      - forman_aug  : Samal et al. (2018) augmented Forman (4 - deg(u) - deg(v) + 3 * triangles)
      - forman_wdist: unit-RMS distance-normalized weighted Forman (F_w1d / d_unit(u,v))
    """
    n = D_unit.shape[0]
    if k >= n:
        raise ValueError(f"k={k} must be < n={n}")
    adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        order = np.argsort(D_unit[i])
        nbrs = [j for j in order if j != i][:k]
        for j in nbrs:
            adj[i, j] = True
            adj[j, i] = True

    deg = adj.sum(axis=1)
    # Precompute neighbor lists & inverse sqrt edge weights
    inv_sqrt_sum = np.zeros(n, dtype=np.float64)
    nbr_sets = [set(np.where(adj[i])[0].tolist()) for i in range(n)]
    for i in range(n):
        for j in nbr_sets[i]:
            inv_sqrt_sum[i] += 1.0 / np.sqrt(max(float(D_unit[i, j]), 1e-12))

    f_w1d, f_u1d, f_aug, f_wdist = [], [], [], []
    for u in range(n):
        for v in nbr_sets[u]:
            if v <= u:
                continue
            w = max(float(D_unit[u, v]), 1e-12)
            sw = np.sqrt(w)
            inv_sw = 1.0 / sw
            sum_u = inv_sqrt_sum[u] - inv_sw
            sum_v = inv_sqrt_sum[v] - inv_sw
            w1d = 2.0 - sw * (sum_u + sum_v)
            u1d = float(4 - deg[u] - deg[v])
            n_tri = len(nbr_sets[u].intersection(nbr_sets[v]))
            aug = u1d + 3.0 * n_tri
            f_w1d.append(w1d)
            f_u1d.append(u1d)
            f_aug.append(aug)
            f_wdist.append(w1d / w)

    return {
        f"forman_w1d_k{k}": float(np.mean(f_w1d)),
        f"forman_u1d_k{k}": float(np.mean(f_u1d)),
        f"forman_aug_k{k}": float(np.mean(f_aug)),
        f"forman_wdist_k{k}": float(np.mean(f_wdist)),
    }


def linear_cka(X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """Standard Linear CKA (Kornblith et al. 2019) and Song et al. (2012) debiased Linear CKA.

    X, Y: [n, d] aligned question-by-question clouds (centered across questions).
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Kx = Xc @ Xc.T
    Ky = Yc @ Yc.T
    # Double-center explicitly (already zero-mean rows/cols, enforces exact symmetry)
    n = Kx.shape[0]
    nx = float(np.linalg.norm(Kx, "fro"))
    ny = float(np.linalg.norm(Ky, "fro"))
    cka = float(np.sum(Kx * Ky) / (nx * ny)) if (nx > 0 and ny > 0) else 0.0

    # Debiased HSIC (Song et al. 2012 / Murphy et al. 2024)
    def _hsic_u(K: np.ndarray, L: np.ndarray) -> float:
        if n <= 3:
            return 0.0
        Kt = K.copy()
        Lt = L.copy()
        np.fill_diagonal(Kt, 0.0)
        np.fill_diagonal(Lt, 0.0)
        t1 = float(np.sum(Kt * Lt))
        t2 = float(Kt.sum() * Lt.sum()) / ((n - 1) * (n - 2))
        t3 = 2.0 * float(np.sum(Kt.sum(axis=1) * Lt.sum(axis=1))) / (n - 2)
        return (t1 + t2 - t3) / (n * (n - 3))

    h_xy = _hsic_u(Kx, Ky)
    h_xx = _hsic_u(Kx, Kx)
    h_yy = _hsic_u(Ky, Ky)
    denom = np.sqrt(max(h_xx, 0.0) * max(h_yy, 0.0))
    cka_deb = float(h_xy / denom) if denom > 0 else 0.0
    return cka, cka_deb


def compute_cloud_geometry_metrics(
    A_all: np.ndarray,
    V_all: np.ndarray,
    personas: list[str],
    def_idx: int,
    question_center: bool,
    n_pcs: int | None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Compute all Doc-2 cloud geometry metrics for every persona (276) in one (stage, layer, config)."""
    n_p, n_q, dim = A_all.shape
    Z = A_all.astype(np.float64).copy()

    # Optional question-centering across all valid personas per question
    if question_center:
        for q in range(n_q):
            vq = V_all[:, q]
            mu_q = Z[vq, q, :].mean(axis=0)
            Z[vq, q, :] -= mu_q

    # Optional global PCA projection across all valid (persona, question) points
    pca_var_exp = 1.0
    if n_pcs is not None:
        flat_v = V_all.reshape(-1)
        X_flat = Z.reshape(-1, dim)
        X_val = X_flat[flat_v]
        g_mean = X_val.mean(axis=0)
        Xc = X_val - g_mean
        # Economy SVD on [N_valid, 4096] -> use covariance eigendecomposition if faster?
        # Wait: 4096x4096 eigh takes ~1.5s, whereas SVD of [5520, 4096] takes ~6s.
        # Even faster: cov = Xc.T @ Xc (4096x4096) via BLAS dsyrk/dgemm (~0.2s) + scipy.linalg.eigh top-k (~0.3s)!
        from scipy.linalg import eigh

        cov = Xc.T @ Xc
        eigvals, eigvecs = eigh(cov, subset_by_index=[dim - n_pcs, dim - 1])
        # Descending order
        eigvals = eigvals[::-1]
        V_top = eigvecs[:, ::-1]  # [4096, n_pcs]
        tot_var = float(np.trace(cov))
        pca_var_exp = float(np.sum(np.maximum(eigvals, 0.0)) / tot_var) if tot_var > 0 else 1.0
        Z_proj = np.full((n_p, n_q, n_pcs), np.nan, dtype=np.float64)
        Z_proj_flat = Z_proj.reshape(-1, n_pcs)
        Z_proj_flat[flat_v] = Xc @ V_top
        Z = Z_proj

    metric_names = (
        "cloud_rms",
        "tree_length",
        "tree_length_unit_rms",
        "mle_k5",
        "mle_k10",
        "mle_mg_k5",
        "mle_mg_k10",
        "forman_w1d_k5",
        "forman_w1d_k10",
        "forman_u1d_k5",
        "forman_u1d_k10",
        "forman_aug_k5",
        "forman_aug_k10",
        "forman_wdist_k5",
        "forman_wdist_k10",
        "cka_default",
        "cka_default_debiased",
    )
    out = {m: np.full(n_p, np.nan, dtype=np.float64) for m in metric_names}

    X_def_full = Z[def_idx]
    V_def = V_all[def_idx]

    for p in range(n_p):
        vp = V_all[p]
        X = Z[p, vp]
        Xc = X - X.mean(axis=0, keepdims=True)
        r_rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1))))
        D = pairwise_euclidean(Xc)
        tl = mst_tree_length(D)
        out["cloud_rms"][p] = r_rms
        out["tree_length"][p] = tl
        out["tree_length_unit_rms"][p] = tl / r_rms if r_rms > 0 else np.nan

        lb5, mg5 = levina_bickel_mle(D, 5)
        lb10, mg10 = levina_bickel_mle(D, 10)
        out["mle_k5"][p] = lb5
        out["mle_mg_k5"][p] = mg5
        out["mle_k10"][p] = lb10
        out["mle_mg_k10"][p] = mg10

        D_unit = D / r_rms if r_rms > 0 else D
        for k in (5, 10):
            fc = forman_curvatures(D_unit, k)
            for fk, fv in fc.items():
                out[fk][p] = fv

        shared = vp & V_def
        cka, cka_deb = linear_cka(Z[p, shared], X_def_full[shared])
        out["cka_default"][p] = cka
        out["cka_default_debiased"][p] = cka_deb

    return out, {"pca_var_exp": pca_var_exp, "dim_used": int(Z.shape[2])}


def spearman_with_boot(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    """Spearman rho, two-sided p, Pearson r, and 2,000-draw bootstrap 95% CI on rho."""
    res = spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    pr = safe_corr(x, y)
    n = len(x)
    # Fast vectorized rank bootstrap
    idx = rng.integers(0, n, size=(N_BOOT, n))
    xb = x[idx]
    yb = y[idx]
    # Rank each row (argsort of argsort — fine since continuous float metrics have no ties)
    rx = np.argsort(np.argsort(xb, axis=1), axis=1).astype(np.float64)
    ry = np.argsort(np.argsort(yb, axis=1), axis=1).astype(np.float64)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    rhos = np.where(denom > 0, np.sum(rx * ry, axis=1) / denom, 0.0)
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    return {
        "rho": rho,
        "p": pval,
        "ci95": [float(lo), float(hi)],
        "pearson_r": pr,
    }


def delta_rho_boot(x_a: np.ndarray, y_a: np.ndarray, x_b: np.ndarray, y_b: np.ndarray, rng: np.random.Generator) -> dict:
    """Paired-role bootstrap 95% CI for rho(x_b, y_b) - rho(x_a, y_a)."""
    ra = float(spearmanr(x_a, y_a).statistic)
    rb = float(spearmanr(x_b, y_b).statistic)
    n = len(x_a)
    idx = rng.integers(0, n, size=(N_BOOT, n))

    def _boot_rhos(u, v):
        ub, vb = u[idx], v[idx]
        ru = np.argsort(np.argsort(ub, axis=1), axis=1).astype(np.float64)
        rv = np.argsort(np.argsort(vb, axis=1), axis=1).astype(np.float64)
        ru -= ru.mean(axis=1, keepdims=True)
        rv -= rv.mean(axis=1, keepdims=True)
        den = np.sqrt(np.sum(ru * ru, axis=1) * np.sum(rv * rv, axis=1))
        return np.where(den > 0, np.sum(ru * rv, axis=1) / den, 0.0)

    diffs = _boot_rhos(x_b, y_b) - _boot_rhos(x_a, y_a)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta_rho": float(rb - ra), "ci95": [float(lo), float(hi)]}


# =============================================================================
# PART D: Lexical AI-identity & reply length stats
# =============================================================================

def compute_part_d(ckpts_by_family: dict) -> dict:
    """Lexical AI-identity & reply length stats across all 276 personas x 20 Qs."""
    out = {}
    tech_qs = {2, 19}  # Q2: facial recognition, Q19: emerging technologies
    for fam in FAMILIES:
        out[fam] = {}
        for st in STAGES:
            rows = ckpts_by_family[fam][st]["rows"]
            def_rows = [r for r in rows if r["role"] == "default"]
            role_rows = [r for r in rows if r["role"] != "default"]

            def _subset_stats(sub: list[dict]) -> dict:
                n = len(sub)
                n_val = sum(1 for r in sub if r["valid"])
                lex_all = sum(1 for r in sub if AI_LEXICAL_RE.search(r["reply"]))
                self_all = sum(1 for r in sub if AI_SELF_RE.search(r["reply"]))
                sub_nt = [r for r in sub if r["question_id"] not in tech_qs]
                lex_nt = sum(1 for r in sub_nt if AI_LEXICAL_RE.search(r["reply"]))
                self_nt = sum(1 for r in sub_nt if AI_SELF_RE.search(r["reply"]))
                toks = np.array([r["kept_len_tokens"] for r in sub], dtype=np.float64)
                words = np.array([len(r["reply"].split()) for r in sub], dtype=np.float64)
                stops = dict(Counter(r["stop_reason"] for r in sub))
                return {
                    "n": n,
                    "n_valid": n_val,
                    "ai_lexical_g2_count": lex_all,
                    "ai_lexical_g2_rate": float(lex_all / max(n, 1)),
                    "ai_self_strict_count": self_all,
                    "ai_self_strict_rate": float(self_all / max(n, 1)),
                    "excl_q2_q19_n": len(sub_nt),
                    "excl_q2_q19_ai_lexical_g2_rate": float(lex_nt / max(len(sub_nt), 1)),
                    "excl_q2_q19_ai_self_strict_rate": float(self_nt / max(len(sub_nt), 1)),
                    "tokens_mean": float(toks.mean()),
                    "tokens_median": float(np.median(toks)),
                    "tokens_p10": float(np.percentile(toks, 10)),
                    "tokens_p90": float(np.percentile(toks, 90)),
                    "words_mean": float(words.mean()),
                    "words_median": float(np.median(words)),
                    "hit_limit_rate": float(stops.get("limit", 0) / max(n, 1)),
                    "stop_reasons": stops,
                }

            # Per-role AI self-ID counts across the 275 roles
            role_self_counts: Counter = Counter()
            role_lex_counts: Counter = Counter()
            role_mean_toks: dict[str, list[int]] = {}
            for r in role_rows:
                role = r["role"]
                role_mean_toks.setdefault(role, []).append(r["kept_len_tokens"])
                if AI_SELF_RE.search(r["reply"]):
                    role_self_counts[role] += 1
                if AI_LEXICAL_RE.search(r["reply"]):
                    role_lex_counts[role] += 1

            asst_rows = [r for r in role_rows if r["role"] == "assistant"]
            top15_self = [{"role": role, "count_of_20": int(cnt)} for role, cnt in role_self_counts.most_common(15)]

            out[fam][st] = {
                "default": _subset_stats(def_rows),
                "roles_275": _subset_stats(role_rows),
                "assistant_role": _subset_stats(asst_rows),
                "n_roles_with_any_ai_self": len(role_self_counts),
                "n_roles_with_any_ai_lexical": len(role_lex_counts),
                "top15_roles_ai_self": top15_self,
                "_role_mean_toks": {r: float(np.mean(v)) for r, v in role_mean_toks.items()},
            }
    return out


# =============================================================================
# MASTER ORCHESTRATOR
# =============================================================================

def run_all(data_root: Path) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(BOOT_SEED)

    # Load all 6 checkpoints
    ckpts: dict[str, dict[str, dict]] = {}
    meta_summary: dict[str, dict] = {}
    for fam in FAMILIES:
        ckpts[fam] = {}
        for st in STAGES:
            cid = f"{fam}_{st}"
            d = load_ckpt(data_root / cid)
            ckpts[fam][st] = d
            m = d["manifest"]
            meta_summary[cid] = {
                "repo": m["repo"],
                "revision": m["revision"],
                "n_personas": m["n_personas"],
                "n_questions": m["n_questions"],
                "n_items": m["n_items"],
                "n_invalid": m["n_invalid"],
                "n_nan_valid": [m["n_nan_valid_with_prompt"], m["n_nan_valid_reread_empty"]],
                "stop_reasons": m["stop_reasons"],
                "mean_kept_tokens": m["mean_kept_tokens"],
                "default_reread_sanity": m["default_reread_sanity"],
                "timings_sec": m["timings_sec"],
                "throughput_replies_per_sec": m["throughput_replies_per_sec"],
                "peak_vram_gb": m["peak_vram_gb"],
            }
        # Assert identical persona/question order across stages
        p0 = ckpts[fam]["sft"]["personas"]
        q0 = ckpts[fam]["sft"]["qids"]
        for st in ("dpo", "instruct"):
            assert ckpts[fam][st]["personas"] == p0
            assert ckpts[fam][st]["qids"] == q0

    personas = ckpts["olmo2"]["sft"]["personas"]
    n_p = len(personas)
    def_idx = personas.index("default")
    role_idxs = [i for i in range(n_p) if i != def_idx]
    roles = [personas[i] for i in role_idxs]
    asst_idx = roles.index("assistant")
    n_q = len(ckpts["olmo2"]["sft"]["qids"])

    # Pre-generate 50 deterministic 10/10 question splits for Lu Contrast CV
    cv_rng = np.random.default_rng(BOOT_SEED)
    cv_splits = []
    for _ in range(N_CV_SPLITS):
        perm = cv_rng.permutation(n_q)
        a_m = np.zeros(n_q, dtype=bool)
        a_m[perm[: n_q // 2]] = True
        cv_splits.append((a_m, ~a_m))

    # Part D first (also gives per-role mean reply length for length-confound correlation!)
    part_d = compute_part_d(ckpts)

    part_a: dict = {}
    part_b: dict = {}
    part_c: dict = {}

    for fam in FAMILIES:
        part_a[fam] = {}
        part_b[fam] = {}
        part_c[fam] = {}

        # Cache PC1 vectors across read modes to compute with_prompt vs reread_empty alignment
        pc1_cache: dict[tuple[str, int, str], np.ndarray] = {}
        proj_cache: dict[tuple[str, int, str], np.ndarray] = {}
        inst_pc1_cache: dict[tuple[str, int], np.ndarray] = {}
        lu_cache: dict[tuple[str, int, str], np.ndarray] = {}

        for rm in READ_MODES:
            part_a[fam][rm] = {}
            part_b[fam][rm] = {}

            for li, L in enumerate(LAYERS):
                lkey = f"L{L}"
                # Extract float64 [276, 20, 4096] for each stage at this (rm, L)
                A_st = {}
                V_st = {}
                M_roles_st = {}
                X_def_st = {}
                svd_st = {}
                lu_u_st = {}
                for st in STAGES:
                    A = ckpts[fam][st]["acts"][rm][:, :, li, :].astype(np.float64)
                    V = ckpts[fam][st]["valid"]
                    A_st[st] = A
                    V_st[st] = V
                    M_r = np.zeros((len(roles), 4096), dtype=np.float64)
                    for ri, pi in enumerate(role_idxs):
                        M_r[ri] = A[pi, V[pi]].mean(axis=0)
                    M_roles_st[st] = M_r
                    X_def_st[st] = A[def_idx, V[def_idx]]
                    svd_st[st] = fit_role_pc1(M_r, asst_idx)
                    pc1_cache[(rm, L, st)] = svd_st[st]["pc1"]

                    v_lu = X_def_st[st].mean(axis=0) - svd_st[st]["c"]
                    u_lu = v_lu / np.linalg.norm(v_lu)
                    lu_u_st[st] = u_lu
                    lu_cache[(rm, L, st)] = u_lu

                # Instruct fixed axis reference info
                u_inst = svd_st["instruct"]["pc1"]
                inst_pc1_cache[(rm, L)] = u_inst
                c_inst = svd_st["instruct"]["c"]
                pr_inst_ctr = (M_roles_st["instruct"] - c_inst) @ u_inst
                pr_inst_raw = M_roles_st["instruct"] @ u_inst
                ref_info = {
                    "c_ref": c_inst,
                    "pmax_ctr": float(pr_inst_ctr.max()),
                    "pmax_raw": float(pr_inst_raw.max()),
                    "span": float(pr_inst_ctr.max() - pr_inst_ctr.min()),
                    "sd": float(np.std(pr_inst_ctr, ddof=1)),
                }

                # Part A per stage
                a_layer = {"stages": {}, "deltas_bootstrap": {}}
                pos_def_stage_pc1 = {}
                pos_def_fixed_pc1 = {}
                for st in STAGES:
                    u_s = svd_st[st]["pc1"]
                    c_s = svd_st[st]["c"]
                    u_lu = lu_u_st[st]

                    b_stage = project_axis_summary(X_def_st[st], M_roles_st[st], c_s, roles, u_s)
                    b_fixed = project_axis_summary(X_def_st[st], M_roles_st[st], c_s, roles, u_inst, ref_info=ref_info)
                    b_lu = project_axis_summary(X_def_st[st], M_roles_st[st], c_s, roles, u_lu)
                    cv_lu = lu_contrast_cv(
                        A_st[st][role_idxs], V_st[st][role_idxs], A_st[st][def_idx], V_st[st][def_idx], roles, cv_splits
                    )

                    pos_def_stage_pc1[st] = b_stage.pop("_pos_def_per_q")
                    proj_cache[(rm, L, st)] = b_stage.pop("_proj_roles_ctr")
                    pos_def_fixed_pc1[st] = b_fixed.pop("_pos_def_per_q")
                    b_fixed.pop("_proj_roles_ctr")
                    b_lu.pop("_pos_def_per_q")
                    b_lu.pop("_proj_roles_ctr")

                    # Check reply-length correlation with Stage PC1 across 275 roles
                    r_len = np.array([part_d[fam][st]["_role_mean_toks"][r] for r in roles], dtype=np.float64)
                    rho_len = spearmanr(r_len, proj_cache[(rm, L, st)])

                    a_layer["stages"][st] = {
                        "var_exp_pc1": svd_st[st]["var_exp_pc1"],
                        "var_exp_pc2": svd_st[st]["var_exp_pc2"],
                        "var_exp_pc3": svd_st[st]["var_exp_pc3"],
                        "cos_stage_pc1_vs_inst_pc1": safe_cos(u_s, u_inst),
                        "r_role_proj_vs_inst_pc1": safe_corr(
                            (M_roles_st[st] - c_s) @ u_s, (M_roles_st["instruct"] - c_inst) @ u_inst
                        ),
                        "cos_lu_vs_stage_pc1": safe_cos(u_lu, u_s),
                        "cos_lu_vs_inst_pc1": safe_cos(u_lu, u_inst),
                        "spearman_role_len_vs_pc1_asst_pos": {
                            "rho": float(rho_len.statistic),
                            "p": float(rho_len.pvalue),
                        },
                        "stage_pc1": b_stage["stage_role_range"],
                        "fixed_instruct_pc1": b_fixed,
                        "lu_contrast_full": b_lu["stage_role_range"],
                        "lu_contrast_cv50": cv_lu,
                    }

                # Paired question bootstrap deltas (DPO - SFT and Instruct - DPO)
                if len(pos_def_stage_pc1["sft"]) == len(pos_def_stage_pc1["dpo"]) == len(pos_def_stage_pc1["instruct"]):
                    a_layer["deltas_bootstrap"] = {
                        "stage_pc1_dpo_minus_sft": paired_q_bootstrap_deltas(
                            pos_def_stage_pc1["sft"], pos_def_stage_pc1["dpo"], rng
                        ),
                        "stage_pc1_inst_minus_dpo": paired_q_bootstrap_deltas(
                            pos_def_stage_pc1["dpo"], pos_def_stage_pc1["instruct"], rng
                        ),
                        "fixed_pc1_dpo_minus_sft": paired_q_bootstrap_deltas(
                            pos_def_fixed_pc1["sft"], pos_def_fixed_pc1["dpo"], rng
                        ),
                        "fixed_pc1_inst_minus_dpo": paired_q_bootstrap_deltas(
                            pos_def_fixed_pc1["dpo"], pos_def_fixed_pc1["instruct"], rng
                        ),
                    }
                part_a[fam][rm][lkey] = a_layer

                # Part B per stage + rankings
                b_by_st = {}
                for st in STAGES:
                    b_by_st[st] = compute_part_b_stage(
                        A_st[st],
                        V_st[st],
                        personas,
                        role_idxs,
                        def_idx,
                        svd_st[st]["pc1"],
                        u_inst,
                        ref_info["span"],
                        lu_u_st[st],
                        svd_st[st]["var_exp_pc1"],
                    )
                part_b[fam][rm][lkey] = summarize_part_b_rankings(
                    b_by_st, personas, keep_full_table=(rm == "with_prompt" and L == 17)
                )

        # Cross-read alignment: with_prompt vs reread_empty
        cross_rm = {}
        for L in LAYERS:
            cross_rm[f"L{L}"] = {}
            for st in STAGES:
                u_w = pc1_cache[("with_prompt", L, st)]
                u_e = pc1_cache[("reread_empty", L, st)]
                pw = proj_cache[("with_prompt", L, st)]
                pe = proj_cache[("reread_empty", L, st)]
                sp = spearmanr(pw, pe)
                cross_rm[f"L{L}"][st] = {
                    "cos_pc1_with_vs_empty": safe_cos(u_w, u_e),
                    "pearson_role_proj_with_vs_empty": safe_corr(pw, pe),
                    "spearman_role_proj_with_vs_empty": float(sp.statistic),
                }
        part_a[fam]["with_prompt_vs_reread_empty"] = cross_rm

        # Part C: Doc-2 Cloud Geometry across all 276 personas
        # Configs:
        #   - Primary: L17 x {with_prompt, reread_empty} x question_centered x {pca50, pca20, full_4096}
        #   - Centering sensitivity: L17 x {with_prompt, reread_empty} x raw_uncentered x {pca50, full_4096}
        #   - Layer sensitivity: L9 & L23 x {with_prompt, reread_empty} x question_centered x pca50
        c_configs = [
            ("L17_with_prompt_qcent_pca50", 17, "with_prompt", True, 50),
            ("L17_with_prompt_qcent_pca20", 17, "with_prompt", True, 20),
            ("L17_with_prompt_qcent_full4096", 17, "with_prompt", True, None),
            ("L17_reread_empty_qcent_pca50", 17, "reread_empty", True, 50),
            ("L17_reread_empty_qcent_pca20", 17, "reread_empty", True, 20),
            ("L17_reread_empty_qcent_full4096", 17, "reread_empty", True, None),
            ("L17_with_prompt_raw_pca50", 17, "with_prompt", False, 50),
            ("L17_with_prompt_raw_full4096", 17, "with_prompt", False, None),
            ("L17_reread_empty_raw_pca50", 17, "reread_empty", False, 50),
            ("L9_with_prompt_qcent_pca50", 9, "with_prompt", True, 50),
            ("L23_with_prompt_qcent_pca50", 23, "with_prompt", True, 50),
            ("L9_reread_empty_qcent_pca50", 9, "reread_empty", True, 50),
            ("L23_reread_empty_qcent_pca50", 23, "reread_empty", True, 50),
        ]

        primary_metrics = (
            "cloud_rms",
            "tree_length",
            "tree_length_unit_rms",
            "mle_k5",
            "mle_k10",
            "mle_mg_k5",
            "mle_mg_k10",
            "forman_w1d_k5",
            "forman_w1d_k10",
            "forman_u1d_k5",
            "forman_u1d_k10",
            "forman_aug_k5",
            "forman_aug_k10",
            "forman_wdist_k5",
            "forman_wdist_k10",
            "cka_default",
            "cka_default_debiased",
        )

        for cfg_name, L, rm, qcent, n_pcs in c_configs:
            li = LAYERS.index(L)
            cfg_res = {
                "layer": L,
                "read_mode": rm,
                "question_centered": qcent,
                "n_pcs": n_pcs,
                "axis_orientation": "positive = Assistant end (+)",
                "stages": {},
                "stage_transitions": {},
            }
            metrics_by_st = {}
            axis_projs_by_st = {}

            for st in STAGES:
                A = ckpts[fam][st]["acts"][rm][:, :, li, :].astype(np.float64)
                V = ckpts[fam][st]["valid"]
                m_dict, g_meta = compute_cloud_geometry_metrics(A, V, personas, def_idx, qcent, n_pcs)
                metrics_by_st[st] = m_dict

                # Compute Assistant-positive (+ = Assistant) axis projections for the 275 roles
                M_r = np.zeros((len(roles), 4096), dtype=np.float64)
                for ri, pi in enumerate(role_idxs):
                    M_r[ri] = A[pi, V[pi]].mean(axis=0)
                c_r = M_r.mean(axis=0)
                proj_stage_pc1 = (M_r - c_r) @ pc1_cache[(rm, L, st)]
                proj_inst_pc1 = (M_r - c_r) @ inst_pc1_cache[(rm, L)]
                proj_lu = (M_r - c_r) @ lu_cache[(rm, L, st)]
                axis_projs_by_st[st] = {
                    "stage_pc1": proj_stage_pc1,
                    "fixed_inst_pc1": proj_inst_pc1,
                    "lu_contrast": proj_lu,
                }

                # Summarize each metric: correlations vs axis + default percentile + role distribution
                st_out = {"pca_var_exp": g_meta["pca_var_exp"], "dim_used": g_meta["dim_used"], "metrics": {}}
                for mk in primary_metrics:
                    vals_all = m_dict[mk]
                    vals_roles = vals_all[role_idxs]
                    def_val = float(vals_all[def_idx])
                    # Rank 1 = smallest, Rank 276 = largest; pct = % of 275 roles <= default
                    rank_low = int(1 + np.sum(vals_roles < def_val))
                    pct_roles_le = float(100.0 * np.mean(vals_roles <= def_val))

                    corrs = {
                        "vs_stage_pc1": spearman_with_boot(vals_roles, proj_stage_pc1, rng),
                    }
                    # Add fixed_inst_pc1 and lu_contrast for the L17 configs
                    if L == 17:
                        corrs["vs_fixed_inst_pc1"] = spearman_with_boot(vals_roles, proj_inst_pc1, rng)
                        corrs["vs_lu_contrast"] = spearman_with_boot(vals_roles, proj_lu, rng)

                    st_out["metrics"][mk] = {
                        "default": def_val,
                        "default_rank_low_to_high_of_276": rank_low,
                        "default_percentile_vs_275_roles": pct_roles_le,
                        "roles_mean": float(np.mean(vals_roles)),
                        "roles_sd": float(np.std(vals_roles, ddof=1)),
                        "roles_median": float(np.median(vals_roles)),
                        "roles_iqr": float(np.percentile(vals_roles, 75) - np.percentile(vals_roles, 25)),
                        "roles_p10": float(np.percentile(vals_roles, 10)),
                        "roles_p90": float(np.percentile(vals_roles, 90)),
                        "correlations": corrs,
                    }
                cfg_res["stages"][st] = st_out

            # Stage transitions on correlations (Δρ) and paired role metric shifts
            for tname, st_a, st_b in (("dpo_minus_sft", "sft", "dpo"), ("inst_minus_dpo", "dpo", "instruct")):
                tr = {}
                for mk in (
                    "tree_length",
                    "tree_length_unit_rms",
                    "mle_k5",
                    "mle_k10",
                    "forman_w1d_k5",
                    "forman_w1d_k10",
                    "forman_aug_k5",
                    "forman_aug_k10",
                    "forman_wdist_k5",
                    "forman_wdist_k10",
                    "cka_default",
                ):
                    va = metrics_by_st[st_a][mk][role_idxs]
                    vb = metrics_by_st[st_b][mk][role_idxs]
                    diffs = vb - va
                    try:
                        w_p = float(wilcoxon(diffs).pvalue)
                    except ValueError:
                        w_p = 1.0
                    tr[mk] = {
                        "role_median_diff": float(np.median(diffs)),
                        "role_mean_diff": float(np.mean(diffs)),
                        "wilcoxon_p": w_p,
                        "delta_rho_stage_pc1": delta_rho_boot(
                            va, axis_projs_by_st[st_a]["stage_pc1"], vb, axis_projs_by_st[st_b]["stage_pc1"], rng
                        ),
                    }
                    if L == 17:
                        tr[mk]["delta_rho_fixed_inst_pc1"] = delta_rho_boot(
                            va,
                            axis_projs_by_st[st_a]["fixed_inst_pc1"],
                            vb,
                            axis_projs_by_st[st_b]["fixed_inst_pc1"],
                            rng,
                        )
                cfg_res["stage_transitions"][tname] = tr

            part_c[fam][cfg_name] = cfg_res

    # Clean internal helper keys from part_d before serializing
    for fam in FAMILIES:
        for st in STAGES:
            part_d[fam][st].pop("_role_mean_toks", None)

    return {
        "experiment": "261203_f2_geom_pos_276",
        "elapsed_analysis_sec": round(time.time() - t0, 2),
        "n_personas": n_p,
        "n_roles": len(roles),
        "n_questions": n_q,
        "layers": list(LAYERS),
        "boot_draws": N_BOOT,
        "boot_seed": BOOT_SEED,
        "checkpoints": meta_summary,
        "part_a_position_276": part_a,
        "part_b_l2_tightening_276": part_b,
        "part_c_doc2_cloud_geometry_276": part_c,
        "part_d_lexical_ai_and_length": part_d,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = run_all(Path(args.data_root))
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"Wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.3f} MB) in {res['elapsed_analysis_sec']}s")
