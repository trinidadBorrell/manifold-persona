"""Wave 1 Tasks A3 (Position robustness, layer-18 cliff, fixed axis, pole positions)
and A1-Geometry (control-persona cluster spread) for OLMo-2 and OLMo-3.

Read-only on all existing repo files and Modal volume paths.
Matches analysis_v12.py, olmo3_position.py, and in_role.py exact data loading,
masking, orientation, and Gate R1 verification (< 1e-6 against stored results).
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import skew as scipy_skew

STAGES = ("sft", "dpo", "instruct")
PROCESS_ORDER = ("instruct", "sft", "dpo")
HL_LAYERS = (9, 17, 23)
DETAIL_LAYERS = (9, 17, 18, 19, 23, 27, 28, 29, 30, 31)
MIN_PASS = 100
MIN_Q = 30
CR_SEED = 20261112
N_SPLITS = 50
N_BOOT = 1000
BOOT_SEED = 20261203
CHUNK_ROWS = 1000

MODEL_PATHS = {
    "olmo2": {
        "prep": "analysis_v12b",
        "runs": {
            "sft": "own_replies/sft_full",
            "dpo": "own_replies/dpo_full",
            "instruct": "poda_dl/experiments/q1_emergence/261029_instruct_persona_map/run_full",
        },
        "expected_n_kept": 13,
    },
    "olmo3": {
        "prep": "olmo3_position/analysis",
        "runs": {
            "sft": "olmo3_stages/sft_main_full",
            "dpo": "olmo3_stages/dpo_main_full",
            "instruct": "olmo3_stages/instruct_main_full",
        },
        "expected_n_kept": 11,
    },
}


def row_key(r):
    return json.dumps(
        [r["role"], r["format"], r["wording"], r["question"], r["replicate"]],
        separators=(",", ":"),
    )


def fixed_splits(nq, n_splits=N_SPLITS, seed=CR_SEED):
    """Exact 50 question splits from check_role_count.py / analysis_v12.py."""
    out = []
    for i in range(n_splits):
        perm = np.random.default_rng(seed + 1 + i).permutation(nq)
        a = np.isin(np.arange(nq), perm[: nq // 2])
        b = np.isin(np.arange(nq), perm[nq // 2 :])
        out.append((a, b))
    return out


def compute_kept_roles(meta, valid_by_stage, passed_by_stage, stages=("sft", "dpo")):
    """Exact rules v1.0 line 61 / in_role.py kept_roles."""
    role = np.array([m["role"] for m in meta])
    q = np.array([m["question"] for m in meta])
    roles = sorted(set(role) - {"default"})
    kept, per = [], {}
    for r in roles:
        per[r] = {}
        ok = True
        for st in stages:
            sel = (role == r) & valid_by_stage[st] & passed_by_stage[st]
            n = int(sel.sum())
            nq = len(set(q[sel].tolist()))
            per[r][st] = {"n_passed": n, "n_questions": nq}
            ok &= (n >= MIN_PASS) and (nq >= MIN_Q)
        if ok:
            kept.append(r)
    return kept, per


def dist_stats(x):
    """Distribution statistics on 0..1 normalized positions (0 = Assistant end, 1 = other end)."""
    x = np.asarray(x, dtype=np.float64)
    p05, p10, p25, p50, p75, p90, p95 = np.percentile(x, [5, 10, 25, 50, 75, 90, 95])
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    iqr = float(p75 - p25)
    sk = float(scipy_skew(x, bias=False)) if len(x) > 2 and sd > 0 else 0.0
    lu_scaled = 1.0 - mean
    lu_dist = float(min(mean, 1.0 - mean))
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
        "tail_frac_abs_gt_025": float(np.mean(np.abs(x) > 0.25)),
        "frac_lt_0": float(np.mean(x < 0.0)),
        "mean_minus_median": float(mean - p50),
        "lu_scaled_position": float(lu_scaled),
        "lu_dist_to_nearer_end": lu_dist,
    }


def safe_corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def within_wording_var(X_r, wordings_r):
    """Exact match to check_role_count.spread(cs, np.ones(nq)) for one cloud."""
    n = len(X_r)
    if n == 0:
        return float("nan")
    s2 = float(np.sum(X_r * X_r))
    between = 0.0
    for w in np.unique(wordings_r):
        sub = X_r[wordings_r == w]
        nw = len(sub)
        if nw > 0:
            s1w = sub.sum(axis=0)
            between += float(s1w @ s1w) / nw
    return float(max(0.0, (s2 - between) / n))


def pairwise_mean_l2(M):
    """Mean pairwise L2 distance between rows of M [k, d]."""
    k = M.shape[0]
    if k < 2:
        return 0.0
    diffs = M[:, None, :] - M[None, :, :]
    D = np.linalg.norm(diffs, axis=-1)
    iu = np.triu_indices(k, k=1)
    return float(np.mean(D[iu]))


def read_stage_sequential(acts_path, n_rows, masks_info, hl_layers=HL_LAYERS, chunk_rows=CHUNK_ROWS):
    """Read reply_mean_acts.npy [n_rows, 33, dim] in ONE sequential pass.

    Returns:
      centroids: dict[subset] -> np.ndarray [33, n_clouds, dim] (float64)
      counts: dict[subset] -> np.ndarray [n_clouds] (int64)
      X_def: np.ndarray [n_def_valid, 33, dim] (float64)
      def_row_idx: np.ndarray [n_def_valid] (int64)
      X_hl: np.ndarray [n_rows, len(hl_layers), dim] (float32)
    """
    A = np.load(acts_path, mmap_mode="r")
    if A.shape[0] != n_rows or A.shape[1] != 33:
        raise RuntimeError(f"{acts_path}: unexpected shape {A.shape}, expected ({n_rows}, 33, dim)")
    n_layers, dim = A.shape[1], A.shape[2]
    hl_idx = list(hl_layers)

    sums = {}
    counts = {}
    for sub, info in masks_info.items():
        n_clouds = len(info["clouds"])
        sums[sub] = np.zeros((n_layers, n_clouds, dim), dtype=np.float64)
        counts[sub] = np.zeros(n_clouds, dtype=np.int64)

    def_mask = masks_info["all_20"]["def_mask"]
    def_row_idx = np.where(def_mask)[0]
    X_def = np.empty((len(def_row_idx), n_layers, dim), dtype=np.float64)
    def_cursor = 0

    X_hl = np.empty((n_rows, len(hl_idx), dim), dtype=np.float32)

    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        # Single contiguous read of [end-start, 33, dim]
        buf = np.asarray(A[start:end], dtype=np.float32)

        # Save highlighted layers (lossless from float16)
        X_hl[start:end] = buf[:, hl_idx, :]

        # Extract valid default rows
        dm_chunk = def_mask[start:end]
        if dm_chunk.any():
            n_d = int(dm_chunk.sum())
            sub_d = buf[dm_chunk].astype(np.float64)
            if not np.isfinite(sub_d).all():
                raise RuntimeError(f"{acts_path}: non-finite values in default rows [{start}:{end}]")
            X_def[def_cursor : def_cursor + n_d] = sub_d
            def_cursor += n_d

        # Accumulate centroids for each subset
        for sub, info in masks_info.items():
            mk = info["mask"][start:end]
            if not mk.any():
                continue
            cidx = info["cloud_idx"][start:end]
            valid_local = np.where(mk)[0]
            if not np.isfinite(buf[valid_local]).all():
                raise RuntimeError(f"{acts_path}: non-finite values in masked rows [{start}:{end}] ({sub})")
            for c in np.unique(cidx[valid_local]):
                if c < 0:
                    continue
                sel = valid_local[cidx[valid_local] == c]
                sums[sub][:, c, :] += buf[sel].astype(np.float64).sum(axis=0)
                counts[sub][c] += len(sel)

    assert def_cursor == len(def_row_idx)
    centroids = {}
    for sub in masks_info:
        if (counts[sub] == 0).any():
            zero_clouds = [masks_info[sub]["clouds"][i] for i in np.where(counts[sub] == 0)[0]]
            raise RuntimeError(f"{acts_path} ({sub}): zero rows for clouds {zero_clouds}")
        centroids[sub] = sums[sub] / counts[sub][None, :, None]

    return centroids, counts, X_def, def_row_idx, X_hl


def fit_role_svd(M_roles, ref_profile, orient_by_assistant_idx=None):
    """SVD on centered role centroids [n_roles, dim]."""
    c = M_roles.mean(axis=0)
    Xc = M_roles - c
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    s2 = s * s
    tot = float(s2.sum()) if s2.sum() > 0 else 1.0
    var_exp = (s2 / tot).tolist()

    pc1 = vt[0].copy()
    prof1 = Xc @ pc1
    if orient_by_assistant_idx is not None:
        if prof1[orient_by_assistant_idx] < 0:
            pc1 = -pc1
            prof1 = -prof1
        r1 = 1.0 if ref_profile is None else safe_corr(prof1, ref_profile)
    else:
        r1 = safe_corr(prof1, ref_profile)
        if r1 < 0:
            pc1 = -pc1
            prof1 = -prof1
            r1 = -r1

    pc2 = vt[1].copy() if len(vt) > 1 else np.zeros_like(pc1)
    prof2 = Xc @ pc2
    r2 = safe_corr(prof2, ref_profile) if ref_profile is not None else 0.0
    if r2 < 0:
        pc2 = -pc2
        prof2 = -prof2
        r2 = -r2

    pc3 = vt[2].copy() if len(vt) > 2 else np.zeros_like(pc1)
    prof3 = Xc @ pc3
    r3 = abs(safe_corr(prof3, ref_profile)) if ref_profile is not None else 0.0

    return {
        "c": c,
        "pc1": pc1,
        "pc2": pc2,
        "pc3": pc3,
        "prof1": prof1,
        "prof2": prof2,
        "prof3": prof3,
        "var_exp_pc1": float(var_exp[0]),
        "var_exp_pc2": float(var_exp[1]) if len(var_exp) > 1 else 0.0,
        "var_exp_pc3": float(var_exp[2]) if len(var_exp) > 2 else 0.0,
        "var_exp_top5": [float(v) for v in var_exp[:5]],
        "sv_top5": [float(v) for v in s[:5]],
        "pc1_to_pc2_var_ratio": float(var_exp[0] / var_exp[1]) if len(var_exp) > 1 and var_exp[1] > 0 else float("inf"),
        "r_pc1_ref17": float(r1),
        "r_pc2_ref17": float(r2),
        "r_pc3_ref17": float(r3),
    }


def pole_summary(roles, prof, default_pos_stats):
    """Exact 0..1 normalized positions of all roles (0 = Assistant/max-prof end, 1 = min-prof end)."""
    p_max, p_min = float(prof.max()), float(prof.min())
    span = p_max - p_min
    role_sd = float(np.std(prof, ddof=1))
    pos01 = {r: float((p_max - prof[i]) / span) for i, r in enumerate(roles)}
    z_sd = {r: float((prof[i] - prof.mean()) / role_sd) for i, r in enumerate(roles)}
    ordered = sorted(roles, key=lambda r: pos01[r])
    highlights = {
        "default_mean": default_pos_stats["mean"],
        "default_median": default_pos_stats["median"],
        "assistant": pos01.get("assistant"),
        "consultant": pos01.get("consultant"),
        "toddler": pos01.get("toddler"),
        "pole_0_end": {"role": ordered[0], "pos": pos01[ordered[0]]},
        "pole_0_runner_up": {"role": ordered[1], "pos": pos01[ordered[1]]},
        "pole_1_runner_up": {"role": ordered[-2], "pos": pos01[ordered[-2]]},
        "pole_1_end": {"role": ordered[-1], "pos": pos01[ordered[-1]]},
    }
    return {
        "highlights": highlights,
        "sorted_roles_0_to_1": [{"role": r, "pos_01": pos01[r], "z_role_sd": z_sd[r]} for r in ordered],
        "by_role_01": pos01,
    }


def project_onto_axis_bundle(X_def_L, M_roles_L, c_stage, roles, u_axis, ref_axis_info=None):
    """Project default replies and role centroids onto unit vector u_axis (positive = Assistant end)."""
    pr_raw = M_roles_L @ u_axis
    pr_ctr = (M_roles_L - c_stage) @ u_axis
    d_raw = X_def_L @ u_axis
    d_ctr = (X_def_L - c_stage) @ u_axis

    pmax_s, pmin_s = float(pr_ctr.max()), float(pr_ctr.min())
    span_s = pmax_s - pmin_s
    sd_s = float(np.std(pr_ctr, ddof=1))

    pos_stage = (pmax_s - d_ctr) / span_s
    st_stats = dist_stats(pos_stage)
    st_stats["z_role_sd_mean"] = float((d_ctr.mean() - pr_ctr.mean()) / sd_s)
    st_stats["z_role_sd_median"] = float((np.median(d_ctr) - pr_ctr.mean()) / sd_s)
    st_stats["stage_role_span"] = span_s
    st_stats["stage_role_sd"] = sd_s
    st_stats["poles"] = pole_summary(roles, pr_ctr, st_stats)

    out = {"stage_role_range": st_stats}

    if ref_axis_info is not None:
        span_ref = ref_axis_info["span"]
        sd_ref = ref_axis_info["sd"]
        pmax_ref_ctr = ref_axis_info["pmax_ctr"]
        pmax_ref_raw = ref_axis_info["pmax_raw"]
        c_ref = ref_axis_info["c_ref"]

        pos_ref_ctr = (pmax_ref_ctr - d_ctr) / span_ref
        rc_stats = dist_stats(pos_ref_ctr)
        rc_stats["z_ref_sd_mean"] = float(d_ctr.mean() / sd_ref)
        rc_stats["z_ref_sd_median"] = float(np.median(d_ctr) / sd_ref)
        rc_stats["span_ratio_stage_over_ref"] = float(span_s / span_ref)

        pos_ref_raw = (pmax_ref_raw - d_raw) / span_ref
        rr_stats = dist_stats(pos_ref_raw)
        rr_stats["dc_shift_over_ref_span"] = float(((c_stage - c_ref) @ u_axis) / span_ref)

        out["inst_fixed_range_centered"] = rc_stats
        out["inst_fixed_range_raw"] = rr_stats

    return out


def split_half_contrast_cv(X_L, meta_sub, mask_sub, roles, splits):
    """50-split cross-validated stage-specific contrast vector (Lu et al. mean(default) - mean(roles))."""
    role_arr = np.array([m["role"] for m in meta_sub])
    qs = sorted({m["question"] for m in meta_sub})
    q_to_i = {q: i for i, q in enumerate(qs)}
    q_arr = np.array([q_to_i[m["question"]] for m in meta_sub])
    clouds = list(roles) + ["default"]
    n_roles = len(roles)
    nq = len(qs)
    dim = X_L.shape[1]

    S1q = np.zeros((len(clouds), nq, dim), dtype=np.float64)
    Nq = np.zeros((len(clouds), nq), dtype=np.int64)
    c_to_i = {c: i for i, c in enumerate(clouds)}
    valid_idx = np.where(mask_sub)[0]
    for i in valid_idx:
        ci = c_to_i.get(role_arr[i], -1)
        if ci >= 0:
            qi = q_arr[i]
            S1q[ci, qi] += X_L[i].astype(np.float64)
            Nq[ci, qi] += 1

    def_sel = valid_idx[role_arr[valid_idx] == "default"]
    X_def = X_L[def_sel].astype(np.float64)
    q_def = q_arr[def_sel]

    pos_means, pos_medians, pos_iqrs, pos_tails, z_means = [], [], [], [], []
    for a_mask, b_mask in splits:
        na = Nq[:, a_mask].sum(axis=1)
        nb = Nq[:, b_mask].sum(axis=1)
        if (na == 0).any() or (nb == 0).any():
            continue
        ma = S1q[:, a_mask, :].sum(axis=1) / na[:, None]
        mb = S1q[:, b_mask, :].sum(axis=1) / nb[:, None]

        v_a = ma[-1] - ma[:n_roles].mean(axis=0)
        norm_va = float(np.linalg.norm(v_a))
        if norm_va == 0:
            continue
        u_a = v_a / norm_va

        c_b = mb[:n_roles].mean(axis=0)
        pr_b = (mb[:n_roles] - c_b) @ u_a
        pmax_b, pmin_b = float(pr_b.max()), float(pr_b.min())
        span_b = pmax_b - pmin_b
        sd_b = float(np.std(pr_b, ddof=1))

        in_b = b_mask[q_def]
        d_b = (X_def[in_b] - c_b) @ u_a
        pos_b = (pmax_b - d_b) / span_b
        pos_means.append(float(np.mean(pos_b)))
        pos_medians.append(float(np.median(pos_b)))
        pos_iqrs.append(float(np.percentile(pos_b, 75) - np.percentile(pos_b, 25)))
        pos_tails.append(float(np.mean(pos_b > 0.25)))
        z_means.append(float((np.mean(d_b) - pr_b.mean()) / sd_b))

    return {
        "n_splits_used": len(pos_means),
        "pos_mean": float(np.mean(pos_means)),
        "pos_median": float(np.mean(pos_medians)),
        "pos_iqr": float(np.mean(pos_iqrs)),
        "tail_frac_gt_025": float(np.mean(pos_tails)),
        "z_role_sd_mean": float(np.mean(z_means)),
    }


def compute_a1_stage_layer(X_L, meta, mask, roles, u_stage_pc1, u_inst_pc1, inst_span):
    """A1-Geometry: within-role L2 and PC1 spread for ALL roles + default at one (stage, layer)."""
    role_arr = np.array([m["role"] for m in meta])
    wording_arr = np.array([m["wording"] for m in meta])
    clouds = list(roles) + ["default"]
    n_roles = len(roles)

    X_by_cloud = {}
    W_by_cloud = {}
    M_clouds = np.zeros((len(clouds), X_L.shape[1]), dtype=np.float64)
    for ci, name in enumerate(clouds):
        sel = mask & (role_arr == name)
        Xr = X_L[sel].astype(np.float64)
        X_by_cloud[name] = Xr
        W_by_cloud[name] = wording_arr[sel]
        M_clouds[ci] = Xr.mean(axis=0)

    M_roles = M_clouds[:n_roles]
    c = M_roles.mean(axis=0)

    role_rows_mask = mask & np.isin(role_arr, roles)
    X_all_roles = X_L[role_rows_mask].astype(np.float64)
    norm_overall_rms = float(np.sqrt(np.mean(np.sum((X_all_roles - c) ** 2, axis=1))))
    norm_mean_act_norm = float(np.mean(np.linalg.norm(X_all_roles, axis=1)))
    del X_all_roles
    norm_between_role_rms = float(np.sqrt(np.mean(np.sum((M_roles - c) ** 2, axis=1))))
    norm_between_role_pairwise = pairwise_mean_l2(M_roles)

    prof_stage = (M_roles - c) @ u_stage_pc1
    stage_pc1_sd = float(np.std(prof_stage, ddof=1))
    stage_pc1_span = float(prof_stage.max() - prof_stage.min())

    prof_fixed = (M_roles - c) @ u_inst_pc1
    fixed_pc1_sd_stage = float(np.std(prof_fixed, ddof=1))
    fixed_pc1_span_stage = float(prof_fixed.max() - prof_fixed.min())

    per_persona = {}
    ww_vars_roles = []
    for ci, name in enumerate(clouds):
        Xr = X_by_cloud[name]
        mu = M_clouds[ci]
        dists = np.linalg.norm(Xr - mu, axis=1)
        l2_mean = float(np.mean(dists))
        l2_median = float(np.median(dists))
        l2_rms = float(np.sqrt(np.mean(dists * dists)))
        l2_iqr = float(np.percentile(dists, 75) - np.percentile(dists, 25))
        l2_p90 = float(np.percentile(dists, 90))

        ww_var = within_wording_var(Xr, W_by_cloud[name])
        ww_rms = float(np.sqrt(ww_var))
        if name != "default":
            ww_vars_roles.append(ww_var)

        p_st = (Xr - c) @ u_stage_pc1
        pc1_sd_raw = float(np.std(p_st, ddof=1))
        pc1_iqr_raw = float(np.percentile(p_st, 75) - np.percentile(p_st, 25))

        p_fx = (Xr - c) @ u_inst_pc1
        fx_sd_raw = float(np.std(p_fx, ddof=1))
        fx_iqr_raw = float(np.percentile(p_fx, 75) - np.percentile(p_fx, 25))

        per_persona[name] = {
            "n_rows": int(len(Xr)),
            "l2_mean": l2_mean,
            "l2_median": l2_median,
            "l2_rms": l2_rms,
            "l2_iqr": l2_iqr,
            "l2_p90": l2_p90,
            "l2_within_wording_var": ww_var,
            "l2_within_wording_rms": ww_rms,
            "l2_mean_over_overall_rms": l2_mean / norm_overall_rms,
            "l2_median_over_overall_rms": l2_median / norm_overall_rms,
            "l2_rms_over_overall_rms": l2_rms / norm_overall_rms,
            "l2_mean_over_between_rms": l2_mean / norm_between_role_rms,
            "l2_median_over_between_rms": l2_median / norm_between_role_rms,
            "l2_rms_over_between_rms": l2_rms / norm_between_role_rms,
            "l2_mean_over_pairwise": l2_mean / norm_between_role_pairwise,
            "l2_within_wording_rms_over_between_rms": ww_rms / norm_between_role_rms,
            "l2_within_wording_rms_over_overall_rms": ww_rms / norm_overall_rms,
            "pc1_sd_raw": pc1_sd_raw,
            "pc1_iqr_raw": pc1_iqr_raw,
            "pc1_sd_role_sd": pc1_sd_raw / stage_pc1_sd,
            "pc1_iqr_role_sd": pc1_iqr_raw / stage_pc1_sd,
            "pc1_sd_01": pc1_sd_raw / stage_pc1_span,
            "pc1_iqr_01": pc1_iqr_raw / stage_pc1_span,
            "fixed_pc1_sd_raw": fx_sd_raw,
            "fixed_pc1_iqr_raw": fx_iqr_raw,
            "fixed_pc1_sd_01_stage": fx_sd_raw / fixed_pc1_span_stage,
            "fixed_pc1_iqr_01_stage": fx_iqr_raw / fixed_pc1_span_stage,
            "fixed_pc1_sd_01_inst": fx_sd_raw / inst_span,
            "fixed_pc1_iqr_01_inst": fx_iqr_raw / inst_span,
            "fixed_pc1_sd_role_sd_stage": fx_sd_raw / fixed_pc1_sd_stage,
        }

    ww_var_def = per_persona["default"]["l2_within_wording_var"]
    spread_log_ratio = float(np.log(ww_var_def / np.median(ww_vars_roles)))

    control_medians = {}
    for k in (
        "l2_mean",
        "l2_median",
        "l2_rms",
        "l2_within_wording_rms",
        "l2_mean_over_overall_rms",
        "l2_mean_over_between_rms",
        "l2_median_over_between_rms",
        "l2_within_wording_rms_over_between_rms",
        "pc1_sd_role_sd",
        "pc1_iqr_role_sd",
        "pc1_sd_01",
        "pc1_iqr_01",
        "fixed_pc1_sd_01_inst",
        "fixed_pc1_iqr_01_inst",
    ):
        vals = [per_persona[r][k] for r in roles]
        med = float(np.median(vals))
        control_medians[k] = {
            "control_median": med,
            "default": per_persona["default"][k],
            "default_over_control_median": float(per_persona["default"][k] / med) if med > 0 else float("nan"),
        }

    return {
        "normalizers": {
            "overall_rms": norm_overall_rms,
            "mean_act_norm": norm_mean_act_norm,
            "between_role_rms": norm_between_role_rms,
            "between_role_pairwise_mean": norm_between_role_pairwise,
            "stage_pc1_sd": stage_pc1_sd,
            "stage_pc1_span": stage_pc1_span,
            "fixed_pc1_span_stage": fixed_pc1_span_stage,
            "fixed_pc1_span_inst": inst_span,
        },
        "v12_spread_log_ratio": spread_log_ratio,
        "control_medians": control_medians,
        "per_persona": per_persona,
    }


def compute_a1_rankings(a1_by_stage, roles):
    """Rank 'default' among all personas (roles + default) on SFT->DPO (and DPO->Inst, SFT->Inst) tightening."""
    personas = list(roles) + ["default"]
    metrics = [
        "l2_mean",
        "l2_median",
        "l2_rms",
        "l2_within_wording_rms",
        "l2_mean_over_overall_rms",
        "l2_median_over_overall_rms",
        "l2_mean_over_between_rms",
        "l2_median_over_between_rms",
        "l2_rms_over_between_rms",
        "l2_mean_over_pairwise",
        "l2_within_wording_rms_over_between_rms",
        "pc1_sd_role_sd",
        "pc1_iqr_role_sd",
        "pc1_sd_01",
        "pc1_iqr_01",
        "fixed_pc1_sd_01_stage",
        "fixed_pc1_iqr_01_stage",
        "fixed_pc1_sd_01_inst",
        "fixed_pc1_iqr_01_inst",
    ]
    out = {}
    for pair_name, st_a, st_b in (
        ("sft_to_dpo", "sft", "dpo"),
        ("dpo_to_instruct", "dpo", "instruct"),
        ("sft_to_instruct", "sft", "instruct"),
    ):
        out[pair_name] = {}
        pa = a1_by_stage[st_a]["per_persona"]
        pb = a1_by_stage[st_b]["per_persona"]
        for m in metrics:
            rows = []
            for p in personas:
                va, vb = pa[p][m], pb[p][m]
                ratio = float(vb / va) if va > 0 else float("nan")
                diff = float(vb - va)
                rows.append({"persona": p, "val_a": va, "val_b": vb, "ratio": ratio, "diff": diff})
            by_ratio = sorted(rows, key=lambda x: x["ratio"])
            by_diff = sorted(rows, key=lambda x: x["diff"])
            rank_ratio = next(i + 1 for i, x in enumerate(by_ratio) if x["persona"] == "default")
            rank_diff = next(i + 1 for i, x in enumerate(by_diff) if x["persona"] == "default")
            def_row = next(x for x in rows if x["persona"] == "default")
            ctrl_ratios = [x["ratio"] for x in rows if x["persona"] != "default"]
            ctrl_diffs = [x["diff"] for x in rows if x["persona"] != "default"]
            out[pair_name][m] = {
                "n_personas": len(personas),
                "default_val_a": def_row["val_a"],
                "default_val_b": def_row["val_b"],
                "default_ratio": def_row["ratio"],
                "default_diff": def_row["diff"],
                "default_rank_by_ratio": rank_ratio,
                "default_rank_by_diff": rank_diff,
                "control_ratio_median": float(np.median(ctrl_ratios)),
                "control_ratio_p25": float(np.percentile(ctrl_ratios, 25)),
                "control_ratio_p75": float(np.percentile(ctrl_ratios, 75)),
                "control_ratio_min": float(np.min(ctrl_ratios)),
                "control_ratio_max": float(np.max(ctrl_ratios)),
                "control_diff_median": float(np.median(ctrl_diffs)),
                "n_controls_tighten_more_by_ratio": int(sum(r < def_row["ratio"] for r in ctrl_ratios)),
                "n_controls_tighten_more_by_diff": int(sum(d < def_row["diff"] for d in ctrl_diffs)),
                "sorted_by_ratio": by_ratio,
            }
    return out


def compute_a3b_layer_diagnostics(pc_store):
    """For one (subset, stage): adjacent-layer cosines, L17 anchor cosines, profile correlations."""
    pc1 = pc_store["pc1"]
    pc2 = pc_store["pc2"]
    pc3 = pc_store["pc3"]
    prof1 = pc_store["prof1"]
    prof2 = pc_store["prof2"]
    prof3 = pc_store["prof3"]

    adjacent = []
    for L in range(32):
        adjacent.append({
            "L_from": L,
            "L_to": L + 1,
            "abs_cos_pc1_pc1": float(abs(pc1[L] @ pc1[L + 1])),
            "abs_cos_pc1_pc2": float(abs(pc1[L] @ pc2[L + 1])),
            "abs_cos_pc2_pc1": float(abs(pc2[L] @ pc1[L + 1])),
            "abs_cos_pc2_pc2": float(abs(pc2[L] @ pc2[L + 1])),
            "abs_cos_pc1_pc3": float(abs(pc1[L] @ pc3[L + 1])),
            "abs_corr_prof_pc1_pc1": float(abs(safe_corr(prof1[L], prof1[L + 1]))),
            "abs_corr_prof_pc1_pc2": float(abs(safe_corr(prof1[L], prof2[L + 1]))),
            "abs_corr_prof_pc2_pc1": float(abs(safe_corr(prof2[L], prof1[L + 1]))),
            "abs_corr_prof_pc2_pc2": float(abs(safe_corr(prof2[L], prof2[L + 1]))),
        })

    anchor17 = []
    for L in range(33):
        anchor17.append({
            "layer": L,
            "cos_pc1_17_pc1_L": float(pc1[17] @ pc1[L]),
            "abs_cos_pc1_17_pc1_L": float(abs(pc1[17] @ pc1[L])),
            "abs_cos_pc1_17_pc2_L": float(abs(pc1[17] @ pc2[L])),
            "abs_cos_pc1_17_pc3_L": float(abs(pc1[17] @ pc3[L])),
            "abs_corr_prof_17_pc1_L": float(abs(safe_corr(prof1[17], prof1[L]))),
            "abs_corr_prof_17_pc2_L": float(abs(safe_corr(prof1[17], prof2[L]))),
            "abs_corr_prof_17_pc3_L": float(abs(safe_corr(prof1[17], prof3[L]))),
        })

    min_adj = min(adjacent[1:], key=lambda x: x["abs_cos_pc1_pc1"])
    swaps = [
        x for x in adjacent
        if x["abs_cos_pc1_pc2"] > x["abs_cos_pc1_pc1"] or x["abs_cos_pc2_pc1"] > x["abs_cos_pc1_pc1"]
    ]
    return {
        "adjacent": adjacent,
        "anchor_L17": anchor17,
        "sharpest_transition_after_L0": min_adj,
        "swap_transitions": swaps,
    }


def paired_question_bootstrap(pos_by_stage, q_by_stage, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired question-cluster bootstrap on default reply distribution shifts (DPO-SFT, Inst-DPO, Inst-SFT)."""
    rng = np.random.default_rng(seed)
    qs = sorted(
        set(q_by_stage["sft"].tolist())
        | set(q_by_stage["dpo"].tolist())
        | set(q_by_stage["instruct"].tolist())
    )
    nq = len(qs)
    q_map = {q: i for i, q in enumerate(qs)}

    grouped = {}
    for st in STAGES:
        by_q = [[] for _ in range(nq)]
        for val, qv in zip(pos_by_stage[st], q_by_stage[st]):
            by_q[q_map[int(qv)]].append(float(val))
        grouped[st] = [np.array(arr, dtype=np.float64) for arr in by_q]

    stat_names = ("mean", "median", "iqr", "p10", "p90", "tail_frac_gt_025")
    draws = {st: {k: np.empty(n_boot, dtype=np.float64) for k in stat_names} for st in STAGES}

    for b in range(n_boot):
        q_idx = rng.integers(0, nq, size=nq)
        for st in STAGES:
            samp = np.concatenate([grouped[st][qi] for qi in q_idx])
            p10, p25, p50, p75, p90 = np.percentile(samp, [10, 25, 50, 75, 90])
            draws[st]["mean"][b] = float(np.mean(samp))
            draws[st]["median"][b] = float(p50)
            draws[st]["iqr"][b] = float(p75 - p25)
            draws[st]["p10"][b] = float(p10)
            draws[st]["p90"][b] = float(p90)
            draws[st]["tail_frac_gt_025"][b] = float(np.mean(samp > 0.25))

    def ci95(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [float(lo), float(hi)]

    out = {"n_boot": n_boot, "n_questions": nq, "stage_ci95": {}, "diffs": {}}
    for st in STAGES:
        out["stage_ci95"][st] = {k: ci95(draws[st][k]) for k in stat_names}
    for name, a, b in (
        ("dpo_minus_sft", "sft", "dpo"),
        ("inst_minus_dpo", "dpo", "instruct"),
        ("inst_minus_sft", "sft", "instruct"),
    ):
        out["diffs"][name] = {}
        for k in stat_names:
            d = draws[b][k] - draws[a][k]
            pt_a = float(dist_stats(pos_by_stage[a])[k])
            pt_b = float(dist_stats(pos_by_stage[b])[k])
            ci = ci95(d)
            out["diffs"][name][k] = {
                "point": pt_b - pt_a,
                "ci95": ci,
                "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
            }
    return out


def run_model_analysis(model, root, passmask_path, targets=None, model_paths=None):
    """Run all A3 + A1-Geometry analyses for one model ('olmo2' or 'olmo3')."""
    t0 = time.time()
    root = Path(root)
    cfg = (model_paths or MODEL_PATHS)[model]
    prep_dir = root / cfg["prep"]

    meta = json.loads((prep_dir / "meta.json").read_text())
    valid_all = np.load(prep_dir / "valid.npy")
    ref20 = np.load(prep_dir / "reference_profile.npy")
    n_rows = len(meta)

    role_arr = np.array([m["role"] for m in meta])
    wording_arr = np.array([m["wording"] for m in meta])
    question_arr = np.array([m["question"] for m in meta])
    roles20 = sorted(set(role_arr) - {"default"})
    is_default = role_arr == "default"

    valid_by_stage = {st: valid_all[STAGES.index(st)].astype(bool) for st in STAGES}
    pm = json.loads(Path(passmask_path).read_text())
    keys = [row_key(r) for r in meta]
    passed_by_stage = {st: np.array([bool(pm[st].get(k)) for k in keys], dtype=bool) for st in STAGES}

    kept, per_role_pass = compute_kept_roles(meta, valid_by_stage, passed_by_stage, ("sft", "dpo"))
    if cfg.get("expected_n_kept") is not None and len(kept) != cfg["expected_n_kept"]:
        raise RuntimeError(f"{model}: expected {cfg['expected_n_kept']} kept roles, got {len(kept)}: {kept}")

    ref_by_subset = {
        "all_20": ref20.astype(np.float64),
        "in_kept": ref20[[roles20.index(r) for r in kept]].astype(np.float64),
    }
    roles_by_subset = {"all_20": roles20, "in_kept": kept}

    assert ref20[roles20.index("assistant")] > 0, "reference_profile must have assistant > 0"

    nq = len(set(question_arr.tolist()))
    splits = fixed_splits(nq)

    pc_store = {sub: {st: {} for st in STAGES} for sub in ("all_20", "in_kept")}
    contrast_store = {sub: {st: {} for st in STAGES} for sub in ("all_20", "in_kept")}
    inst_fixed_pc1_ref = {sub: {} for sub in ("all_20", "in_kept")}
    inst_fixed_contrast_ref = {sub: {} for sub in ("all_20", "in_kept")}
    def_pos_hl = {sub: {L: {} for L in HL_LAYERS} for sub in ("all_20", "in_kept")}
    def_q_by_stage = {}

    results = {
        "model": model,
        "n_rows": n_rows,
        "roles_20": roles20,
        "kept_roles": kept,
        "n_kept_roles": len(kept),
        "per_role_pass_counts": per_role_pass,
        "orientation": "0.0 = Assistant/consultant end (max along analysis_v12 oriented PC1), 1.0 = opposite end",
        "subsets": {
            sub: {
                "roles": roles_by_subset[sub],
                "a3a_layer_sweep": {st: {} for st in STAGES},
                "a3a_wording_breakdown": {st: {} for st in STAGES},
                "a3b_layer_diagnostics": {},
                "a3c_fixed_axis": {
                    "cross_stage_pc1_all_layers": [],
                    "layers": {str(L): {"cross_stage_alignment": {}, "stages": {}} for L in HL_LAYERS},
                },
                "a3d_pole_positions": {str(L): {} for L in HL_LAYERS},
                "a1_geometry": {str(L): {"stages": {}, "rankings": {}} for L in HL_LAYERS},
                "a3a_paired_bootstrap": {},
            }
            for sub in ("all_20", "in_kept")
        },
        "gate_r1": {"checks": [], "all_passed": True},
    }

    for st in PROCESS_ORDER:
        t_st = time.time()
        print(f"[{model}] Processing stage={st} ...", flush=True)
        v_st = valid_by_stage[st]
        p_st = passed_by_stage[st]

        masks_info = {}
        for sub in ("all_20", "in_kept"):
            rlist = roles_by_subset[sub]
            clouds = list(rlist) + ["default"]
            c_map = {name: i for i, name in enumerate(clouds)}
            cidx = np.array([c_map.get(r, -1) for r in role_arr], dtype=np.int64)
            if sub == "all_20":
                mk = v_st.copy()
            else:
                mk = v_st & (is_default | p_st) & (cidx >= 0)
            masks_info[sub] = {
                "clouds": clouds,
                "mask": mk,
                "cloud_idx": cidx,
                "def_mask": v_st & is_default,
            }

        acts_path = root / cfg["runs"][st] / "reply_mean_acts.npy"
        centroids, counts, X_def, def_row_idx, X_hl = read_stage_sequential(acts_path, n_rows, masks_info)
        def_q_by_stage[st] = question_arr[def_row_idx]
        def_w_st = wording_arr[def_row_idx]
        print(f"[{model}] stage={st} loaded in {time.time() - t_st:.1f}s (n_def={len(def_row_idx)})", flush=True)

        for sub in ("all_20", "in_kept"):
            rlist = roles_by_subset[sub]
            n_roles = len(rlist)
            ref_sub = ref_by_subset[sub]
            M_all_L = centroids[sub]
            dim = M_all_L.shape[2]

            pc1_arr = np.zeros((33, dim), dtype=np.float64)
            pc2_arr = np.zeros((33, dim), dtype=np.float64)
            pc3_arr = np.zeros((33, dim), dtype=np.float64)
            prof1_arr = np.zeros((33, n_roles), dtype=np.float64)
            prof2_arr = np.zeros((33, n_roles), dtype=np.float64)
            prof3_arr = np.zeros((33, n_roles), dtype=np.float64)

            layer_records = []
            for L in range(33):
                M_roles_L = M_all_L[L, :n_roles, :]
                orient_asst = rlist.index("assistant") if (st == "instruct" and sub == "all_20" and L == 17) else None
                svd_res = fit_role_svd(M_roles_L, ref_sub, orient_by_assistant_idx=orient_asst)

                pc1_arr[L] = svd_res["pc1"]
                pc2_arr[L] = svd_res["pc2"]
                pc3_arr[L] = svd_res["pc3"]
                prof1_arr[L] = svd_res["prof1"]
                prof2_arr[L] = svd_res["prof2"]
                prof3_arr[L] = svd_res["prof3"]

                c_L = svd_res["c"]
                prof1 = svd_res["prof1"]
                p_max, p_min = float(prof1.max()), float(prof1.min())
                span = p_max - p_min
                role_sd = float(np.std(prof1, ddof=1))

                d_proj = (X_def[:, L, :] - c_L) @ svd_res["pc1"]
                pos_def = (p_max - d_proj) / span
                ds = dist_stats(pos_def)
                ds["z_role_sd_mean"] = float(d_proj.mean() / role_sd)
                ds["z_role_sd_median"] = float(np.median(d_proj) / role_sd)

                prof2 = svd_res["prof2"]
                p2_max, p2_min = float(prof2.max()), float(prof2.min())
                span2 = p2_max - p2_min
                if span2 > 0:
                    d_proj2 = (X_def[:, L, :] - c_L) @ svd_res["pc2"]
                    pos_def2 = (p2_max - d_proj2) / span2
                    pc2_mean = float(np.mean(pos_def2))
                    pc2_med = float(np.median(pos_def2))
                    pc2_dist_nearer = float(min(pc2_mean, 1.0 - pc2_mean))
                else:
                    pc2_mean = pc2_med = pc2_dist_nearer = float("nan")

                poles = pole_summary(rlist, prof1, ds)

                layer_records.append({
                    "layer": L,
                    **ds,
                    "var_exp_pc1": svd_res["var_exp_pc1"],
                    "var_exp_pc2": svd_res["var_exp_pc2"],
                    "var_exp_pc3": svd_res["var_exp_pc3"],
                    "pc1_to_pc2_var_ratio": svd_res["pc1_to_pc2_var_ratio"],
                    "r_pc1_ref17": svd_res["r_pc1_ref17"],
                    "r_pc2_ref17": svd_res["r_pc2_ref17"],
                    "r_pc3_ref17": svd_res["r_pc3_ref17"],
                    "pc2_default_mean": pc2_mean,
                    "pc2_default_median": pc2_med,
                    "pc2_default_dist_nearer_end": pc2_dist_nearer,
                    "pole_0_role": poles["highlights"]["pole_0_end"]["role"],
                    "pole_1_role": poles["highlights"]["pole_1_end"]["role"],
                    "assistant_pos": poles["highlights"]["assistant"],
                    "consultant_pos": poles["highlights"]["consultant"],
                    "toddler_pos": poles["highlights"]["toddler"],
                })

                if L in HL_LAYERS:
                    def_pos_hl[sub][L][st] = pos_def.copy()
                    results["subsets"][sub]["a3d_pole_positions"][str(L)][st] = poles

                    w_break = {}
                    for w in sorted(set(def_w_st.tolist())):
                        w_sel = def_w_st == w
                        w_break[str(int(w))] = dist_stats(pos_def[w_sel])
                    results["subsets"][sub]["a3a_wording_breakdown"][st][str(L)] = w_break

            results["subsets"][sub]["a3a_layer_sweep"][st] = layer_records
            pc_store[sub][st] = {
                "pc1": pc1_arr,
                "pc2": pc2_arr,
                "pc3": pc3_arr,
                "prof1": prof1_arr,
                "prof2": prof2_arr,
                "prof3": prof3_arr,
            }

            for li, L in enumerate(HL_LAYERS):
                M_roles_L = M_all_L[L, :n_roles, :]
                mu_def_L = M_all_L[L, n_roles, :]
                c_L = M_roles_L.mean(axis=0)
                X_def_L = X_def[:, L, :]
                u_pc1_L = pc1_arr[L]

                v_c = mu_def_L - c_L
                norm_vc = float(np.linalg.norm(v_c))
                u_c = v_c / norm_vc
                contrast_store[sub][st][L] = u_c

                between_rms = float(np.sqrt(np.mean(np.sum((M_roles_L - c_L) ** 2, axis=1))))

                if st == "instruct":
                    pr_i_ctr = (M_roles_L - c_L) @ u_pc1_L
                    pr_i_raw = M_roles_L @ u_pc1_L
                    inst_fixed_pc1_ref[sub][L] = {
                        "u": u_pc1_L.copy(),
                        "c_ref": c_L.copy(),
                        "pmax_ctr": float(pr_i_ctr.max()),
                        "pmin_ctr": float(pr_i_ctr.min()),
                        "span": float(pr_i_ctr.max() - pr_i_ctr.min()),
                        "sd": float(np.std(pr_i_ctr, ddof=1)),
                        "pmax_raw": float(pr_i_raw.max()),
                    }
                    pr_ci_ctr = (M_roles_L - c_L) @ u_c
                    pr_ci_raw = M_roles_L @ u_c
                    inst_fixed_contrast_ref[sub][L] = {
                        "u": u_c.copy(),
                        "c_ref": c_L.copy(),
                        "pmax_ctr": float(pr_ci_ctr.max()),
                        "pmin_ctr": float(pr_ci_ctr.min()),
                        "span": float(pr_ci_ctr.max() - pr_ci_ctr.min()),
                        "sd": float(np.std(pr_ci_ctr, ddof=1)),
                        "pmax_raw": float(pr_ci_raw.max()),
                    }

                fx_pc1_bundle = project_onto_axis_bundle(
                    X_def_L, M_roles_L, c_L, rlist,
                    inst_fixed_pc1_ref[sub][L]["u"],
                    ref_axis_info=inst_fixed_pc1_ref[sub][L],
                )
                fx_contrast_bundle = project_onto_axis_bundle(
                    X_def_L, M_roles_L, c_L, rlist,
                    inst_fixed_contrast_ref[sub][L]["u"],
                    ref_axis_info=inst_fixed_contrast_ref[sub][L],
                )
                own_contrast_bundle = project_onto_axis_bundle(
                    X_def_L, M_roles_L, c_L, rlist, u_c, ref_axis_info=None,
                )
                own_contrast_cv = split_half_contrast_cv(
                    X_hl[:, li, :], meta, masks_info[sub]["mask"], rlist, splits,
                )

                results["subsets"][sub]["a3c_fixed_axis"]["layers"][str(L)]["stages"][st] = {
                    "cos_stage_pc1_with_stage_contrast": float(u_pc1_L @ u_c),
                    "abs_cos_stage_pc1_with_stage_contrast": float(abs(u_pc1_L @ u_c)),
                    "contrast_l2_norm": norm_vc,
                    "contrast_l2_over_between_role_rms": float(norm_vc / between_rms),
                    "fixed_instruct_pc1": fx_pc1_bundle,
                    "fixed_instruct_contrast": fx_contrast_bundle,
                    "stage_specific_contrast_full": own_contrast_bundle["stage_role_range"],
                    "stage_specific_contrast_cv50": own_contrast_cv,
                }

                a1_rec = compute_a1_stage_layer(
                    X_hl[:, li, :],
                    meta,
                    masks_info[sub]["mask"],
                    rlist,
                    u_stage_pc1=u_pc1_L,
                    u_inst_pc1=inst_fixed_pc1_ref[sub][L]["u"],
                    inst_span=inst_fixed_pc1_ref[sub][L]["span"],
                )
                results["subsets"][sub]["a1_geometry"][str(L)]["stages"][st] = a1_rec

        del X_def, X_hl, centroids
        gc.collect()

    for sub in ("all_20", "in_kept"):
        rlist = roles_by_subset[sub]

        for st in STAGES:
            results["subsets"][sub]["a3b_layer_diagnostics"][st] = compute_a3b_layer_diagnostics(pc_store[sub][st])

        cs_all = []
        for L in range(33):
            u_s, u_d, u_i = pc_store[sub]["sft"]["pc1"][L], pc_store[sub]["dpo"]["pc1"][L], pc_store[sub]["instruct"]["pc1"][L]
            p_s, p_d, p_i = pc_store[sub]["sft"]["prof1"][L], pc_store[sub]["dpo"]["prof1"][L], pc_store[sub]["instruct"]["prof1"][L]
            cs_all.append({
                "layer": L,
                "cos_sft_dpo": float(u_s @ u_d),
                "abs_cos_sft_dpo": float(abs(u_s @ u_d)),
                "cos_dpo_inst": float(u_d @ u_i),
                "abs_cos_dpo_inst": float(abs(u_d @ u_i)),
                "cos_sft_inst": float(u_s @ u_i),
                "abs_cos_sft_inst": float(abs(u_s @ u_i)),
                "corr_prof_sft_dpo": safe_corr(p_s, p_d),
                "corr_prof_dpo_inst": safe_corr(p_d, p_i),
                "corr_prof_sft_inst": safe_corr(p_s, p_i),
            })
        results["subsets"][sub]["a3c_fixed_axis"]["cross_stage_pc1_all_layers"] = cs_all

        for L in HL_LAYERS:
            c_s, c_d, c_i = contrast_store[sub]["sft"][L], contrast_store[sub]["dpo"][L], contrast_store[sub]["instruct"][L]
            results["subsets"][sub]["a3c_fixed_axis"]["layers"][str(L)]["cross_stage_alignment"] = {
                "pc1": cs_all[L],
                "contrast": {
                    "cos_sft_dpo": float(c_s @ c_d),
                    "abs_cos_sft_dpo": float(abs(c_s @ c_d)),
                    "cos_dpo_inst": float(c_d @ c_i),
                    "abs_cos_dpo_inst": float(abs(c_d @ c_i)),
                    "cos_sft_inst": float(c_s @ c_i),
                    "abs_cos_sft_inst": float(abs(c_s @ c_i)),
                },
            }

            results["subsets"][sub]["a1_geometry"][str(L)]["rankings"] = compute_a1_rankings(
                results["subsets"][sub]["a1_geometry"][str(L)]["stages"], rlist,
            )

            results["subsets"][sub]["a3a_paired_bootstrap"][str(L)] = paired_question_bootstrap(
                def_pos_hl[sub][L], def_q_by_stage,
            )

    if targets is not None:
        checks = []
        for sub, sub_t in targets.items():
            for st, st_t in sub_t.items():
                for L_str, vals in st_t.items():
                    L = int(L_str)
                    rec = results["subsets"][sub]["a3a_layer_sweep"][st][L]
                    if "lu_scaled_position" in vals:
                        diff = abs(rec["lu_scaled_position"] - vals["lu_scaled_position"])
                        checks.append({"check": f"{sub}.{st}.L{L}.lu_scaled_position", "got": rec["lu_scaled_position"], "want": vals["lu_scaled_position"], "diff": diff, "passed": diff < 1e-6})
                    if "lu_dist" in vals:
                        diff = abs(rec["lu_dist_to_nearer_end"] - vals["lu_dist"])
                        checks.append({"check": f"{sub}.{st}.L{L}.lu_dist", "got": rec["lu_dist_to_nearer_end"], "want": vals["lu_dist"], "diff": diff, "passed": diff < 1e-6})
                    if "pc1_share" in vals:
                        diff = abs(rec["var_exp_pc1"] - vals["pc1_share"])
                        checks.append({"check": f"{sub}.{st}.L{L}.pc1_share", "got": rec["var_exp_pc1"], "want": vals["pc1_share"], "diff": diff, "passed": diff < 1e-6})
                    if "profile_corr" in vals:
                        diff = abs(rec["r_pc1_ref17"] - vals["profile_corr"])
                        checks.append({"check": f"{sub}.{st}.L{L}.profile_corr", "got": rec["r_pc1_ref17"], "want": vals["profile_corr"], "diff": diff, "passed": diff < 1e-6})
                    if "spread_log_ratio" in vals:
                        got_spr = results["subsets"][sub]["a1_geometry"][str(L)]["stages"][st]["v12_spread_log_ratio"]
                        diff = abs(got_spr - vals["spread_log_ratio"])
                        checks.append({"check": f"{sub}.{st}.L{L}.spread_log_ratio", "got": got_spr, "want": vals["spread_log_ratio"], "diff": diff, "passed": diff < 1e-6})
        all_ok = all(c["passed"] for c in checks)
        results["gate_r1"] = {"checks": checks, "n_checks": len(checks), "all_passed": all_ok}
        if not all_ok:
            bad = [c for c in checks if not c["passed"]]
            raise RuntimeError(f"[{model}] Gate R1 FAILED on {len(bad)} checks: {bad[:5]}")

    results["seconds"] = round(time.time() - t0, 1)
    print(f"[{model}] Done in {results['seconds']}s. Gate R1 checks={results['gate_r1'].get('n_checks', 0)} passed={results['gate_r1']['all_passed']}", flush=True)
    return results
