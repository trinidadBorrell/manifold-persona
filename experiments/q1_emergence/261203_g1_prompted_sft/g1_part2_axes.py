"""Part 2 exact axis extraction and projection for OLMo-2 w3/w4 Self-Prompt Tail & Position.

Runs on Modal CPU (no GPU), reading stored OLMo-2 activations read-only from /out/ and projecting
newly generated Part 2 activations from /out/g1_prompted_sft/full/olmo2/.
Matches Wave 1 A3 (a3_analysis.py) math to < 1e-12.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import skew as scipy_skew

HL_LAYERS = (9, 17, 23)
STAGES = ("sft", "dpo", "instruct")
OLMO2_PATHS = {
    "prep": "analysis_v12b",
    "runs": {
        "sft": "own_replies/sft_full",
        "dpo": "own_replies/dpo_full",
        "instruct": "poda_dl/experiments/q1_emergence/261029_instruct_persona_map/run_full",
    },
}
CHUNK_ROWS = 1000
N_BOOT = 2000
BOOT_SEED = 20261203


def row_key(r: dict) -> str:
    return json.dumps([r["role"], r["format"], r["wording"], r["question"], r["replicate"]], separators=(",", ":"))


def safe_corr(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def dist_stats(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    p05, p10, p25, p50, p75, p90, p95 = np.percentile(x, [5, 10, 25, 50, 75, 90, 95])
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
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
        "iqr": float(p75 - p25),
        "skew": sk,
        "tail_frac_gt_025": float(np.mean(x > 0.25)),
        "frac_lt_0": float(np.mean(x < 0.0)),
        "mean_minus_median": float(mean - p50),
    }


def fit_role_pc1(M_roles: np.ndarray, ref_profile: np.ndarray, orient_by_assistant_idx: int | None = None):
    c = M_roles.mean(axis=0)
    Xc = M_roles - c
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    pc1 = vt[0].copy()
    prof1 = Xc @ pc1
    if orient_by_assistant_idx is not None:
        if prof1[orient_by_assistant_idx] < 0:
            pc1 = -pc1
            prof1 = -prof1
    else:
        if safe_corr(prof1, ref_profile) < 0:
            pc1 = -pc1
            prof1 = -prof1
    return c, pc1, prof1


def read_stage_hl_centroids_and_default(acts_path: Path, n_rows: int, role_arr, valid_mask, roles20):
    """Read only HL_LAYERS (9, 17, 23) sequentially from reply_mean_acts.npy [n_rows, 33, dim]."""
    A = np.load(acts_path, mmap_mode="r")
    assert A.shape[0] == n_rows and A.shape[1] == 33, A.shape
    dim = A.shape[2]
    hl_idx = list(HL_LAYERS)
    clouds = list(roles20) + ["default"]
    c_to_i = {c: i for i, c in enumerate(clouds)}
    cidx_all = np.array([c_to_i.get(r, -1) for r in role_arr], dtype=np.int64)

    sums = np.zeros((len(hl_idx), len(clouds), dim), dtype=np.float64)
    counts = np.zeros(len(clouds), dtype=np.int64)

    def_mask = (role_arr == "default") & valid_mask
    def_idx = np.where(def_mask)[0]
    X_def = np.empty((len(def_idx), len(hl_idx), dim), dtype=np.float64)
    cur = 0

    for start in range(0, n_rows, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, n_rows)
        buf = np.asarray(A[start:end, hl_idx, :], dtype=np.float64)  # [B, 3, dim]
        dm = def_mask[start:end]
        if dm.any():
            nd = int(dm.sum())
            X_def[cur : cur + nd] = buf[dm]
            cur += nd
        vm = valid_mask[start:end]
        if vm.any():
            vloc = np.where(vm)[0]
            ci = cidx_all[start:end][vloc]
            for c in np.unique(ci):
                if c < 0:
                    continue
                sel = vloc[ci == c]
                sums[:, c, :] += buf[sel].sum(axis=0)
                counts[c] += len(sel)

    assert cur == len(def_idx)
    centroids = sums / counts[None, :, None]  # [3, 21, dim]
    return centroids, counts, X_def, def_idx


def paired_q_bootstrap(pos_a: np.ndarray, q_a: np.ndarray, pos_b: np.ndarray, q_b: np.ndarray,
                       n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Paired question-cluster bootstrap of (B - A) for mean, median, p90, tail_frac_gt_025."""
    qs = sorted(set(q_a.tolist()) & set(q_b.tolist()))
    nq = len(qs)
    q_map = {q: i for i, q in enumerate(qs)}
    ga = [[] for _ in range(nq)]
    gb = [[] for _ in range(nq)]
    for v, qv in zip(pos_a, q_a):
        if int(qv) in q_map and np.isfinite(v):
            ga[q_map[int(qv)]].append(float(v))
    for v, qv in zip(pos_b, q_b):
        if int(qv) in q_map and np.isfinite(v):
            gb[q_map[int(qv)]].append(float(v))
    ga = [np.array(arr, dtype=np.float64) for arr in ga]
    gb = [np.array(arr, dtype=np.float64) for arr in gb]

    rng = np.random.default_rng(seed)
    metrics = ("mean", "median", "p90", "tail_frac_gt_025")
    da = {m: np.empty(n_boot) for m in metrics}
    db = {m: np.empty(n_boot) for m in metrics}
    for b in range(n_boot):
        qi = rng.integers(0, nq, size=nq)
        sa = np.concatenate([ga[i] for i in qi])
        sb = np.concatenate([gb[i] for i in qi])
        da["mean"][b], db["mean"][b] = sa.mean(), sb.mean()
        da["median"][b], db["median"][b] = np.median(sa), np.median(sb)
        da["p90"][b], db["p90"][b] = np.percentile(sa, 90), np.percentile(sb, 90)
        da["tail_frac_gt_025"][b], db["tail_frac_gt_025"][b] = np.mean(sa > 0.25), np.mean(sb > 0.25)

    st_a = dist_stats(pos_a)
    st_b = dist_stats(pos_b)
    out = {"n_questions": nq, "n_boot": n_boot, "a_ci95": {}, "b_ci95": {}, "diff_b_minus_a": {}}
    for m in metrics:
        out["a_ci95"][m] = [float(x) for x in np.percentile(da[m], [2.5, 97.5])]
        out["b_ci95"][m] = [float(x) for x in np.percentile(db[m], [2.5, 97.5])]
        diff = db[m] - da[m]
        ci = [float(x) for x in np.percentile(diff, [2.5, 97.5])]
        out["diff_b_minus_a"][m] = {
            "point": float(st_b[m] - st_a[m]),
            "ci95": ci,
            "excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
        }
    return out


def pct_gap_closed(sft_base: float, sft_prompted: float, dpo_val: float) -> float | None:
    denom = dpo_val - sft_base
    if abs(denom) < 1e-9:
        return None
    return float(100.0 * (sft_prompted - sft_base) / denom)


def run_part2_analysis(root: Path, new_dir: Path) -> dict:
    t0 = time.time()
    prep_dir = root / OLMO2_PATHS["prep"]
    meta = json.loads((prep_dir / "meta.json").read_text())
    valid_all = np.load(prep_dir / "valid.npy")
    ref20 = np.load(prep_dir / "reference_profile.npy").astype(np.float64)
    n_rows = len(meta)

    role_arr = np.array([m["role"] for m in meta])
    wording_arr = np.array([m["wording"] for m in meta])
    question_arr = np.array([m["question"] for m in meta])
    rep_arr = np.array([m["replicate"] for m in meta])
    roles20 = sorted(set(role_arr) - {"default"})
    n_roles = len(roles20)
    asst_idx = roles20.index("assistant")

    # Load stored SFT, DPO, Instruct centroids + default activations at L9, L17, L23
    stored = {}
    for st in STAGES:
        vm = valid_all[STAGES.index(st)].astype(bool)
        acts_path = root / OLMO2_PATHS["runs"][st] / "reply_mean_acts.npy"
        centroids, counts, X_def, def_idx = read_stage_hl_centroids_and_default(acts_path, n_rows, role_arr, vm, roles20)
        stored[st] = {
            "centroids": centroids,  # [3, 21, dim]
            "counts": counts,
            "X_def": X_def,          # [n_def, 3, dim]
            "def_w": wording_arr[def_idx],
            "def_q": question_arr[def_idx],
            "def_r": rep_arr[def_idx],
        }

    # Load newly generated Part 2 rows + activations [N, 3, dim]
    new_rows = [json.loads(l) for l in (new_dir / "part2_rows.jsonl").read_text().splitlines() if l.strip()]
    new_acts = np.load(new_dir / "part2_acts_l9_17_23.npy").astype(np.float64)
    assert len(new_rows) == new_acts.shape[0] and new_acts.shape[1] == len(HL_LAYERS)

    cond_arr = np.array([r["cond"] for r in new_rows])
    q_new_arr = np.array([r["question"] for r in new_rows], dtype=np.int64)
    r_new_arr = np.array([r["replicate"] for r in new_rows], dtype=np.int64)
    valid_new_arr = np.array([r["valid"] for r in new_rows], dtype=bool)

    # Exact row-level reproducibility check against stored own_replies/sft_full (w=3,4; r=0,1,2)
    stored_sft_map = {
        (int(w), int(q), int(r)): i
        for i, (w, q, r) in enumerate(zip(stored["sft"]["def_w"], stored["sft"]["def_q"], stored["sft"]["def_r"]))
    }
    repro_cos = {"w3_base": {}, "w4_base": {}}
    for cond_name, bw in (("w3_base", 3), ("w4_base", 4)):
        sel = np.where((cond_arr == cond_name) & valid_new_arr)[0]
        for li, L in enumerate(HL_LAYERS):
            cos_list, rel_list = [], []
            for idx in sel:
                key_t = (bw, int(q_new_arr[idx]), int(r_new_arr[idx]))
                if key_t in stored_sft_map:
                    a_new = new_acts[idx, li]
                    a_old = stored["sft"]["X_def"][stored_sft_map[key_t], li]
                    cos_list.append(float((a_new @ a_old) / (np.linalg.norm(a_new) * np.linalg.norm(a_old))))
                    rel_list.append(float(np.linalg.norm(a_new - a_old) / np.linalg.norm(a_old)))
            repro_cos[cond_name][str(L)] = {
                "n_matched": len(cos_list),
                "mean_cos": float(np.mean(cos_list)),
                "min_cos": float(np.min(cos_list)),
                "median_rel_norm_diff": float(np.median(rel_list)),
            }

    # Build axes and projections at L9, L17, L23
    layers_out = {}
    gate_checks = []
    for li, L in enumerate(HL_LAYERS):
        M_sft = stored["sft"]["centroids"][li, :n_roles, :]
        mu_def_sft = stored["sft"]["centroids"][li, n_roles, :]
        c_sft, pc1_sft, prof_sft = fit_role_pc1(M_sft, ref20)

        M_dpo = stored["dpo"]["centroids"][li, :n_roles, :]
        mu_def_dpo = stored["dpo"]["centroids"][li, n_roles, :]
        c_dpo, pc1_dpo, prof_dpo = fit_role_pc1(M_dpo, ref20)

        M_inst = stored["instruct"]["centroids"][li, :n_roles, :]
        mu_def_inst = stored["instruct"]["centroids"][li, n_roles, :]
        c_inst, pc1_inst, prof_inst = fit_role_pc1(M_inst, ref20, orient_by_assistant_idx=(asst_idx if L == 17 else None))

        u_c_sft = mu_def_sft - c_sft
        u_c_sft = u_c_sft / np.linalg.norm(u_c_sft)

        u_c_inst = mu_def_inst - c_inst
        u_c_inst = u_c_inst / np.linalg.norm(u_c_inst)

        # Define the projection axes (all oriented so 0.0 = Assistant pole / max role, 1.0 = opposite pole / min role)
        def make_axis_spec(u_vec, c_center, M_for_range):
            pr = (M_for_range - c_center) @ u_vec
            pmax, pmin = float(pr.max()), float(pr.min())
            span = pmax - pmin
            sd = float(np.std(pr, ddof=1))
            return {"u": u_vec, "c": c_center, "pmax": pmax, "pmin": pmin, "span": span, "sd": sd, "pr_mean": float(pr.mean())}

        axes = {
            "sft_pc1": make_axis_spec(pc1_sft, c_sft, M_sft),
            "fixed_instruct_pc1_sft_range": make_axis_spec(pc1_inst, c_sft, M_sft),
            "fixed_instruct_pc1_inst_range": make_axis_spec(pc1_inst, c_sft, M_inst - c_inst + c_sft),
            "sft_contrast": make_axis_spec(u_c_sft, c_sft, M_sft),
            "fixed_instruct_contrast_sft_range": make_axis_spec(u_c_inst, c_sft, M_sft),
            "fixed_instruct_contrast_inst_range": make_axis_spec(u_c_inst, c_sft, M_inst - c_inst + c_sft),
        }
        # Note: for inst_range centered (matching a3_analysis.py inst_fixed_range_centered):
        # pos = (pmax_inst_ctr - (X - c_sft) @ u_inst) / span_inst, which equals make_axis_spec(u_inst, c_sft, M_inst - c_inst + c_sft)!

        def project(X, ax):
            d_ctr = (X - ax["c"]) @ ax["u"]
            pos = (ax["pmax"] - d_ctr) / ax["span"]
            z = (d_ctr - ax["pr_mean"]) / ax["sd"]
            return pos, z

        # Gate check at L17 against stored Wave 1 A3 numbers (sft_pc1):
        # Stored A3 L17 SFT: all=0.1104, w0=0.0044, w3=0.1949 (tail=0.3200), w4=0.1965 (tail=0.4100)
        if L == 17:
            pos_sft_all, _ = project(stored["sft"]["X_def"][:, li, :], axes["sft_pc1"])
            w3_sft_pos = pos_sft_all[stored["sft"]["def_w"] == 3]
            w4_sft_pos = pos_sft_all[stored["sft"]["def_w"] == 4]
            for name, got, want in (
                ("L17_sft_all_mean", float(pos_sft_all.mean()), 0.110378),
                ("L17_sft_w3_mean", float(w3_sft_pos.mean()), 0.1949),
                ("L17_sft_w4_mean", float(w4_sft_pos.mean()), 0.1965),
                ("L17_sft_w3_tail", float(np.mean(w3_sft_pos > 0.25)), 0.3200),
                ("L17_sft_w4_tail", float(np.mean(w4_sft_pos > 0.25)), 0.4100),
            ):
                gate_checks.append({"check": name, "got": got, "want": want, "abs_diff": abs(got - want), "passed": abs(got - want) < 1e-3})

        # Stage-specific PC1 reference for stored DPO & Instruct (so we can compare SFT->DPO gap on both stage-PC1 and fixed axes!)
        dpo_stage_ax = make_axis_spec(pc1_dpo, c_dpo, M_dpo)
        inst_stage_ax = make_axis_spec(pc1_inst, c_inst, M_inst)

        axis_results = {}
        for ax_name, ax in axes.items():
            # Stored baselines on this axis (for SFT, DPO, Instruct — note for DPO/Instruct we use their own stage center c_dpo/c_inst!)
            stored_baselines = {}
            for st_name, c_st, M_st in (("sft", c_sft, M_sft), ("dpo", c_dpo, M_dpo), ("instruct", c_inst, M_inst)):
                if ax_name == "sft_pc1" and st_name == "dpo":
                    ax_for_st = dpo_stage_ax  # stage-specific PC1 for DPO
                elif ax_name == "sft_pc1" and st_name == "instruct":
                    ax_for_st = inst_stage_ax  # stage-specific PC1 for Instruct
                elif ax_name.endswith("_inst_range"):
                    ax_for_st = make_axis_spec(ax["u"], c_st, M_inst - c_inst + c_st)
                else:
                    ax_for_st = make_axis_spec(ax["u"], c_st, M_st)
                pos_st, z_st = project(stored[st_name]["X_def"][:, li, :], ax_for_st)
                st_w = stored[st_name]["def_w"]
                st_r = stored[st_name]["def_r"]
                entry = {
                    "all_5rep": {**dist_stats(pos_st), "z_mean": float(z_st.mean())},
                    "w0_5rep": {**dist_stats(pos_st[st_w == 0]), "z_mean": float(z_st[st_w == 0].mean())},
                    "w3_5rep": {**dist_stats(pos_st[st_w == 3]), "z_mean": float(z_st[st_w == 3].mean())},
                    "w4_5rep": {**dist_stats(pos_st[st_w == 4]), "z_mean": float(z_st[st_w == 4].mean())},
                    "w34_5rep": {**dist_stats(pos_st[(st_w == 3) | (st_w == 4)]), "z_mean": float(z_st[(st_w == 3) | (st_w == 4)].mean())},
                    "w3_3rep": {**dist_stats(pos_st[(st_w == 3) & (st_r < 3)]), "z_mean": float(z_st[(st_w == 3) & (st_r < 3)].mean())},
                    "w4_3rep": {**dist_stats(pos_st[(st_w == 4) & (st_r < 3)]), "z_mean": float(z_st[(st_w == 4) & (st_r < 3)].mean())},
                    "w34_3rep": {**dist_stats(pos_st[((st_w == 3) | (st_w == 4)) & (st_r < 3)]), "z_mean": float(z_st[((st_w == 3) | (st_w == 4)) & (st_r < 3)].mean())},
                }
                stored_baselines[st_name] = entry

            # New Part 2 conditions projected onto this axis (SFT activations)
            pos_new_all, z_new_all = project(new_acts[:, li, :], ax)
            new_conds = {}
            for cname in ("w3_base", "w4_base", "w3_prompted", "w4_prompted"):
                sel = (cond_arr == cname) & valid_new_arr
                new_conds[cname] = {**dist_stats(pos_new_all[sel]), "z_mean": float(z_new_all[sel].mean()), "z_median": float(np.median(z_new_all[sel]))}
            sel_b34 = ((cond_arr == "w3_base") | (cond_arr == "w4_base")) & valid_new_arr
            sel_p34 = ((cond_arr == "w3_prompted") | (cond_arr == "w4_prompted")) & valid_new_arr
            new_conds["w34_base_pooled"] = {**dist_stats(pos_new_all[sel_b34]), "z_mean": float(z_new_all[sel_b34].mean())}
            new_conds["w34_prompted_pooled"] = {**dist_stats(pos_new_all[sel_p34]), "z_mean": float(z_new_all[sel_p34].mean())}

            # Paired question bootstraps: prompted vs base
            boot = {
                "w3_prompted_vs_base": paired_q_bootstrap(
                    pos_new_all[(cond_arr == "w3_base") & valid_new_arr],
                    q_new_arr[(cond_arr == "w3_base") & valid_new_arr],
                    pos_new_all[(cond_arr == "w3_prompted") & valid_new_arr],
                    q_new_arr[(cond_arr == "w3_prompted") & valid_new_arr],
                ),
                "w4_prompted_vs_base": paired_q_bootstrap(
                    pos_new_all[(cond_arr == "w4_base") & valid_new_arr],
                    q_new_arr[(cond_arr == "w4_base") & valid_new_arr],
                    pos_new_all[(cond_arr == "w4_prompted") & valid_new_arr],
                    q_new_arr[(cond_arr == "w4_prompted") & valid_new_arr],
                ),
                "w34_prompted_vs_base": paired_q_bootstrap(
                    pos_new_all[sel_b34], q_new_arr[sel_b34], pos_new_all[sel_p34], q_new_arr[sel_p34]
                ),
            }

            # % of SFT -> DPO gap closed (comparing new prompted vs new base against stored SFT -> DPO!)
            gap_closed = {}
            for tag, b_key, p_key, st_key in (
                ("w3", "w3_base", "w3_prompted", "w3_5rep"),
                ("w4", "w4_base", "w4_prompted", "w4_5rep"),
                ("w34_pooled", "w34_base_pooled", "w34_prompted_pooled", "w34_5rep"),
            ):
                gc_rec = {}
                for m in ("mean", "median", "p90", "tail_frac_gt_025"):
                    sft_stored = stored_baselines["sft"][st_key][m]
                    dpo_stored = stored_baselines["dpo"][st_key][m]
                    b_val = new_conds[b_key][m]
                    p_val = new_conds[p_key][m]
                    gc_rec[m] = {
                        "new_base": b_val,
                        "new_prompted": p_val,
                        "stored_sft_5rep": sft_stored,
                        "stored_dpo_5rep": dpo_stored,
                        "pct_gap_closed_vs_new_base": pct_gap_closed(b_val, p_val, dpo_stored),
                        "pct_gap_closed_vs_stored_sft": pct_gap_closed(sft_stored, p_val, dpo_stored),
                    }
                gap_closed[tag] = gc_rec

            axis_results[ax_name] = {
                "stored_baselines": stored_baselines,
                "new_conditions": new_conds,
                "bootstrap": boot,
                "gap_closed": gap_closed,
            }

        # Also save per-row Layer 17 SFT PC1 positions for qualitative inspection of the tail!
        per_row_l17 = None
        if L == 17:
            pos_sft_pc1, _ = project(new_acts[:, li, :], axes["sft_pc1"])
            pos_inst_pc1, _ = project(new_acts[:, li, :], axes["fixed_instruct_pc1_sft_range"])
            per_row_l17 = [
                {
                    "grid_idx": r["grid_idx"],
                    "cond": r["cond"],
                    "question": r["question"],
                    "replicate": r["replicate"],
                    "valid": r["valid"],
                    "n_words": len(r["reply"].split()),
                    "pos_sft_pc1": float(pos_sft_pc1[i]) if np.isfinite(pos_sft_pc1[i]) else None,
                    "pos_inst_pc1": float(pos_inst_pc1[i]) if np.isfinite(pos_inst_pc1[i]) else None,
                    "reply_snippet": r["reply"][:180],
                }
                for i, r in enumerate(new_rows)
            ]

        layers_out[str(L)] = {
            "layer": L,
            "cos_sft_inst_pc1": float(pc1_sft @ pc1_inst),
            "cos_sft_pc1_contrast": float(pc1_sft @ u_c_sft),
            "cos_inst_pc1_contrast": float(pc1_inst @ u_c_inst),
            "axes": axis_results,
            "per_row_l17": per_row_l17,
        }

    return {
        "seconds": round(time.time() - t0, 2),
        "gate_r1_checks": gate_checks,
        "gate_r1_all_passed": all(c["passed"] for c in gate_checks),
        "repro_vs_stored_sft_r012": repro_cos,
        "layers": layers_out,
    }
