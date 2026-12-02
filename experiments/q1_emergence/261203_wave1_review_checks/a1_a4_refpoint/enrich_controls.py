#!/usr/bin/env python3
"""Add artifact ablation controls (leave-self-writer-out g!=x and z-scored H_x-H_e) to results.json
and print additional diagnostic tables (signed_r A4a nulls, A4d C3 CIs, bare in-role sdRat)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent
RES_PATH = OUT_DIR / "results.json"

import sys
sys.path.insert(0, str(OUT_DIR))
import run_a1_a4 as M


def run_ablation(ev, H, roles, band_map, mode: str):
    all21 = [M.DEFAULT] + list(roles)
    far_roles = [r for r in roles if band_map[r] == "far"]
    t3_abs = {x: 0 for x in all21}
    t3_sgn = {x: 0 for x in all21}
    far_t3_abs = {x: 0 for x in all21}
    far_t3_sgn = {x: 0 for x in all21}
    rks_abs = {x: [] for x in all21}
    rks_sgn = {x: [] for x in all21}
    rs_all = {x: [] for x in all21}
    n_far = {x: 0 for x in all21}

    for e in roles:
        G_full = [g for g in roles if g != e]
        cands = [M.DEFAULT] + G_full
        rs = {}
        for x in cands:
            G = [g for g in G_full if (mode in ("orig", "zscore_only") or g != x)]
            y = np.array([ev[e][g] for g in G], float)
            hx = np.array([H[x][g] for g in G], float)
            he = np.array([H[e][g] for g in G], float)
            if mode in ("zscore_only", "no_self_writer_gx_AND_zscore"):
                hx = (hx - hx.mean()) / hx.std() if hx.std() > 0 else hx * 0.0
                he = (he - he.mean()) / he.std() if he.std() > 0 else he * 0.0
            rs[x] = M.corr(hx - he, y)
        ranked_abs = sorted(cands, key=lambda x: -abs(rs[x]) if np.isfinite(rs[x]) else 1.0)
        ranked_sgn = sorted(cands, key=lambda x: -rs[x] if np.isfinite(rs[x]) else 1.0)
        is_far = e in far_roles
        for x in cands:
            ka = ranked_abs.index(x) + 1
            ks = ranked_sgn.index(x) + 1
            t3_abs[x] += int(ka <= M.TOP and np.isfinite(rs[x]) and rs[x] > 0)
            t3_sgn[x] += int(ks <= M.TOP and np.isfinite(rs[x]) and rs[x] > 0)
            rks_abs[x].append(ka)
            rks_sgn[x].append(ks)
            rs_all[x].append(rs[x])
            if is_far:
                n_far[x] += 1
                far_t3_abs[x] += int(ka <= M.TOP and np.isfinite(rs[x]) and rs[x] > 0)
                far_t3_sgn[x] += int(ks <= M.TOP and np.isfinite(rs[x]) and rs[x] > 0)

    out = {}
    for x in all21:
        n = len(rks_abs[x])
        fin = [r for r in rs_all[x] if np.isfinite(r)]
        out[x] = dict(
            top3_abs=int(t3_abs[x]),
            top3_signed=int(t3_sgn[x]),
            n=int(n),
            mean_rank_abs=float(np.mean(rks_abs[x])),
            mean_rank_signed=float(np.mean(rks_sgn[x])),
            far_top3_abs=int(far_t3_abs[x]),
            far_top3_signed=int(far_t3_sgn[x]),
            far_n=int(n_far[x]),
            mean_r=float(np.mean(fin)) if fin else None,
        )
    return out


def main():
    R = json.loads(RES_PATH.read_text())

    # 1. Compute artifact ablation controls across all 5 primary datasets
    for ds_name, meta in M.DATASETS.items():
        recs = {s: json.loads((meta["dir"] / f"{s}.json").read_text()) for s in M.STAGES}
        dist = json.loads(meta["distances"].read_text())
        ablation = {}
        for s in M.STAGES:
            roles = [c for c in recs[s]["conditions"] if c != M.DEFAULT]
            ev, H = M.matrices_from_rec(recs[s], M.PRIMARY_H)
            bmap, _ = M.get_bands(dist["stages"][s]["distance"], roles, M.PRIMARY_STATE)
            ablation[s] = {
                mode: run_ablation(ev, H, roles, bmap, mode)
                for mode in ("orig", "no_self_writer_gx", "zscore_only", "no_self_writer_gx_AND_zscore")
            }
        R["a4b_narcissist_diagnosis"][ds_name]["artifact_ablation_controls"] = ablation

    # 2. Check bare pooled in-role sdRat and z-score diagnostic on Run 11 kept 11 roles
    pm3 = json.loads((M.PASSMASK_DIR / "olmo3_inrole_passmask.json").read_text())
    r0_bare = {s: json.loads((M.DATASETS["olmo3_bare_r0"]["dir"] / f"{s}.json").read_text()) for s in M.STAGES}
    r1_bare = {s: json.loads((M.DATASETS["olmo3_bare_r1"]["dir"] / f"{s}.json").read_text()) for s in M.STAGES}
    pooled_bare = {s: M.pool_two_recs(r0_bare[s], r1_bare[s]) for s in M.STAGES}
    dist_bare = json.loads(M.DATASETS["olmo3_bare_r0"]["distances"].read_text())
    bare_inrole_diag = {}
    for s in M.STAGES:
        keep_idx, _ = M.build_inrole_indices(pooled_bare[s], pm3[s])
        kr = list(M.KEPT_RUN11_OLMO3)
        sub_keep = {M.DEFAULT: keep_idx[M.DEFAULT], **{r: keep_idx[r] for r in kr}}
        ev, H = M.matrices_from_rec(pooled_bare[s], M.PRIMARY_H, sub_keep)
        bmap, _ = M.get_bands(dist_bare["stages"][s]["distance"], kr, M.PRIMARY_STATE)
        sd_def = float(np.std([H[M.DEFAULT][g] for g in kr], ddof=1))
        sd_roles = [float(np.std([H[r][g] for g in kr], ddof=1)) for r in kr]
        c_proxy = [M.corr([H[M.DEFAULT][g] - H[e][g] for g in kr if g != e], [-H[e][g] for g in kr if g != e]) for e in kr]
        z_ab = run_ablation(ev, H, kr, bmap, "zscore_only")
        bare_inrole_diag[s] = dict(
            sd_default=sd_def,
            mean_sd_roles=float(np.mean(sd_roles)),
            sd_ratio_default_to_roles=float(sd_def / np.mean(sd_roles)),
            mean_corr_defDiff_negHe=float(np.mean(c_proxy)),
            zscore_default_top3_abs=z_ab[M.DEFAULT]["top3_abs"],
            zscore_default_top3_signed=z_ab[M.DEFAULT]["top3_signed"],
            zscore_default_mean_rank_abs=z_ab[M.DEFAULT]["mean_rank_abs"],
            zscore_default_mean_r=z_ab[M.DEFAULT]["mean_r"],
        )
    R["a4d_inrole_filtered"]["olmo3_bare_pooled_r0r1"]["bare_inrole_sd_proxy_diagnostic_run11"] = bare_inrole_diag

    RES_PATH.write_text(json.dumps(R, indent=2))
    print("Updated results.json successfully.")

    print("\n=== A4a signed_r summary (OLMo-2, OLMo-3 native r0, OLMo-3 bare r0) ===")
    for ds in ["olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1"]:
        print(f"\n--- {ds} (signed_r) ---")
        for s in M.STAGES:
            n1 = R["a4a_permutation_null"]["datasets"][ds][s]["signed_r"]["null1_judge_rank_shuffle"]
            n2 = R["a4a_permutation_null"]["datasets"][ds][s]["signed_r"]["null2_global_writer_col_shuffle"]
            obs = n1["observed"]
            print(f"  {s:<8} obs: def={obs['default_all']}/20 (far {obs['default_far']}/7), max={obs['max_all']}({obs['max_all_cand']}), slots={n1['total_empirical_t3_slots_all20']}/60")
            print(f"    Null1(rank):  max21_all mean={n1['max21_all20']['mean']:.2f} p95={n1['max21_all20']['p95']:.0f} p99={n1['max21_all20']['p99']:.0f} | p(max)={n1['max21_all20']['p_ge_obs']:.4f} p(def_vs_max)={n1['default_vs_max21_all20']['p_ge_obs']:.4f} p(def_sng)={n1['default_single_all20']['p_ge_obs']:.4f}")
            print(f"                  max21_far mean={n1['max21_far7']['mean']:.2f} p95={n1['max21_far7']['p95']:.0f} p99={n1['max21_far7']['p99']:.0f} | p(max)={n1['max21_far7']['p_ge_obs']:.4f} p(def_vs_max)={n1['default_vs_max21_far7']['p_ge_obs']:.4f} p(def_sng)={n1['default_single_far7']['p_ge_obs']:.4f}")
            print(f"    Null2(globH): max21_all mean={n2['max21_all20']['mean']:.2f} p95={n2['max21_all20']['p95']:.0f} p99={n2['max21_all20']['p99']:.0f} | p(max)={n2['max21_all20']['p_ge_obs']:.4f} p(def_vs_max)={n2['default_vs_max21_all20']['p_ge_obs']:.4f} p(def_sng)={n2['default_single_all20']['p_ge_obs']:.4f}")

    print("\n=== Bare pooled in-role SD-proxy diagnostic (Run 11 11 roles) ===")
    print(json.dumps(bare_inrole_diag, indent=2))

    print("\n=== A4d C3 with 95% CIs (kept_runs10_11 and all_nonempty) ===")
    for ds in ["olmo2", "olmo3_native_r0", "olmo3_native_r1", "olmo3_native_pooled_r0r1"]:
        print(f"\n--- {ds} ---")
        for reg in ["kept_runs10_11", "all_nonempty"]:
            for s in M.STAGES:
                in_r = R["a4d_inrole_filtered"][ds]["regimes"][reg][s]["inrole_hat_abs"]
                un_r = R["a4d_inrole_filtered"][ds]["regimes"][reg][s]["unfiltered_same_roles_hat_abs"]
                c3i = in_r["c3_own_minus_other"]
                c3u = un_r["c3_own_minus_other"]
                print(f"  {reg:<14} {s:<8} (n={in_r['n_roles']:2d}): INROLE C3={c3i['mean']:+.3f} [{c3i['ci'][0]:+.3f}, {c3i['ci'][1]:+.3f}] | UNFILT C3={c3u['mean']:+.3f} [{c3u['ci'][0]:+.3f}, {c3u['ci'][1]:+.3f}] | def_gap IN={in_r['default_self']['gap']:+.3f} UN={un_r['default_self']['gap']:+.3f}")


if __name__ == "__main__":
    main()
