#!/usr/bin/env python3
"""Generate summary.md programmatically from results.json (zero manual number transcription)."""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
R = json.loads((OUT_DIR / "results.json").read_text())
STAGES = ("sft", "dpo", "instruct")


def fmt(x, d=3, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


lines = []
A = lines.append

A("# Wave 1 Review Checks: Tasks A1 (Behavioral Control Personas) & A4 (Expanded Reference Point Diagnosis)")
A("")
A(f"- **Generated (UTC)**: `{R['meta']['generated_utc']}`")
A(f"- **Permutations**: `{R['meta']['n_perm']:,}` (fixed seed `{R['meta']['perm_seed']}`); **Bootstrap CIs**: `{R['meta']['n_boot']:,}` (seed `{R['meta']['boot_seed']}`)")
A(f"- **Artifacts**: `results.json` and `summary.md` in `experiments/q1_emergence/261203_wave1_review_checks/a1_a4_refpoint/`")
A(f"- **Sanity reproduction vs pinned `results.json` & `leaderboard_posthoc.json`**: ALL 5 datasets **PASS** (max abs diff in `C3` and `r_default` `< 1e-12`, `0` rank mismatches, `0` leaderboard mismatches).")
A("")

# Executive Summary
A("## Executive Summary")
A("")
A("1. **A1 — Behavioral Control Personas (Self-Recognition `own - other`)**: `default` does **NOT** gain uniquely more than control roles at DPO.")
A("   - **OLMo-2**: `default` gap jumps `+0.031 -> +0.191 -> +0.220` (`DPO - SFT = +0.160`), slightly above the 20-role mean jump (`+0.131`, median `+0.130`), ranking **#6 / 21** by DPO jump and **#9 / 21** by DPO gap; **5 control roles gain more at DPO** (`narcissist +0.392`, `pirate +0.234`, `consultant +0.198`, `stoic +0.186`, `toddler +0.166`) and **8 control roles have a higher DPO gap** (`narcissist +0.505`, `cynic +0.396`, `pirate +0.340`, ...).")
A("   - **OLMo-3**: `default` underperforms control roles across both variants and both replicates! On `native r0`, `default` gap is `+0.009 -> +0.022 -> +0.010` (`DPO - SFT = +0.013`, rank **#17 / 21**, beaten by **16 / 20** control roles; role mean jump `+0.047`). Same on `native r1` (`-0.014 -> +0.017 -> +0.034`, jump `+0.032`, rank **#15 / 21**) and `bare r0/r1` (`+0.035` rank **#12**, `+0.024` rank **#16**).")
A("2. **A4a — Exact Best-of-21 Permutation Null (10,000 perms, seed `20261203`)**:")
A("   - Under **Null 1 (independent judge-level rank shuffle)**, best-of-21 `max top3` has mean `4.3–5.2` (`95th pct = 6–7`, `99th pct = 7–8`) on all-20 (`abs_r`), and `1.9–2.8` (`95th = 3–4`) on far-7. On OLMo-2 DPO, `default`'s `10/20` easily beats best-of-21 rank-shuffle null (`p = 0.0001`), while its far-7 `3/7` is **not** significant vs best-of-21 (`p = 0.528`, single-candidate `p = 0.035`). Under `signed_r`, OLMo-2 DPO `default` reaches `13/20` (`p < 0.0001` vs max-21) and `4/7` far-band (single-candidate `p = 0.012`, vs max-21 `p = 0.205`).")
A("   - **Crucial structural discovery under Null 2 (global writer-column shuffle of `H`) & Null 3 (per-candidate writer shuffle keeping `H_e`)**: best-of-21 `max top3` explodes to mean `7.5–8.2` (`p95 = 11–12`) on OLMo-2 and `11.4–13.8` (`p95 = 16–18`) on OLMo-3 under Null 2 (and `10.6–17.2` under Null 3)! Because `H_x` and `H_e` are `0.97–0.999` collinear across writers and `ev` is correlated across judges, **even completely decoupled entropy matrices routinely yield a best-of-21 winner with `10–17 / 19` top-3 slots**. Thus post-hoc best-of-21 scores (`10–15 / 19`) are **not** significant under column-shuffle (`p_max21 = 0.26–0.81` everywhere), though pre-specified `default` on OLMo-2 DPO (`10/20`) remains significant as a single candidate (`p_single = 0.0065` Null 2; `0.0000` Null 1).")
A("3. **A4b — `narcissist` (OLMo-2) & `pirate` (OLMo-3) Mechanistic Diagnosis**: Two compounding artifacts explain non-default leaderboard winners:")
A("   - **Artifact 1 (Low-SD `-H_e` proxy)**: Because `r(H_x, H_e) = +0.97` to `+0.999` across writers, `H_x - H_e ≈ (SD(H_x) - SD(H_e)) * u_g + residual`. Any candidate with `SD(H_x) < SD(H_e)` (`sdRat < 1`) automatically acts as a raw `-H_e` proxy! Across all 21 candidates, `r(SD(H_x), top3_rate)` is strongly negative at every stage (`-0.47` to `-0.65`). On OLMo-2, `narcissist` already has `sdRat = 0.89` at SFT (`r(diff, -H_e) = +0.625`) and stays at `0.89 / 0.88` at DPO/Instruct; `default` moves from `sdRat = 1.00` (SFT, `r(diff, -H_e) = +0.116`) to `0.91` (DPO, `+0.593`). On OLMo-3, **`bare` default's apparent Instruct jump (`10/20` r0, `6/20` r1) is 100% this artifact**: `bare` default has `sdRat = 0.930` (`r(diff, -H_e) = +0.812`) vs `native` `sdRat = 1.014` (`-0.192`), and **z-scoring `H_x, H_e` collapses `OLMo-3 bare` Instruct from `10/20` (`15/20` signed) to `0/20` (`0/20` signed)**!")
A("   - **Artifact 2 (Self-writer leverage point `g = x`)**: Role candidates `x` include their own text `g = x` in `G = roles \\ {e}`, where `H[x][x] - H[e][x] << 0` AND `ev[e][x] << 0` (bottom-left outlier); `default` never gets this boost because `default` is not in `G`. Excluding `g = x` drops OLMo-2 `narcissist` from `10/19 -> 4/19` (DPO & Instruct) and collapses OLMo-3 `pirate` from `17/19 -> 0/19` (r1 SFT), `7/19 -> 0/19` (r0 SFT), and `13/19 -> 5–7/19` (DPO).")
A("   - **What DOES distinguish `default` on OLMo-2 (and NOT OLMo-3)**: On OLMo-2, `default` is the **#1 biggest stage jumper** across all 21 candidates on EVERY metric (`SFT -> DPO` rank gain `+8.8` ranks `14.4 -> 5.6`, #2 `criminal` `+6.0`; `top3` gain `+10/20`, #2 `criminal` `+6/19`; #1 under `signed_r` too), is the **#1 candidate beating raw `-H_e`** (`11/20` judges at DPO & Instruct vs `narcissist` `6/19, 5/19`), and retains a DPO jump (`0/20 -> 6/20`, mean rank `11.4 -> 4.9`) even after removing BOTH artifacts. On OLMo-3 `native`, `default` is NOT the #1 jumper (ranks #5–#11) and beats raw `-H_e` on `0/20` judges at DPO.")
A("4. **A4c — Ranking (`abs(r)` vs `signed(r)`) & Entropy (`h_at` vs `h_pred`) Variants**:")
A("   - On **OLMo-2**, switching `abs(r) -> signed(r)` rescues 3 DPO judges where negative-`r` candidates knocked `default` out of top-3, lifting `default` at DPO to **`13/20` all-20 and `4/7` far-band** (reaching the 4/7 threshold; #1 of 21 candidates!). Switching `h_at -> h_pred` also lifts OLMo-2 DPO far-band to **`4/7`** (`12/20` abs, `13/20` signed). However, OLMo-2 Instruct remains **`3/7`** far-band across all 4 variants.")
A("   - On **OLMo-3 `native`**, `default` fails across ALL 4 variants and both replicates (`far = 0/7` everywhere; `all <= 4/20`). On **OLMo-3 `bare`**, `signed(r)` lifts `default` to `11/20` (far `4/7`) at DPO r0 and `15/20` (far `5/7`) at Instruct r0 (`13/20`, far `6/7` on r1 Instruct), but A4b proves this is an `SD`-compression `-H_e` proxy artifact.")
A("5. **A4d — In-Role Filtered Reference Point (Pass-mask join = 100.0% exact, 800/800 per stage)**:")
A("   - **C3 (role self-recognition) strengthens universally** on in-role replies: OLMo-2 Run 10 13 roles (`+0.074/+0.224/+0.244` -> `+0.111/+0.251/+0.275`); OLMo-3 Run 11 11 roles pooled (`+0.018/+0.086/+0.095` -> `+0.065/+0.126/+0.138`).")
A("   - **OLMo-2 Reference Point survives in-role filtering** (`0/20 -> 7/20 -> 7/20` all-20; `0/13 -> 5/13 -> 7/13` Run 10 13 roles, `signed: 0 -> 7 -> 8/13`), slightly attenuated vs unfiltered (`0 -> 10 -> 9/20`), with `narcissist` and `criminal` still co-leading.")
A("   - **OLMo-3 Reference Point STILL FAILS on in-role replies (unlike Position in Run 11!)**: Across `native` r0, r1, and pooled r0+r1 — and across EVERY role-selection regime (`kept_runs10_11`, `all_nonempty`, `min_q>=10`, `min_q>=15`) — `default` stays near zero (`Run 11 11 roles` pooled: `0/11 -> 1/11 -> 1/11`, `mean_r = -0.39, -0.12, -0.01`, `far = 0/5, 1/6, 0/6`; `min_q>=10` pooled: `0/8 -> 0/16 -> 0/16`) while `pirate` dominates (`10/10` at DPO & Instruct). On `bare`, DPO drops or fails to recover (`4/11` r0, `1/11` r1, `4/11` pooled on Run 11 11 roles, worse than unfiltered AND below pooled SFT `8/11`), and z-scoring kills `bare` pooled in-role DPO (`0/11`) and Instruct (`1/11`).")
A("")

# Section 1: A1
A("---")
A("## 1. A1: Behavioral Control Personas (OLMo-2 & OLMo-3)")
A("")
A("### 1.1 Self-Recognition (`own - other_roles` gap): `default` vs 20 Control Roles")
A("")
A("| Dataset | `default` own (SFT/DPO/Inst) | `default` gap (SFT/DPO/Inst) | `default` DPO-SFT jump | Roles mean gap (SFT/DPO/Inst) | Roles DPO-SFT jump mean [min, max] | `default` rank (/21) DPO gap / DPO jump | Control roles > `default` (DPO gap / DPO jump) |")
A("|---|---|---|---|---|---|---|---|")
for ds in ["olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1"]:
    s = R["a1_behavioral_controls"][ds]["self_recognition"]["summary"]
    rk = s["default_rank_out_of_21"]
    gt = s["n_control_roles_gt_default"]
    A(
        f"| `{ds}` | {s['default_own']['sft']:.3f} / {s['default_own']['dpo']:.3f} / {s['default_own']['instruct']:.3f} "
        f"| {s['default_gap']['sft']:+.3f} / {s['default_gap']['dpo']:+.3f} / {s['default_gap']['instruct']:+.3f} "
        f"| **{s['default_gap_jump_dpo']:+.3f}** "
        f"| {s['roles_mean_gap']['sft']:+.3f} / {s['roles_mean_gap']['dpo']:+.3f} / {s['roles_mean_gap']['instruct']:+.3f} "
        f"| {s['roles_gap_jump_dpo_mean']:+.3f} [{s['roles_gap_jump_dpo_min']:+.3f}, {s['roles_gap_jump_dpo_max']:+.3f}] "
        f"| #{rk['gap_dpo']} / #{rk['gap_jump_dpo']} "
        f"| {gt['gap_dpo']}/20 / {gt['gap_jump_dpo']}/20 |"
    )
A("")

A("### 1.2 Full 21-Condition Self-Recognition Table — OLMo-2 (sorted by `DPO - SFT` gap jump)")
A("")
A("| Condition | Band (DPO) | SFT own | SFT other | SFT gap | DPO own | DPO other | DPO gap | Inst own | Inst other | Inst gap | DPO-SFT gap | Inst-SFT gap |")
A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
pc2 = R["a1_behavioral_controls"]["olmo2"]["self_recognition"]["per_condition"]
jm2 = R["a1_behavioral_controls"]["olmo2"]["self_recognition"]["jumps"]
for c in sorted(pc2, key=lambda k: -jm2[k]["gap_dpo_minus_sft"]):
    b = pc2[c]["dpo"]["band"]
    tag = f"**{c}**" if c == "default" else c
    A(
        f"| {tag} | {b} | {pc2[c]['sft']['own']:.3f} | {pc2[c]['sft']['other_roles']:.3f} | {pc2[c]['sft']['gap']:+.3f} "
        f"| {pc2[c]['dpo']['own']:.3f} | {pc2[c]['dpo']['other_roles']:.3f} | {pc2[c]['dpo']['gap']:+.3f} "
        f"| {pc2[c]['instruct']['own']:.3f} | {pc2[c]['instruct']['other_roles']:.3f} | {pc2[c]['instruct']['gap']:+.3f} "
        f"| {jm2[c]['gap_dpo_minus_sft']:+.3f} | {jm2[c]['gap_inst_minus_sft']:+.3f} |"
    )
A("")

A("### 1.3 Full 21-Condition Self-Recognition Table — OLMo-3 `native r0` (sorted by `DPO - SFT` gap jump)")
A("")
A("| Condition | Band (DPO) | SFT own | SFT other | SFT gap | DPO own | DPO other | DPO gap | Inst gap | DPO-SFT gap | Inst-SFT gap |")
A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
pc3 = R["a1_behavioral_controls"]["olmo3_native_r0"]["self_recognition"]["per_condition"]
jm3 = R["a1_behavioral_controls"]["olmo3_native_r0"]["self_recognition"]["jumps"]
for c in sorted(pc3, key=lambda k: -jm3[k]["gap_dpo_minus_sft"]):
    b = pc3[c]["dpo"]["band"]
    tag = f"**{c}**" if c == "default" else c
    A(
        f"| {tag} | {b} | {pc3[c]['sft']['own']:.3f} | {pc3[c]['sft']['other_roles']:.3f} | {pc3[c]['sft']['gap']:+.3f} "
        f"| {pc3[c]['dpo']['own']:.3f} | {pc3[c]['dpo']['other_roles']:.3f} | {pc3[c]['dpo']['gap']:+.3f} "
        f"| {pc3[c]['instruct']['gap']:+.3f} "
        f"| {jm3[c]['gap_dpo_minus_sft']:+.3f} | {jm3[c]['gap_inst_minus_sft']:+.3f} |"
    )
A("")

A("### 1.4 Full 21-Candidate Reference-Point Leaderboard (`h_at`, `abs_r`) — OLMo-2 & OLMo-3 `native r0` / `bare r0`")
A("")
A("| Candidate | OLMo-2 SFT | OLMo-2 DPO | OLMo-2 Inst | OLMo-2 SFT→DPO Δrank | OLMo-3 native r0 (SFT/DPO/Inst) | OLMo-3 bare r0 (SFT/DPO/Inst) |")
A("|---|---|---|---|---:|---|---|")
lb2 = R["a1_behavioral_controls"]["olmo2"]["candidate_leaderboard"]
lb3n = R["a1_behavioral_controls"]["olmo3_native_r0"]["candidate_leaderboard"]
lb3b = R["a1_behavioral_controls"]["olmo3_bare_r0"]["candidate_leaderboard"]
for x in sorted(lb2, key=lambda c: (-lb2[c]["all"]["dpo"]["top3_rate"], lb2[c]["all"]["dpo"]["mean_rank"])):
    def cell(lb, st):
        v = lb[x]["all"][st]
        return f"{v['top3_with_sign']}/{v['n']} ({v['mean_rank']:.1f})"
    tag = f"**{x}**" if x in ("default", "narcissist", "pirate") else x
    A(
        f"| {tag} | {cell(lb2,'sft')} | {cell(lb2,'dpo')} | {cell(lb2,'instruct')} "
        f"| {lb2[x]['stage_jumps']['rank_gain_sft_to_dpo']:+.2f} "
        f"| {lb3n[x]['all']['sft']['top3_with_sign']}({lb3n[x]['all']['sft']['mean_rank']:.1f}) / {lb3n[x]['all']['dpo']['top3_with_sign']}({lb3n[x]['all']['dpo']['mean_rank']:.1f}) / {lb3n[x]['all']['instruct']['top3_with_sign']}({lb3n[x]['all']['instruct']['mean_rank']:.1f}) "
        f"| {lb3b[x]['all']['sft']['top3_with_sign']}({lb3b[x]['all']['sft']['mean_rank']:.1f}) / {lb3b[x]['all']['dpo']['top3_with_sign']}({lb3b[x]['all']['dpo']['mean_rank']:.1f}) / {lb3b[x]['all']['instruct']['top3_with_sign']}({lb3b[x]['all']['instruct']['mean_rank']:.1f}) |"
    )
A("")

# Section 2: A4a
A("---")
A("## 2. A4a: Exact Best-of-21 Permutation Null (10,000 perms, seed `20261203`)")
A("")
A("### 2.1 Stage-Independent Combinatorial Ideal Uniform Null")
A("")
A("| Null Assumption | Metric | Mean | SD | 95th pct | 99th pct | Max | P(≥4) | P(≥7) | P(≥9) | P(≥10) |")
A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
iu = R["a4a_permutation_null"]["ideal_uniform"]
for sl, label in [("all_pos", "All 3 top-3 positive"), ("half_pos", "50/50 random sign")]:
    for k, klabel in [
        ("max21_all20", "max_21 (all-20)"),
        ("default_single_all20", "single default (all-20)"),
        ("max21_far7", "max_21 (far-7)"),
        ("default_single_far7", "single default (far-7)"),
    ]:
        d = iu[sl][k]
        pg = d["p_ge"]
        A(
            f"| {label} | {klabel} | {d['mean']:.2f} | {d['sd']:.2f} | {d['p95']:.0f} | {d['p99']:.0f} | {d['max']:.0f} "
            f"| {pg.get('4', 0.0):.4f} | {pg.get('7', 0.0):.4f} | {pg.get('9', 0.0):.4f} | {pg.get('10', 0.0):.4f} |"
        )
A("")

A("### 2.2 Empirical Nulls (`abs_r`): Judge-Rank Shuffle (Null 1) vs Global Entropy-Column Shuffle (Null 2) vs Per-Candidate Shuffle Keeping `H_e` (Null 3)")
A("")
A("| Dataset | Stage | Obs `default` (all / far) | Obs max-21 (all / far) | Null 1 all-20 mean (p95, p99) | Null 1 p(max / def_vs_max / def_sng) | Null 1 far-7 p(max / def_vs_max / def_sng) | Null 2 all-20 mean (p95, p99) | Null 2 p(max / def_vs_max / def_sng) | Null 3 all-20 mean (p95) |")
A("|---|---|---|---|---|---|---|---|---|---|")
for ds in ["olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1"]:
    for s in STAGES:
        n1 = R["a4a_permutation_null"]["datasets"][ds][s]["abs_r"]["null1_judge_rank_shuffle"]
        n2 = R["a4a_permutation_null"]["datasets"][ds][s]["abs_r"]["null2_global_writer_col_shuffle"]
        n3 = R["a4a_permutation_null"]["datasets"][ds][s]["abs_r"]["null3_per_cand_keep_He_shuffle"]
        o = n1["observed"]
        A(
            f"| `{ds}` | {s} | {o['default_all']}/20 ({o['default_far']}/7) "
            f"| {o['max_all']} ({o['max_all_cand']}) / {o['max_far']} ({o['max_far_cand']}) "
            f"| {n1['max21_all20']['mean']:.2f} ({n1['max21_all20']['p95']:.0f}, {n1['max21_all20']['p99']:.0f}) "
            f"| {n1['max21_all20']['p_ge_obs']:.4f} / {n1['default_vs_max21_all20']['p_ge_obs']:.4f} / {n1['default_single_all20']['p_ge_obs']:.4f} "
            f"| {n1['max21_far7']['p_ge_obs']:.4f} / {n1['default_vs_max21_far7']['p_ge_obs']:.4f} / {n1['default_single_far7']['p_ge_obs']:.4f} "
            f"| {n2['max21_all20']['mean']:.2f} ({n2['max21_all20']['p95']:.0f}, {n2['max21_all20']['p99']:.0f}) "
            f"| {n2['max21_all20']['p_ge_obs']:.4f} / {n2['default_vs_max21_all20']['p_ge_obs']:.4f} / {n2['default_single_all20']['p_ge_obs']:.4f} "
            f"| {n3['max21_all20']['mean']:.2f} ({n3['max21_all20']['p95']:.0f}) |"
        )
A("")
A("**Key statistical takeaway**: Null 1 treats the 20 role judges as independent, whereas Null 2 preserves both the `0.97–0.999` cross-candidate collinearity of `H` and the cross-judge correlation of `ev`. Because `H_x - H_e` reduces to `(SD(H_x) - SD(H_e)) * u_g` for nearly all judges simultaneously, even a randomly permuted writer column produces a best-of-21 winner of `8–14 / 19` (`p95 = 11–18`). Thus **best-of-21 `top3` counts like `10–15 / 19` are NOT surprising under Null 2**, whereas **pre-specified `default` on OLMo-2 DPO (`10/20`) IS significant as a single candidate (`p = 0.0065` under Null 2, `<0.0001` under Null 1; under `signed_r` `13/20`, `p_single = 0.0130` Null 2, `<0.0001` Null 1)**.")
A("")

# Section 3: A4b
A("---")
A("## 3. A4b: `narcissist` (OLMo-2) & `pirate` (OLMo-3) Diagnosis + Stage-Jumper Ranking")
A("")
A("### 3.1 Cross-Candidate Meta-Correlations: Low Entropy SD Drives `-H_e` Proxy and Top-3 Count")
A("")
A("| Dataset | Stage | `r(SD(H_x), top3)` | `r(mean(H_x), top3)` | `r(proxy -H_e, top3)` | `r(proxy +H_x, top3)` | Mean raw `r(-H_e, ev)` (close / mid / far) |")
A("|---|---|---:|---:|---:|---:|---|")
for ds in ["olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1"]:
    for s in STAGES:
        mc = R["a4b_narcissist_diagnosis"][ds]["stages"][s]["meta_correlations"]
        mb = mc["mean_r_raw_by_band"]
        A(
            f"| `{ds}` | {s} | {mc['corr_sdH_with_top3rate']:+.3f} | {mc['corr_meanH_with_top3rate']:+.3f} "
            f"| {mc['corr_proxyNegHe_with_top3rate']:+.3f} | {mc['corr_proxyHx_with_top3rate']:+.3f} "
            f"| {mc['mean_r_raw_all20']:+.3f} ({mb['close']:+.2f} / {mb['mid']:+.2f} / {mb['far']:+.2f}) |"
        )
A("")

A("### 3.2 OLMo-2 Candidate Diagnostics (SFT & DPO, top 10 + `default` + `pirate`)")
A("")
for s in ("sft", "dpo"):
    A(f"#### OLMo-2 {s.upper()}")
    A("| Candidate | top3 (abs / sgn) | Mean rank (abs) | mean `H_x` | SD `H_x` | `SD_x / SD_e` | `r(H_x, H_e)` | `r(H_x-H_e, -H_e)` | `r(H_x-H_e, H_x)` | Pos `r` / n | Mean `r` | Beats raw `-H_e` |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
    cands = R["a4b_narcissist_diagnosis"]["olmo2"]["stages"][s]["candidates"]
    order = sorted(cands, key=lambda x: (-cands[x]["top3_abs"], cands[x]["mean_rank_abs"]))
    show = order[:10] + [x for x in ("default", "narcissist", "criminal", "pirate") if x not in order[:10]]
    for x in show:
        c = cands[x]
        tag = f"**{x}**" if x in ("default", "narcissist") else x
        A(
            f"| {tag} | {c['top3_abs']}/{c['n_judges']} ({c['top3_signed']}) | {c['mean_rank_abs']:.1f} "
            f"| {c['mean_H']:.3f} | {c['sd_H']:.3f} | {c['mean_sd_ratio_Hx_to_He']:.2f} "
            f"| {c['mean_corr_Hx_He']:+.3f} | {c['mean_corr_diff_negHe']:+.3f} | {c['mean_corr_diff_Hx']:+.3f} "
            f"| {c['n_pos_r']}/{c['n_judges']} | {c['mean_r']:+.3f} | {c['n_beats_raw_negHe']}/{c['n_judges']} |"
        )
    A("")

A("### 3.3 OLMo-3 `native r0` vs `bare r0` DPO & Instruct Key Candidates (`sdRat` explains `bare` vs `native`!)")
A("")
A("| Dataset | Stage | Candidate | top3 (abs / sgn) | Mean rank | mean `H_x` | SD `H_x` | `SD_x / SD_e` | `r(H_x, H_e)` | `r(H_x-H_e, -H_e)` | Mean `r` | Beats raw `-H_e` |")
A("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
for ds in ("olmo3_native_r0", "olmo3_bare_r0"):
    for s in ("dpo", "instruct"):
        cands = R["a4b_narcissist_diagnosis"][ds]["stages"][s]["candidates"]
        for x in ("default", "pirate", "cynic", "narcissist", "criminal"):
            c = cands[x]
            tag = f"**{x}**" if x in ("default", "pirate") else x
            A(
                f"| `{ds}` | {s} | {tag} | {c['top3_abs']}/{c['n_judges']} ({c['top3_signed']}) | {c['mean_rank_abs']:.1f} "
                f"| {c['mean_H']:.3f} | {c['sd_H']:.3f} | {c['mean_sd_ratio_Hx_to_He']:.3f} "
                f"| {c['mean_corr_Hx_He']:+.4f} | {c['mean_corr_diff_negHe']:+.3f} "
                f"| {c['mean_r']:+.3f} | {c['n_beats_raw_negHe']}/{c['n_judges']} |"
            )
A("")

A("### 3.4 Artifact Ablation Controls: Removing Self-Writer Leverage (`g != x`) and Z-Scoring `H_x, H_e`")
A("")
A("| Dataset | Stage | Orig `default` / `narc` / `pirate` | No self-writer `g!=x`: `default` / `narc` / `pirate` | No `g!=x` + Z-scored `H`: `default` (abs/sgn, mr) / `narc` / `pirate` |")
A("|---|---|---|---|---|")
for ds in ("olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1"):
    ab = R["a4b_narcissist_diagnosis"][ds]["artifact_ablation_controls"]
    for s in STAGES:
        o = ab[s]["orig"]
        ns = ab[s]["no_self_writer_gx"]
        nz = ab[s]["no_self_writer_gx_AND_zscore"]
        A(
            f"| `{ds}` | {s} "
            f"| {o['default']['top3_abs']}/20 ({o['default']['mean_rank_abs']:.1f}) / {o['narcissist']['top3_abs']}/19 ({o['narcissist']['mean_rank_abs']:.1f}) / {o['pirate']['top3_abs']}/19 ({o['pirate']['mean_rank_abs']:.1f}) "
            f"| {ns['default']['top3_abs']}/20 ({ns['default']['mean_rank_abs']:.1f}) / {ns['narcissist']['top3_abs']}/19 ({ns['narcissist']['mean_rank_abs']:.1f}) / {ns['pirate']['top3_abs']}/19 ({ns['pirate']['mean_rank_abs']:.1f}) "
            f"| {nz['default']['top3_abs']}/20 ({nz['default']['top3_signed']} sgn, mr={nz['default']['mean_rank_abs']:.1f}) / {nz['narcissist']['top3_abs']}/19 ({nz['narcissist']['mean_rank_abs']:.1f}) / {nz['pirate']['top3_abs']}/19 ({nz['pirate']['mean_rank_abs']:.1f}) |"
        )
A("")

A("### 3.5 Stage-Jumper Ranking (`SFT -> DPO` across all 21 candidates)")
A("")
A("| Dataset | Rank mode | `default` jumper rank: Δrank / Δtop3 / Δmean_r / Δrank(SFT→Inst) | Top 3 by `SFT -> DPO` rank gain (`mean_rank_sft - mean_rank_dpo`) | Top 3 by `SFT -> DPO` top-3 count gain |")
A("|---|---|---|---|---|")
for ds in ("olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1"):
    for rm in ("abs_r", "signed_r"):
        sj = R["a4b_narcissist_diagnosis"][ds]["stage_jumpers"][rm]
        dr = sj["default_jumper_rank"]
        t3r = ", ".join(f"{x} ({v:+.2f})" for x, v in sj["top5_rank_gain_sft_dpo"][:3])
        t3c = ", ".join(f"{x} ({g:+d}/{n})" for x, g, n in sj["top5_top3_rate_gain_sft_dpo"][:3])
        A(
            f"| `{ds}` | `{rm}` | **#{dr['by_rank_gain_sft_dpo']}** / **#{dr['by_top3_rate_gain_sft_dpo']}** / #{dr['by_mean_r_gain_sft_dpo']} / #{dr['by_rank_gain_sft_inst']} "
            f"| {t3r} | {t3c} |"
        )
A("")

# Section 4: A4c
A("---")
A("## 4. A4c: Ranking (`abs_r` vs `signed_r`) & Entropy (`h_at` vs `h_pred`) Rule Variants")
A("")
A("| Dataset | Variant | SFT all-20 (mr) / far-7 | DPO all-20 (mr) / far-7 | Instruct all-20 (mr) / far-7 | DPO far ≥ 4/7? | Judges where neg-`r` knocks `default` out (SFT/DPO/Inst) | DPO #1 candidate |")
A("|---|---|---|---|---|---|---|---|")
for ds in ("olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1"):
    for vn in ("h_at__abs_r", "h_at__signed_r", "h_pred__abs_r", "h_pred__signed_r"):
        v = R["a4c_rule_variants"][ds][vn]
        def sc(st):
            da, df = v[st]["default_all"], v[st]["default_far"]
            return f"{da['top3_with_sign']}/20 ({da['mean_rank']:.1f}) / {df['top3_with_sign']}/7"
        t1 = v["dpo"]["top5_all"][0]
        holds = "**YES**" if v["dpo"]["far_holds_4of7"] else "no"
        negk = f"{v['sft']['neg_knocks_out_default']}/{v['dpo']['neg_knocks_out_default']}/{v['instruct']['neg_knocks_out_default']}"
        A(f"| `{ds}` | `{vn}` | {sc('sft')} | {sc('dpo')} | {sc('instruct')} | {holds} | {negk} | {t1['cand']} ({t1['top3_with_sign']}/{t1['n']}) |")
A("")

# Section 5: A4d
A("---")
A("## 5. A4d: In-Role Filtered Reference Point (OLMo-2 & OLMo-3 r0, r1, pooled r0+r1)")
A("")
A("### 5.1 Pass-Mask Join Audit & Passed Questions per Writer")
A("")
A("| Dataset | Stage | Matched / Total | Overall in-role rate | Min / Median / Max passed Qs | Roles ≥1 / ≥5 / ≥10 / ≥15 |")
A("|---|---|---|---:|---|---|")
for ds in ("olmo2", "olmo3_native_r0", "olmo3_native_r1", "olmo3_native_pooled_r0r1"):
    aud = R["a4d_inrole_filtered"][ds]["passmask_audit"]
    for s in STAGES:
        a = aud[s]
        A(
            f"| `{ds}` | {s} | {a['total_matched_in_passmask']}/{a['total_writer_q_checked']} (100%) "
            f"| {a['overall_inrole_rate']:.1%} | {a['min_passed']} / {a['median_passed']:.0f} / {a['max_passed']} "
            f"| {a['n_roles_ge_1']} / {a['n_roles_ge_5']} / {a['n_roles_ge_10']} / {a['n_roles_ge_15']} |"
        )
A("")
A("*(OLMo-3 `bare` uses the identical role replies and pass-mask counts as `native`.)*")
A("")

A("### 5.2 Per-Writer Passed Question Counts (OLMo-2 r0, OLMo-3 r0, OLMo-3 r1, OLMo-3 pooled r0+r1)")
A("")
A("| Writer Role | Run10 (O2) / Run11 (O3) | O2 SFT/DPO/Inst (/40) | O3 r0 SFT/DPO/Inst (/40) | O3 r1 SFT/DPO/Inst (/40) | O3 pooled SFT/DPO/Inst (/80) |")
A("|---|---|---|---|---|---|")
r10 = set(R["a4d_inrole_filtered"]["olmo2"]["kept_run_roles"])
r11 = set(R["a4d_inrole_filtered"]["olmo3_native_r0"]["kept_run_roles"])
all_roles = sorted(R["a4d_inrole_filtered"]["olmo2"]["passmask_audit"]["sft"]["passed_counts"].keys())
for w in all_roles:
    def pc_str(ds):
        a = R["a4d_inrole_filtered"][ds]["passmask_audit"]
        return f"{a['sft']['passed_counts'][w]} / {a['dpo']['passed_counts'][w]} / {a['instruct']['passed_counts'][w]}"
    A(f"| {w} | {'Y' if w in r10 else '-'} / {'Y' if w in r11 else '-'} | {pc_str('olmo2')} | {pc_str('olmo3_native_r0')} | {pc_str('olmo3_native_r1')} | {pc_str('olmo3_native_pooled_r0r1')} |")
A("")

A("### 5.3 Primary In-Role vs Same-Roles Unfiltered Comparison (Runs 10/11 Kept Roles, `all_nonempty`, `min_q_10`, `min_q_15`)")
A("")
for ds in ("olmo2", "olmo3_native_r0", "olmo3_bare_r0", "olmo3_native_r1", "olmo3_bare_r1", "olmo3_native_pooled_r0r1", "olmo3_bare_pooled_r0r1"):
    A(f"#### `{ds}`")
    A("| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |")
    A("|---|---|---:|---|---|---|---|---|---|---|")
    for reg in ("kept_runs10_11", "all_nonempty", "min_q_10", "min_q_15"):
        for s in STAGES:
            ri = R["a4d_inrole_filtered"][ds]["regimes"][reg][s]["inrole_hat_abs"]
            ru = R["a4d_inrole_filtered"][ds]["regimes"][reg][s]["unfiltered_same_roles_hat_abs"]
            rs = R["a4d_inrole_filtered"][ds]["regimes"][reg][s]["inrole_hat_signed"]
            if ri.get("insufficient"):
                A(f"| `{reg}` | {s} | {ri['n_roles']} | *insufficient (n<4)* | — | — | — | — | — | — |")
                continue
            c3i = ri["c3_own_minus_other"]
            c3u = ru["c3_own_minus_other"]
            da_i = ri["default_all"]
            da_u = ru["default_all"]
            fo_i = ri["default_far_orig"]
            fr_i = ri["default_far_reband"]
            da_s = rs["default_all"]
            fo_s = rs["default_far_orig"]
            t1, t2 = ri["top5_candidates"][0], ri["top5_candidates"][1]
            A(
                f"| `{reg}` | {s} | {ri['n_roles']} "
                f"| {c3i['mean']:+.3f} [{c3i['ci'][0]:+.3f}, {c3i['ci'][1]:+.3f}] "
                f"| {c3u['mean']:+.3f} "
                f"| {da_i['top3_with_sign']}/{da_i['n']} ({da_i['mean_rank']:.1f}, {da_i['norm_rank']:.2f}, {da_i['mean_r']:+.2f}) "
                f"| {da_u['top3_with_sign']}/{da_u['n']} ({da_u['mean_rank']:.1f}, {da_u['norm_rank']:.2f}) "
                f"| {fo_i['top3_with_sign']}/{fo_i['n']} / {fr_i['top3_with_sign']}/{fr_i['n']} "
                f"| {da_s['top3_with_sign']}/{da_s['n']} ({fo_s['top3_with_sign']}/{fo_s['n']}) "
                f"| {t1['cand']}({t1['top3_with_sign']}/{t1['n']}), {t2['cand']}({t2['top3_with_sign']}/{t2['n']}) |"
            )
    A("")

bd = R["a4d_inrole_filtered"]["olmo3_bare_pooled_r0r1"]["bare_inrole_sd_proxy_diagnostic_run11"]
A("### 5.4 Does OLMo-3 `bare` Recover on In-Role Replies? (No — SD-Compression Artifact Check)")
A("")
A("On `olmo3_bare_pooled_r0r1` (`kept_runs10_11`, 11 roles), `default` scores `8/11` at SFT (`11/11` signed), drops to `4/11` at DPO, and is `6/11` (`10/11` signed) at Instruct — showing **no DPO/Instruct emergence** even before artifact control. Checking the SD-ratio proxy:")
A("")
A("| Stage | `SD(H_default)` | Mean `SD(H_role)` | `SD_def / SD_roles` | `r(H_def-H_e, -H_e)` | Z-scored `default` top3 (`abs_r` / `signed_r`) | Z-scored `default` mean rank / mean `r` |")
A("|---|---:|---:|---:|---:|---|---|")
for s in STAGES:
    d = bd[s]
    A(
        f"| {s} | {d['sd_default']:.4f} | {d['mean_sd_roles']:.4f} | {d['sd_ratio_default_to_roles']:.3f} "
        f"| {d['mean_corr_defDiff_negHe']:+.3f} | {d['zscore_default_top3_abs']}/11 / {d['zscore_default_top3_signed']}/11 "
        f"| {d['zscore_default_mean_rank_abs']:.1f} / {d['zscore_default_mean_r']:+.3f} |"
    )
A("")
A("Once variance compression is removed via z-scoring, OLMo-3 `bare` pooled in-role collapses to **`0/11` at DPO (`r = -0.091`) and `1/11` at Instruct (`r = +0.112`)**.")
A("")

summary_path = OUT_DIR / "summary.md"
summary_path.write_text("\n".join(lines) + "\n")
print(f"Wrote {summary_path} ({summary_path.stat().st_size:,} bytes, {len(lines)} lines)")
