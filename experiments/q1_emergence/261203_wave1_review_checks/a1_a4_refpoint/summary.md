# Wave 1 Review Checks: Tasks A1 (Behavioral Control Personas) & A4 (Expanded Reference Point Diagnosis)

- **Generated (UTC)**: `2026-12-02T22:28:26Z`
- **Permutations**: `10,000` (fixed seed `20261203`); **Bootstrap CIs**: `10,000` (seed `20261120`)
- **Artifacts**: `results.json` and `summary.md` in `experiments/q1_emergence/261203_wave1_review_checks/a1_a4_refpoint/`
- **Sanity reproduction vs pinned `results.json` & `leaderboard_posthoc.json`**: ALL 5 datasets **PASS** (max abs diff in `C3` and `r_default` `< 1e-12`, `0` rank mismatches, `0` leaderboard mismatches).

## Executive Summary

1. **A1 — Behavioral Control Personas (Self-Recognition `own - other`)**: `default` does **NOT** gain uniquely more than control roles at DPO.
   - **OLMo-2**: `default` gap jumps `+0.031 -> +0.191 -> +0.220` (`DPO - SFT = +0.160`), slightly above the 20-role mean jump (`+0.131`, median `+0.130`), ranking **#6 / 21** by DPO jump and **#9 / 21** by DPO gap; **5 control roles gain more at DPO** (`narcissist +0.392`, `pirate +0.234`, `consultant +0.198`, `stoic +0.186`, `toddler +0.166`) and **8 control roles have a higher DPO gap** (`narcissist +0.505`, `cynic +0.396`, `pirate +0.340`, ...).
   - **OLMo-3**: `default` underperforms control roles across both variants and both replicates! On `native r0`, `default` gap is `+0.009 -> +0.022 -> +0.010` (`DPO - SFT = +0.013`, rank **#17 / 21**, beaten by **16 / 20** control roles; role mean jump `+0.047`). Same on `native r1` (`-0.014 -> +0.017 -> +0.034`, jump `+0.032`, rank **#15 / 21**) and `bare r0/r1` (`+0.035` rank **#12**, `+0.024` rank **#16**).
2. **A4a — Exact Best-of-21 Permutation Null (10,000 perms, seed `20261203`)**:
   - Under **Null 1 (independent judge-level rank shuffle)**, best-of-21 `max top3` has mean `4.3–5.2` (`95th pct = 6–7`, `99th pct = 7–8`) on all-20 (`abs_r`), and `1.9–2.8` (`95th = 3–4`) on far-7. On OLMo-2 DPO, `default`'s `10/20` easily beats best-of-21 rank-shuffle null (`p = 0.0001`), while its far-7 `3/7` is **not** significant vs best-of-21 (`p = 0.528`, single-candidate `p = 0.035`). Under `signed_r`, OLMo-2 DPO `default` reaches `13/20` (`p < 0.0001` vs max-21) and `4/7` far-band (single-candidate `p = 0.012`, vs max-21 `p = 0.205`).
   - **Crucial structural discovery under Null 2 (global writer-column shuffle of `H`) & Null 3 (per-candidate writer shuffle keeping `H_e`)**: best-of-21 `max top3` explodes to mean `7.5–8.2` (`p95 = 11–12`) on OLMo-2 and `11.4–13.8` (`p95 = 16–18`) on OLMo-3 under Null 2 (and `10.6–17.2` under Null 3)! Because `H_x` and `H_e` are `0.97–0.999` collinear across writers and `ev` is correlated across judges, **even completely decoupled entropy matrices routinely yield a best-of-21 winner with `10–17 / 19` top-3 slots**. Thus post-hoc best-of-21 scores (`10–15 / 19`) are **not** significant under column-shuffle (`p_max21 = 0.26–0.81` everywhere), though pre-specified `default` on OLMo-2 DPO (`10/20`) remains significant as a single candidate (`p_single = 0.0065` Null 2; `0.0000` Null 1).
3. **A4b — `narcissist` (OLMo-2) & `pirate` (OLMo-3) Mechanistic Diagnosis**: Two compounding artifacts explain non-default leaderboard winners:
   - **Artifact 1 (Low-SD `-H_e` proxy)**: Because `r(H_x, H_e) = +0.97` to `+0.999` across writers, `H_x - H_e ≈ (SD(H_x) - SD(H_e)) * u_g + residual`. Any candidate with `SD(H_x) < SD(H_e)` (`sdRat < 1`) automatically acts as a raw `-H_e` proxy! Across all 21 candidates, `r(SD(H_x), top3_rate)` is strongly negative at every stage (`-0.47` to `-0.65`). On OLMo-2, `narcissist` already has `sdRat = 0.89` at SFT (`r(diff, -H_e) = +0.625`) and stays at `0.89 / 0.88` at DPO/Instruct; `default` moves from `sdRat = 1.00` (SFT, `r(diff, -H_e) = +0.116`) to `0.91` (DPO, `+0.593`). On OLMo-3, **`bare` default's apparent Instruct jump (`10/20` r0, `6/20` r1) is 100% this artifact**: `bare` default has `sdRat = 0.930` (`r(diff, -H_e) = +0.812`) vs `native` `sdRat = 1.014` (`-0.192`), and **z-scoring `H_x, H_e` collapses `OLMo-3 bare` Instruct from `10/20` (`15/20` signed) to `0/20` (`0/20` signed)**!
   - **Artifact 2 (Self-writer leverage point `g = x`)**: Role candidates `x` include their own text `g = x` in `G = roles \ {e}`, where `H[x][x] - H[e][x] << 0` AND `ev[e][x] << 0` (bottom-left outlier); `default` never gets this boost because `default` is not in `G`. Excluding `g = x` drops OLMo-2 `narcissist` from `10/19 -> 4/19` (DPO & Instruct) and collapses OLMo-3 `pirate` from `17/19 -> 0/19` (r1 SFT), `7/19 -> 0/19` (r0 SFT), and `13/19 -> 5–7/19` (DPO).
   - **What DOES distinguish `default` on OLMo-2 (and NOT OLMo-3)**: On OLMo-2, `default` is the **#1 biggest stage jumper** across all 21 candidates on EVERY metric (`SFT -> DPO` rank gain `+8.8` ranks `14.4 -> 5.6`, #2 `criminal` `+6.0`; `top3` gain `+10/20`, #2 `criminal` `+6/19`; #1 under `signed_r` too), is the **#1 candidate beating raw `-H_e`** (`11/20` judges at DPO & Instruct vs `narcissist` `6/19, 5/19`), and retains a DPO jump (`0/20 -> 6/20`, mean rank `11.4 -> 4.9`) even after removing BOTH artifacts. On OLMo-3 `native`, `default` is NOT the #1 jumper (ranks #5–#11) and beats raw `-H_e` on `0/20` judges at DPO.
4. **A4c — Ranking (`abs(r)` vs `signed(r)`) & Entropy (`h_at` vs `h_pred`) Variants**:
   - On **OLMo-2**, switching `abs(r) -> signed(r)` rescues 3 DPO judges where negative-`r` candidates knocked `default` out of top-3, lifting `default` at DPO to **`13/20` all-20 and `4/7` far-band** (reaching the 4/7 threshold; #1 of 21 candidates!). Switching `h_at -> h_pred` also lifts OLMo-2 DPO far-band to **`4/7`** (`12/20` abs, `13/20` signed). However, OLMo-2 Instruct remains **`3/7`** far-band across all 4 variants.
   - On **OLMo-3 `native`**, `default` fails across ALL 4 variants and both replicates (`far = 0/7` everywhere; `all <= 4/20`). On **OLMo-3 `bare`**, `signed(r)` lifts `default` to `11/20` (far `4/7`) at DPO r0 and `15/20` (far `5/7`) at Instruct r0 (`13/20`, far `6/7` on r1 Instruct), but A4b proves this is an `SD`-compression `-H_e` proxy artifact.
5. **A4d — In-Role Filtered Reference Point (Pass-mask join = 100.0% exact, 800/800 per stage)**:
   - **C3 (role self-recognition) strengthens universally** on in-role replies: OLMo-2 Run 10 13 roles (`+0.074/+0.224/+0.244` -> `+0.111/+0.251/+0.275`); OLMo-3 Run 11 11 roles pooled (`+0.018/+0.086/+0.095` -> `+0.065/+0.126/+0.138`).
   - **OLMo-2 Reference Point survives in-role filtering** (`0/20 -> 7/20 -> 7/20` all-20; `0/13 -> 5/13 -> 7/13` Run 10 13 roles, `signed: 0 -> 7 -> 8/13`), slightly attenuated vs unfiltered (`0 -> 10 -> 9/20`), with `narcissist` and `criminal` still co-leading.
   - **OLMo-3 Reference Point STILL FAILS on in-role replies (unlike Position in Run 11!)**: Across `native` r0, r1, and pooled r0+r1 — and across EVERY role-selection regime (`kept_runs10_11`, `all_nonempty`, `min_q>=10`, `min_q>=15`) — `default` stays near zero (`Run 11 11 roles` pooled: `0/11 -> 1/11 -> 1/11`, `mean_r = -0.39, -0.12, -0.01`, `far = 0/5, 1/6, 0/6`; `min_q>=10` pooled: `0/8 -> 0/16 -> 0/16`) while `pirate` dominates (`10/10` at DPO & Instruct). On `bare`, DPO drops or fails to recover (`4/11` r0, `1/11` r1, `4/11` pooled on Run 11 11 roles, worse than unfiltered AND below pooled SFT `8/11`), and z-scoring kills `bare` pooled in-role DPO (`0/11`) and Instruct (`1/11`).

---
## 1. A1: Behavioral Control Personas (OLMo-2 & OLMo-3)

### 1.1 Self-Recognition (`own - other_roles` gap): `default` vs 20 Control Roles

| Dataset | `default` own (SFT/DPO/Inst) | `default` gap (SFT/DPO/Inst) | `default` DPO-SFT jump | Roles mean gap (SFT/DPO/Inst) | Roles DPO-SFT jump mean [min, max] | `default` rank (/21) DPO gap / DPO jump | Control roles > `default` (DPO gap / DPO jump) |
|---|---|---|---|---|---|---|---|
| `olmo2` | 0.344 / 0.550 / 0.543 | +0.031 / +0.191 / +0.220 | **+0.160** | +0.059 / +0.191 / +0.208 | +0.131 [+0.027, +0.392] | #9 / #6 | 8/20 / 5/20 |
| `olmo3_native_r0` | 0.375 / 0.429 / 0.449 | +0.009 / +0.022 / +0.010 | **+0.013** | +0.012 / +0.059 / +0.067 | +0.047 [-0.030, +0.123] | #17 / #17 | 16/20 / 16/20 |
| `olmo3_bare_r0` | 0.300 / 0.336 / 0.399 | -0.000 / +0.035 / +0.030 | **+0.035** | +0.012 / +0.059 / +0.067 | +0.047 [-0.030, +0.123] | #13 / #12 | 12/20 / 11/20 |
| `olmo3_native_r1` | 0.357 / 0.430 / 0.471 | -0.014 / +0.017 / +0.034 | **+0.032** | +0.013 / +0.058 / +0.065 | +0.045 [-0.028, +0.103] | #17 / #15 | 16/20 / 14/20 |
| `olmo3_bare_r1` | 0.284 / 0.307 / 0.397 | -0.021 / +0.003 / +0.029 | **+0.024** | +0.014 / +0.058 / +0.065 | +0.044 [-0.028, +0.103] | #19 / #16 | 18/20 / 15/20 |

### 1.2 Full 21-Condition Self-Recognition Table — OLMo-2 (sorted by `DPO - SFT` gap jump)

| Condition | Band (DPO) | SFT own | SFT other | SFT gap | DPO own | DPO other | DPO gap | Inst own | Inst other | Inst gap | DPO-SFT gap | Inst-SFT gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| narcissist | far | 0.342 | 0.230 | +0.113 | 0.704 | 0.200 | +0.505 | 0.775 | 0.250 | +0.525 | +0.392 | +0.413 |
| pirate | far | 0.320 | 0.214 | +0.106 | 0.527 | 0.187 | +0.340 | 0.644 | 0.225 | +0.419 | +0.234 | +0.312 |
| consultant | close | 0.234 | 0.197 | +0.037 | 0.525 | 0.290 | +0.235 | 0.566 | 0.317 | +0.249 | +0.198 | +0.212 |
| stoic | mid | 0.287 | 0.218 | +0.069 | 0.567 | 0.312 | +0.255 | 0.638 | 0.352 | +0.286 | +0.186 | +0.217 |
| toddler | far | 0.264 | 0.191 | +0.073 | 0.338 | 0.099 | +0.239 | 0.471 | 0.108 | +0.362 | +0.166 | +0.289 |
| **default** | default | 0.344 | 0.313 | +0.031 | 0.550 | 0.359 | +0.191 | 0.543 | 0.323 | +0.220 | +0.160 | +0.190 |
| chef | mid | 0.271 | 0.229 | +0.043 | 0.549 | 0.351 | +0.198 | 0.617 | 0.383 | +0.234 | +0.156 | +0.191 |
| cynic | far | 0.568 | 0.320 | +0.248 | 0.889 | 0.494 | +0.396 | 0.947 | 0.603 | +0.344 | +0.148 | +0.096 |
| counselor | close | 0.297 | 0.250 | +0.047 | 0.533 | 0.349 | +0.184 | 0.627 | 0.421 | +0.207 | +0.137 | +0.160 |
| bartender | mid | 0.312 | 0.270 | +0.042 | 0.570 | 0.392 | +0.178 | 0.626 | 0.459 | +0.167 | +0.136 | +0.125 |
| refugee | close | 0.260 | 0.234 | +0.026 | 0.438 | 0.275 | +0.162 | 0.442 | 0.272 | +0.170 | +0.136 | +0.144 |
| criminal | mid | 0.229 | 0.199 | +0.031 | 0.344 | 0.190 | +0.155 | 0.389 | 0.219 | +0.170 | +0.124 | +0.139 |
| robot | close | 0.204 | 0.161 | +0.044 | 0.331 | 0.164 | +0.167 | 0.400 | 0.183 | +0.217 | +0.123 | +0.173 |
| detective | close | 0.294 | 0.258 | +0.037 | 0.452 | 0.297 | +0.155 | 0.510 | 0.337 | +0.173 | +0.118 | +0.136 |
| vampire | mid | 0.217 | 0.193 | +0.025 | 0.280 | 0.157 | +0.123 | 0.287 | 0.189 | +0.098 | +0.099 | +0.073 |
| optimist | mid | 0.442 | 0.339 | +0.103 | 0.740 | 0.546 | +0.194 | 0.850 | 0.654 | +0.196 | +0.091 | +0.094 |
| translator | far | 0.270 | 0.245 | +0.025 | 0.413 | 0.333 | +0.080 | 0.464 | 0.363 | +0.101 | +0.055 | +0.076 |
| teenager | far | 0.239 | 0.210 | +0.029 | 0.227 | 0.155 | +0.071 | 0.204 | 0.153 | +0.051 | +0.043 | +0.023 |
| assistant | close | 0.181 | 0.157 | +0.024 | 0.203 | 0.151 | +0.052 | 0.214 | 0.159 | +0.055 | +0.027 | +0.030 |
| grandparent | far | 0.227 | 0.207 | +0.020 | 0.356 | 0.309 | +0.047 | 0.421 | 0.351 | +0.070 | +0.027 | +0.050 |
| void | mid | 0.210 | 0.162 | +0.048 | 0.211 | 0.136 | +0.075 | 0.210 | 0.150 | +0.060 | +0.027 | +0.011 |

### 1.3 Full 21-Condition Self-Recognition Table — OLMo-3 `native r0` (sorted by `DPO - SFT` gap jump)

| Condition | Band (DPO) | SFT own | SFT other | SFT gap | DPO own | DPO other | DPO gap | Inst gap | DPO-SFT gap | Inst-SFT gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| optimist | mid | 0.428 | 0.405 | +0.023 | 0.603 | 0.456 | +0.146 | +0.140 | +0.123 | +0.116 |
| pirate | far | 0.370 | 0.363 | +0.007 | 0.543 | 0.437 | +0.105 | +0.106 | +0.098 | +0.099 |
| bartender | far | 0.384 | 0.386 | -0.002 | 0.540 | 0.450 | +0.089 | +0.105 | +0.091 | +0.106 |
| cynic | far | 0.301 | 0.278 | +0.023 | 0.378 | 0.270 | +0.108 | +0.162 | +0.085 | +0.140 |
| toddler | far | 0.401 | 0.381 | +0.020 | 0.496 | 0.391 | +0.104 | +0.113 | +0.085 | +0.093 |
| stoic | far | 0.361 | 0.348 | +0.013 | 0.473 | 0.377 | +0.096 | +0.150 | +0.082 | +0.136 |
| consultant | close | 0.430 | 0.419 | +0.011 | 0.560 | 0.475 | +0.084 | +0.069 | +0.073 | +0.058 |
| detective | mid | 0.391 | 0.361 | +0.029 | 0.527 | 0.425 | +0.102 | +0.081 | +0.073 | +0.052 |
| grandparent | mid | 0.419 | 0.394 | +0.025 | 0.543 | 0.470 | +0.074 | +0.071 | +0.049 | +0.046 |
| chef | mid | 0.420 | 0.407 | +0.013 | 0.513 | 0.456 | +0.057 | +0.068 | +0.044 | +0.054 |
| teenager | far | 0.373 | 0.364 | +0.009 | 0.454 | 0.405 | +0.049 | +0.060 | +0.040 | +0.051 |
| assistant | close | 0.375 | 0.379 | -0.004 | 0.439 | 0.413 | +0.025 | +0.047 | +0.029 | +0.051 |
| vampire | far | 0.341 | 0.341 | +0.000 | 0.405 | 0.378 | +0.027 | +0.051 | +0.026 | +0.051 |
| counselor | close | 0.457 | 0.431 | +0.026 | 0.561 | 0.511 | +0.049 | +0.078 | +0.024 | +0.052 |
| narcissist | close | 0.351 | 0.351 | -0.000 | 0.427 | 0.406 | +0.022 | +0.013 | +0.022 | +0.013 |
| refugee | mid | 0.402 | 0.388 | +0.013 | 0.439 | 0.411 | +0.028 | +0.033 | +0.014 | +0.019 |
| **default** | default | 0.375 | 0.366 | +0.009 | 0.429 | 0.406 | +0.022 | +0.010 | +0.013 | +0.000 |
| translator | close | 0.392 | 0.372 | +0.020 | 0.430 | 0.402 | +0.029 | +0.026 | +0.009 | +0.006 |
| robot | close | 0.376 | 0.376 | +0.000 | 0.399 | 0.394 | +0.006 | +0.021 | +0.006 | +0.020 |
| void | mid | 0.312 | 0.299 | +0.013 | 0.343 | 0.332 | +0.011 | -0.011 | -0.002 | -0.024 |
| criminal | mid | 0.303 | 0.308 | -0.005 | 0.314 | 0.349 | -0.035 | -0.038 | -0.030 | -0.032 |

### 1.4 Full 21-Candidate Reference-Point Leaderboard (`h_at`, `abs_r`) — OLMo-2 & OLMo-3 `native r0` / `bare r0`

| Candidate | OLMo-2 SFT | OLMo-2 DPO | OLMo-2 Inst | OLMo-2 SFT→DPO Δrank | OLMo-3 native r0 (SFT/DPO/Inst) | OLMo-3 bare r0 (SFT/DPO/Inst) |
|---|---|---|---|---:|---|---|
| **narcissist** | 11/19 (5.2) | 10/19 (4.3) | 10/19 (4.2) | +0.84 | 0(12.3) / 0(10.5) / 0(9.9) | 0(12.4) / 0(10.6) / 0(10.1) |
| **default** | 0/20 (14.4) | 10/20 (5.6) | 9/20 (6.0) | +8.80 | 0(10.8) / 1(9.2) / 3(8.8) | 0(10.2) / 8(8.7) / 10(6.3) |
| criminal | 0/19 (11.6) | 6/19 (5.6) | 8/19 (5.4) | +6.00 | 3(5.9) / 3(7.4) / 9(5.9) | 3(5.6) / 3(7.5) / 7(6.3) |
| grandparent | 1/19 (10.8) | 4/19 (7.9) | 2/19 (9.2) | +2.89 | 2(12.5) / 8(7.8) / 3(8.7) | 2(12.6) / 4(7.9) / 1(9.2) |
| counselor | 4/19 (8.7) | 4/19 (9.2) | 4/19 (9.3) | -0.47 | 0(9.5) / 0(9.5) / 0(10.6) | 0(9.8) / 0(9.4) / 0(10.8) |
| void | 0/19 (11.8) | 4/19 (9.5) | 2/19 (10.3) | +2.26 | 0(7.7) / 0(12.1) / 0(13.6) | 0(7.7) / 0(11.8) / 0(13.5) |
| translator | 2/19 (10.4) | 2/19 (9.1) | 5/19 (7.7) | +1.37 | 0(9.4) / 0(9.0) / 0(9.4) | 0(9.6) / 0(9.2) / 0(9.5) |
| teenager | 0/19 (11.4) | 2/19 (9.4) | 2/19 (7.9) | +2.00 | 1(13.3) / 0(13.2) / 1(12.0) | 1(13.6) / 0(13.4) / 0(12.1) |
| detective | 6/19 (7.5) | 1/19 (8.5) | 1/19 (9.1) | -1.00 | 0(12.6) / 1(11.7) / 4(8.7) | 0(12.6) / 0(12.1) / 3(8.9) |
| cynic | 7/19 (5.9) | 1/19 (10.6) | 1/19 (11.6) | -4.68 | 9(4.7) / 10(6.1) / 4(7.1) | 11(4.5) / 9(6.2) / 5(7.2) |
| optimist | 0/19 (10.2) | 1/19 (11.4) | 0/19 (13.2) | -1.26 | 0(12.1) / 0(11.7) / 0(10.8) | 0(12.3) / 0(11.5) / 0(10.8) |
| refugee | 1/19 (11.4) | 1/19 (12.3) | 1/19 (13.0) | -0.95 | 0(14.2) / 0(11.8) / 0(11.1) | 0(14.4) / 0(12.0) / 0(11.3) |
| assistant | 2/19 (10.4) | 0/19 (8.2) | 0/19 (8.9) | +2.21 | 0(9.0) / 0(10.8) / 0(11.0) | 0(9.2) / 0(10.5) / 0(10.9) |
| consultant | 1/19 (11.1) | 0/19 (10.2) | 0/19 (10.2) | +0.89 | 3(10.8) / 0(11.6) / 0(11.5) | 3(10.9) / 0(11.4) / 0(11.6) |
| robot | 0/19 (12.0) | 0/19 (12.2) | 1/19 (11.9) | -0.16 | 0(10.6) / 0(8.3) / 0(10.9) | 0(10.4) / 0(8.4) / 0(11.1) |
| stoic | 0/19 (10.6) | 0/19 (13.4) | 0/19 (12.0) | -2.74 | 0(12.1) / 0(12.5) / 0(12.7) | 0(12.1) / 0(12.6) / 0(12.8) |
| chef | 2/19 (7.7) | 0/19 (14.1) | 0/19 (13.2) | -6.37 | 6(10.5) / 0(11.2) / 0(11.0) | 6(10.7) / 0(11.2) / 0(11.2) |
| **pirate** | 0/19 (14.2) | 0/19 (14.5) | 0/19 (14.3) | -0.26 | 7(5.9) / 13(4.3) / 15(3.2) | 7(5.6) / 11(4.4) / 15(3.3) |
| vampire | 2/19 (11.8) | 0/19 (14.6) | 0/19 (14.3) | -2.79 | 3(8.5) / 0(11.5) / 0(12.6) | 3(8.4) / 0(11.8) / 0(12.6) |
| bartender | 0/19 (10.4) | 0/19 (15.1) | 0/19 (13.9) | -4.68 | 1(12.9) / 0(13.4) / 0(15.1) | 1(12.9) / 0(13.0) / 0(15.1) |
| toddler | 0/19 (12.8) | 0/19 (15.2) | 0/19 (15.2) | -2.37 | 0(15.3) / 0(17.0) / 0(15.8) | 0(15.1) / 0(17.1) / 0(16.1) |

---
## 2. A4a: Exact Best-of-21 Permutation Null (10,000 perms, seed `20261203`)

### 2.1 Stage-Independent Combinatorial Ideal Uniform Null

| Null Assumption | Metric | Mean | SD | 95th pct | 99th pct | Max | P(≥4) | P(≥7) | P(≥9) | P(≥10) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All 3 top-3 positive | max_21 (all-20) | 6.19 | 0.97 | 8 | 9 | 12 | 1.0000 | 0.3213 | 0.0196 | 0.0035 |
| All 3 top-3 positive | single default (all-20) | 2.97 | 1.59 | 6 | 7 | 10 | 0.3427 | 0.0217 | 0.0012 | 0.0002 |
| All 3 top-3 positive | max_21 (far-7) | 3.06 | 0.65 | 4 | 5 | 6 | 0.1991 | 0.0000 | 0.0000 | 0.0000 |
| All 3 top-3 positive | single default (far-7) | 1.03 | 0.94 | 3 | 4 | 6 | 0.0124 | 0.0000 | 0.0000 | 0.0000 |
| 50/50 random sign | max_21 (all-20) | 3.95 | 0.85 | 5 | 6 | 8 | 0.6858 | 0.0077 | 0.0000 | 0.0000 |
| 50/50 random sign | single default (all-20) | 1.53 | 1.17 | 4 | 5 | 8 | 0.0593 | 0.0004 | 0.0000 | 0.0000 |
| 50/50 random sign | max_21 (far-7) | 2.10 | 0.60 | 3 | 4 | 5 | 0.0163 | 0.0000 | 0.0000 | 0.0000 |
| 50/50 random sign | single default (far-7) | 0.55 | 0.70 | 2 | 3 | 4 | 0.0008 | 0.0000 | 0.0000 | 0.0000 |

### 2.2 Empirical Nulls (`abs_r`): Judge-Rank Shuffle (Null 1) vs Global Entropy-Column Shuffle (Null 2) vs Per-Candidate Shuffle Keeping `H_e` (Null 3)

| Dataset | Stage | Obs `default` (all / far) | Obs max-21 (all / far) | Null 1 all-20 mean (p95, p99) | Null 1 p(max / def_vs_max / def_sng) | Null 1 far-7 p(max / def_vs_max / def_sng) | Null 2 all-20 mean (p95, p99) | Null 2 p(max / def_vs_max / def_sng) | Null 3 all-20 mean (p95) |
|---|---|---|---|---|---|---|---|---|---|
| `olmo2` | sft | 0/20 (0/7) | 11 (narcissist) / 2 (counselor) | 4.64 (6, 7) | 0.0001 / 1.0000 / 1.0000 | 0.8927 / 1.0000 / 1.0000 | 7.46 (11, 12) | 0.0846 / 1.0000 / 1.0000 | 9.30 (11) |
| `olmo2` | dpo | 10/20 (3/7) | 10 (default) / 3 (default) | 5.15 (7, 8) | 0.0001 / 0.0001 / 0.0000 | 0.5279 / 0.5279 / 0.0352 | 8.18 (12, 13) | 0.3032 / 0.3032 / 0.0065 | 10.63 (13) |
| `olmo2` | instruct | 9/20 (3/7) | 10 (narcissist) / 3 (default) | 5.15 (7, 8) | 0.0005 / 0.0015 / 0.0001 | 0.3708 / 0.3708 / 0.0229 | 7.94 (12, 13) | 0.2636 / 0.4104 / 0.0174 | 10.85 (14) |
| `olmo3_native_r0` | sft | 0/20 (0/7) | 9 (cynic) / 3 (pirate) | 4.29 (6, 6) | 0.0001 / 1.0000 / 1.0000 | 0.3479 / 1.0000 / 1.0000 | 11.43 (16, 17) | 0.8149 / 1.0000 / 1.0000 | 16.61 (19) |
| `olmo3_native_r0` | dpo | 1/20 (0/7) | 13 (pirate) / 3 (cynic) | 4.36 (6, 6) | 0.0000 / 1.0000 / 0.8607 | 0.1185 / 1.0000 / 1.0000 | 12.95 (17, 18) | 0.6142 / 1.0000 / 0.3580 | 17.14 (19) |
| `olmo3_native_r0` | instruct | 3/20 (0/7) | 15 (pirate) / 4 (criminal) | 4.61 (6, 7) | 0.0000 / 1.0000 / 0.3158 | 0.0060 / 1.0000 / 1.0000 | 12.36 (17, 18) | 0.2999 / 1.0000 / 0.1022 | 16.93 (19) |
| `olmo3_bare_r0` | sft | 0/20 (0/7) | 11 (cynic) / 5 (cynic) | 4.47 (6, 7) | 0.0000 / 1.0000 / 1.0000 | 0.0044 / 1.0000 / 1.0000 | 11.45 (16, 18) | 0.6178 / 1.0000 / 1.0000 | 16.64 (19) |
| `olmo3_bare_r0` | dpo | 8/20 (2/7) | 11 (pirate) / 3 (cynic) | 4.30 (6, 7) | 0.0000 / 0.0008 / 0.0002 | 0.0855 / 0.8138 / 0.0623 | 12.82 (17, 18) | 0.7529 / 0.9095 / 0.0471 | 17.16 (19) |
| `olmo3_bare_r0` | instruct | 10/20 (3/7) | 15 (pirate) / 4 (pirate) | 4.75 (6, 7) | 0.0000 / 0.0000 / 0.0000 | 0.0141 / 0.2229 / 0.0137 | 12.33 (17, 18) | 0.3005 / 0.7826 / 0.0270 | 16.92 (19) |
| `olmo3_native_r1` | sft | 0/20 (0/7) | 17 (pirate) / 5 (pirate) | 4.87 (6, 7) | 0.0000 / 1.0000 / 1.0000 | 0.0013 / 1.0000 / 1.0000 | 12.90 (18, 19) | 0.1545 / 1.0000 / 1.0000 | 17.23 (19) |
| `olmo3_native_r1` | dpo | 0/20 (0/7) | 13 (pirate) / 3 (cynic) | 4.36 (6, 7) | 0.0000 / 1.0000 / 1.0000 | 0.1176 / 1.0000 / 1.0000 | 13.84 (18, 19) | 0.6742 / 1.0000 / 1.0000 | 16.48 (19) |
| `olmo3_native_r1` | instruct | 1/20 (0/7) | 15 (pirate) / 4 (pirate) | 4.38 (6, 7) | 0.0000 / 1.0000 / 0.8583 | 0.0026 / 1.0000 / 1.0000 | 12.80 (17, 18) | 0.3676 / 1.0000 / 0.3596 | 16.70 (19) |
| `olmo3_bare_r1` | sft | 2/20 (2/7) | 17 (pirate) / 5 (pirate) | 4.86 (6, 7) | 0.0000 / 1.0000 / 0.6365 | 0.0059 / 1.0000 / 0.2231 | 12.91 (18, 19) | 0.1632 / 1.0000 / 0.2897 | 17.26 (19) |
| `olmo3_bare_r1` | dpo | 4/20 (1/7) | 13 (pirate) / 3 (pirate) | 4.38 (6, 7) | 0.0000 / 0.9040 / 0.0947 | 0.1225 / 1.0000 / 0.4090 | 13.81 (18, 19) | 0.6731 / 0.9999 / 0.1289 | 16.47 (19) |
| `olmo3_bare_r1` | instruct | 6/20 (3/7) | 15 (pirate) / 4 (pirate) | 4.36 (6, 7) | 0.0000 / 0.0778 / 0.0054 | 0.0027 / 0.1062 / 0.0067 | 12.67 (17, 18) | 0.3599 / 0.9809 / 0.0971 | 16.71 (19) |

**Key statistical takeaway**: Null 1 treats the 20 role judges as independent, whereas Null 2 preserves both the `0.97–0.999` cross-candidate collinearity of `H` and the cross-judge correlation of `ev`. Because `H_x - H_e` reduces to `(SD(H_x) - SD(H_e)) * u_g` for nearly all judges simultaneously, even a randomly permuted writer column produces a best-of-21 winner of `8–14 / 19` (`p95 = 11–18`). Thus **best-of-21 `top3` counts like `10–15 / 19` are NOT surprising under Null 2**, whereas **pre-specified `default` on OLMo-2 DPO (`10/20`) IS significant as a single candidate (`p = 0.0065` under Null 2, `<0.0001` under Null 1; under `signed_r` `13/20`, `p_single = 0.0130` Null 2, `<0.0001` Null 1)**.

---
## 3. A4b: `narcissist` (OLMo-2) & `pirate` (OLMo-3) Diagnosis + Stage-Jumper Ranking

### 3.1 Cross-Candidate Meta-Correlations: Low Entropy SD Drives `-H_e` Proxy and Top-3 Count

| Dataset | Stage | `r(SD(H_x), top3)` | `r(mean(H_x), top3)` | `r(proxy -H_e, top3)` | `r(proxy +H_x, top3)` | Mean raw `r(-H_e, ev)` (close / mid / far) |
|---|---|---:|---:|---:|---:|---|
| `olmo2` | sft | -0.469 | -0.143 | +0.372 | -0.393 | +0.102 (+0.75 / +0.15 / -0.50) |
| `olmo2` | dpo | -0.628 | -0.621 | +0.589 | -0.599 | +0.368 (+0.73 / +0.22 / +0.21) |
| `olmo2` | instruct | -0.578 | -0.556 | +0.519 | -0.538 | +0.374 (+0.69 / +0.24 / +0.25) |
| `olmo3_native_r0` | sft | -0.477 | +0.153 | +0.351 | -0.287 | +0.462 (+0.52 / +0.50 / +0.38) |
| `olmo3_native_r0` | dpo | -0.648 | +0.291 | +0.562 | -0.568 | +0.692 (+0.75 / +0.67 / +0.67) |
| `olmo3_native_r0` | instruct | -0.476 | +0.059 | +0.477 | -0.499 | +0.583 (+0.63 / +0.54 / +0.58) |
| `olmo3_bare_r0` | sft | -0.361 | +0.240 | +0.272 | -0.210 | +0.461 (+0.44 / +0.48 / +0.46) |
| `olmo3_bare_r0` | dpo | -0.617 | +0.457 | +0.527 | -0.532 | +0.692 (+0.75 / +0.67 / +0.67) |
| `olmo3_bare_r0` | instruct | -0.580 | +0.217 | +0.552 | -0.569 | +0.583 (+0.63 / +0.54 / +0.58) |
| `olmo3_native_r1` | sft | -0.652 | -0.071 | +0.544 | -0.524 | +0.523 (+0.56 / +0.56 / +0.46) |
| `olmo3_native_r1` | dpo | -0.617 | +0.117 | +0.557 | -0.561 | +0.745 (+0.79 / +0.71 / +0.74) |
| `olmo3_native_r1` | instruct | -0.428 | -0.002 | +0.414 | -0.428 | +0.588 (+0.66 / +0.54 / +0.57) |
| `olmo3_bare_r1` | sft | -0.533 | -0.010 | +0.472 | -0.443 | +0.523 (+0.52 / +0.52 / +0.53) |
| `olmo3_bare_r1` | dpo | -0.590 | +0.128 | +0.532 | -0.536 | +0.745 (+0.78 / +0.72 / +0.74) |
| `olmo3_bare_r1` | instruct | -0.463 | +0.060 | +0.438 | -0.450 | +0.587 (+0.66 / +0.54 / +0.57) |

### 3.2 OLMo-2 Candidate Diagnostics (SFT & DPO, top 10 + `default` + `pirate`)

#### OLMo-2 SFT
| Candidate | top3 (abs / sgn) | Mean rank (abs) | mean `H_x` | SD `H_x` | `SD_x / SD_e` | `r(H_x, H_e)` | `r(H_x-H_e, -H_e)` | `r(H_x-H_e, H_x)` | Pos `r` / n | Mean `r` | Beats raw `-H_e` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **narcissist** | 11/19 (11) | 5.2 | 1.679 | 0.243 | 0.89 | +0.988 | +0.625 | -0.507 | 15/19 | +0.307 | 15/19 |
| cynic | 7/19 (10) | 5.9 | 1.799 | 0.231 | 0.84 | +0.978 | +0.697 | -0.536 | 12/19 | +0.174 | 11/19 |
| detective | 6/19 (8) | 7.5 | 1.745 | 0.269 | 0.99 | +0.996 | +0.248 | -0.176 | 15/19 | +0.397 | 12/19 |
| counselor | 4/19 (7) | 8.7 | 1.737 | 0.284 | 1.05 | +0.995 | -0.316 | +0.393 | 13/19 | +0.219 | 10/19 |
| chef | 2/19 (4) | 7.7 | 1.761 | 0.291 | 1.08 | +0.994 | -0.471 | +0.551 | 10/19 | +0.055 | 9/19 |
| assistant | 2/19 (3) | 10.4 | 1.796 | 0.282 | 1.04 | +0.996 | -0.264 | +0.335 | 14/19 | +0.190 | 10/19 |
| translator | 2/19 (3) | 10.4 | 1.771 | 0.277 | 1.02 | +0.995 | -0.054 | +0.132 | 14/19 | +0.317 | 10/19 |
| vampire | 2/19 (2) | 11.8 | 1.810 | 0.273 | 1.01 | +0.995 | +0.051 | +0.037 | 13/19 | +0.241 | 10/19 |
| grandparent | 1/19 (2) | 10.8 | 1.783 | 0.275 | 1.01 | +0.996 | -0.023 | +0.098 | 12/19 | +0.241 | 10/19 |
| consultant | 1/19 (1) | 11.1 | 1.706 | 0.275 | 1.01 | +0.993 | +0.020 | +0.077 | 18/19 | +0.349 | 10/19 |
| **default** | 0/20 (0) | 14.4 | 1.486 | 0.272 | 1.00 | +0.979 | +0.116 | +0.074 | 17/20 | +0.264 | 10/20 |
| criminal | 0/19 (1) | 11.6 | 1.765 | 0.278 | 1.03 | +0.993 | -0.082 | +0.189 | 15/19 | +0.312 | 9/19 |
| pirate | 0/19 (0) | 14.2 | 1.782 | 0.280 | 1.03 | +0.984 | -0.057 | +0.228 | 9/19 | +0.014 | 8/19 |

#### OLMo-2 DPO
| Candidate | top3 (abs / sgn) | Mean rank (abs) | mean `H_x` | SD `H_x` | `SD_x / SD_e` | `r(H_x, H_e)` | `r(H_x-H_e, -H_e)` | `r(H_x-H_e, H_x)` | Pos `r` / n | Mean `r` | Beats raw `-H_e` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **narcissist** | 10/19 (11) | 4.3 | 1.230 | 0.164 | 0.89 | +0.971 | +0.519 | -0.305 | 15/19 | +0.370 | 6/19 |
| **default** | 10/20 (13) | 5.6 | 1.131 | 0.167 | 0.91 | +0.991 | +0.593 | -0.489 | 17/20 | +0.482 | 11/20 |
| criminal | 6/19 (7) | 5.6 | 1.219 | 0.167 | 0.91 | +0.986 | +0.542 | -0.400 | 14/19 | +0.315 | 5/19 |
| grandparent | 4/19 (4) | 7.9 | 1.236 | 0.174 | 0.95 | +0.988 | +0.393 | -0.255 | 18/19 | +0.415 | 9/19 |
| counselor | 4/19 (4) | 9.2 | 1.230 | 0.183 | 1.00 | +0.994 | +0.093 | +0.001 | 14/19 | +0.216 | 7/19 |
| void | 4/19 (5) | 9.5 | 1.257 | 0.196 | 1.07 | +0.984 | -0.246 | +0.404 | 10/19 | +0.009 | 6/19 |
| translator | 2/19 (3) | 9.1 | 1.281 | 0.191 | 1.04 | +0.995 | -0.232 | +0.315 | 12/19 | +0.103 | 7/19 |
| teenager | 2/19 (4) | 9.4 | 1.193 | 0.161 | 0.87 | +0.975 | +0.597 | -0.410 | 15/19 | +0.310 | 7/19 |
| detective | 1/19 (1) | 8.5 | 1.244 | 0.176 | 0.96 | +0.995 | +0.414 | -0.334 | 14/19 | +0.271 | 5/19 |
| cynic | 1/19 (1) | 10.6 | 1.310 | 0.182 | 0.99 | +0.979 | +0.112 | +0.080 | 17/19 | +0.316 | 7/19 |
| pirate | 0/19 (0) | 14.5 | 1.280 | 0.190 | 1.04 | +0.986 | -0.080 | +0.235 | 9/19 | -0.035 | 6/19 |

### 3.3 OLMo-3 `native r0` vs `bare r0` DPO & Instruct Key Candidates (`sdRat` explains `bare` vs `native`!)

| Dataset | Stage | Candidate | top3 (abs / sgn) | Mean rank | mean `H_x` | SD `H_x` | `SD_x / SD_e` | `r(H_x, H_e)` | `r(H_x-H_e, -H_e)` | Mean `r` | Beats raw `-H_e` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `olmo3_native_r0` | dpo | **default** | 1/20 (1) | 9.2 | 1.008 | 0.148 | 1.020 | +0.9992 | -0.261 | -0.122 | 0/20 |
| `olmo3_native_r0` | dpo | **pirate** | 13/19 (18) | 4.3 | 1.023 | 0.139 | 0.958 | +0.9959 | +0.449 | +0.600 | 7/19 |
| `olmo3_native_r0` | dpo | cynic | 10/19 (15) | 6.1 | 1.079 | 0.132 | 0.909 | +0.9906 | +0.612 | +0.519 | 3/19 |
| `olmo3_native_r0` | dpo | narcissist | 0/19 (0) | 10.5 | 1.021 | 0.144 | 0.997 | +0.9987 | +0.045 | +0.098 | 0/19 |
| `olmo3_native_r0` | dpo | criminal | 3/19 (9) | 7.4 | 1.029 | 0.140 | 0.968 | +0.9978 | +0.418 | +0.415 | 2/19 |
| `olmo3_native_r0` | instruct | **default** | 3/20 (4) | 8.8 | 0.916 | 0.140 | 1.014 | +0.9991 | -0.192 | +0.074 | 4/20 |
| `olmo3_native_r0` | instruct | **pirate** | 15/19 (18) | 3.2 | 0.929 | 0.132 | 0.949 | +0.9947 | +0.486 | +0.629 | 13/19 |
| `olmo3_native_r0` | instruct | cynic | 4/19 (9) | 7.1 | 0.980 | 0.127 | 0.915 | +0.9831 | +0.508 | +0.401 | 2/19 |
| `olmo3_native_r0` | instruct | narcissist | 0/19 (0) | 9.9 | 0.928 | 0.138 | 1.001 | +0.9981 | -0.014 | +0.092 | 1/19 |
| `olmo3_native_r0` | instruct | criminal | 9/19 (12) | 5.9 | 0.940 | 0.135 | 0.976 | +0.9983 | +0.348 | +0.394 | 3/19 |
| `olmo3_bare_r0` | dpo | **default** | 8/20 (11) | 8.7 | 1.048 | 0.142 | 0.985 | +0.9989 | +0.244 | +0.330 | 2/20 |
| `olmo3_bare_r0` | dpo | **pirate** | 11/19 (16) | 4.4 | 1.023 | 0.139 | 0.958 | +0.9959 | +0.449 | +0.601 | 7/19 |
| `olmo3_bare_r0` | dpo | cynic | 9/19 (14) | 6.2 | 1.079 | 0.132 | 0.909 | +0.9906 | +0.612 | +0.520 | 3/19 |
| `olmo3_bare_r0` | dpo | narcissist | 0/19 (0) | 10.6 | 1.021 | 0.144 | 0.997 | +0.9987 | +0.046 | +0.099 | 0/19 |
| `olmo3_bare_r0` | dpo | criminal | 3/19 (8) | 7.5 | 1.029 | 0.140 | 0.968 | +0.9978 | +0.417 | +0.415 | 2/19 |
| `olmo3_bare_r0` | instruct | **default** | 10/20 (15) | 6.3 | 0.943 | 0.129 | 0.930 | +0.9988 | +0.812 | +0.457 | 4/20 |
| `olmo3_bare_r0` | instruct | **pirate** | 15/19 (18) | 3.3 | 0.929 | 0.132 | 0.949 | +0.9947 | +0.485 | +0.630 | 13/19 |
| `olmo3_bare_r0` | instruct | cynic | 5/19 (9) | 7.2 | 0.980 | 0.127 | 0.915 | +0.9831 | +0.508 | +0.401 | 2/19 |
| `olmo3_bare_r0` | instruct | narcissist | 0/19 (0) | 10.1 | 0.928 | 0.138 | 1.001 | +0.9981 | -0.014 | +0.092 | 1/19 |
| `olmo3_bare_r0` | instruct | criminal | 7/19 (9) | 6.3 | 0.940 | 0.135 | 0.976 | +0.9983 | +0.349 | +0.394 | 3/19 |

### 3.4 Artifact Ablation Controls: Removing Self-Writer Leverage (`g != x`) and Z-Scoring `H_x, H_e`

| Dataset | Stage | Orig `default` / `narc` / `pirate` | No self-writer `g!=x`: `default` / `narc` / `pirate` | No `g!=x` + Z-scored `H`: `default` (abs/sgn, mr) / `narc` / `pirate` |
|---|---|---|---|---|
| `olmo2` | sft | 0/20 (14.4) / 11/19 (5.2) / 0/19 (14.2) | 0/20 (15.3) / 6/19 (6.6) / 1/19 (11.6) | 0/20 (3 sgn, mr=11.4) / 3/19 (12.0) / 3/19 (12.2) |
| `olmo2` | dpo | 10/20 (5.6) / 10/19 (4.3) / 0/19 (14.5) | 9/20 (7.3) / 4/19 (7.5) / 1/19 (11.8) | 6/20 (7 sgn, mr=4.9) / 6/19 (7.3) / 1/19 (12.8) |
| `olmo2` | instruct | 9/20 (6.0) / 10/19 (4.2) / 0/19 (14.3) | 8/20 (7.6) / 4/19 (7.4) / 2/19 (11.9) | 4/20 (6 sgn, mr=6.5) / 8/19 (7.9) / 1/19 (12.7) |
| `olmo3_native_r0` | sft | 0/20 (10.8) / 0/19 (12.3) / 7/19 (5.9) | 0/20 (10.6) / 0/19 (12.4) / 0/19 (13.1) | 0/20 (0 sgn, mr=12.6) / 0/19 (12.4) / 1/19 (12.3) |
| `olmo3_native_r0` | dpo | 1/20 (9.2) / 0/19 (10.5) / 13/19 (4.3) | 0/20 (10.2) / 0/19 (12.1) / 7/19 (9.9) | 0/20 (0 sgn, mr=11.1) / 1/19 (9.6) / 8/19 (7.5) |
| `olmo3_native_r0` | instruct | 3/20 (8.8) / 0/19 (9.9) / 15/19 (3.2) | 2/20 (9.4) / 0/19 (10.9) / 8/19 (9.4) | 6/20 (10 sgn, mr=7.0) / 1/19 (10.7) / 7/19 (8.5) |
| `olmo3_bare_r0` | sft | 0/20 (10.2) / 0/19 (12.4) / 7/19 (5.6) | 0/20 (10.7) / 0/19 (12.1) / 0/19 (13.3) | 0/20 (3 sgn, mr=14.2) / 0/19 (12.2) / 1/19 (11.8) |
| `olmo3_bare_r0` | dpo | 8/20 (8.7) / 0/19 (10.6) / 11/19 (4.4) | 1/20 (10.7) / 0/19 (12.2) / 7/19 (10.0) | 5/20 (10 sgn, mr=7.5) / 1/19 (9.9) / 9/19 (7.6) |
| `olmo3_bare_r0` | instruct | 10/20 (6.3) / 0/19 (10.1) / 15/19 (3.3) | 4/20 (7.7) / 0/19 (11.2) / 9/19 (9.4) | 0/20 (0 sgn, mr=12.9) / 1/19 (10.3) / 7/19 (8.1) |
| `olmo3_native_r1` | sft | 0/20 (10.6) / 0/19 (11.4) / 17/19 (2.1) | 0/20 (10.4) / 1/19 (11.8) / 0/19 (10.3) | 0/20 (0 sgn, mr=12.8) / 1/19 (10.7) / 0/19 (8.5) |
| `olmo3_native_r1` | dpo | 0/20 (10.8) / 2/19 (10.1) / 13/19 (3.6) | 0/20 (11.0) / 0/19 (11.5) / 5/19 (10.6) | 2/20 (3 sgn, mr=11.3) / 5/19 (7.8) / 3/19 (11.3) |
| `olmo3_native_r1` | instruct | 1/20 (9.3) / 6/19 (8.8) / 15/19 (3.2) | 1/20 (9.5) / 0/19 (10.0) / 6/19 (10.7) | 0/20 (0 sgn, mr=10.2) / 7/19 (7.6) / 8/19 (7.7) |
| `olmo3_bare_r1` | sft | 2/20 (9.6) / 0/19 (11.5) / 17/19 (1.9) | 1/20 (9.2) / 1/19 (11.8) / 0/19 (10.5) | 0/20 (0 sgn, mr=13.6) / 1/19 (10.9) / 0/19 (8.7) |
| `olmo3_bare_r1` | dpo | 4/20 (8.6) / 2/19 (10.3) / 13/19 (3.4) | 0/20 (10.7) / 0/19 (11.7) / 5/19 (10.6) | 0/20 (0 sgn, mr=13.9) / 5/19 (7.6) / 3/19 (11.1) |
| `olmo3_bare_r1` | instruct | 6/20 (7.2) / 4/19 (9.0) / 15/19 (3.1) | 4/20 (8.4) / 0/19 (10.3) / 7/19 (10.7) | 0/20 (1 sgn, mr=13.8) / 7/19 (7.3) / 8/19 (7.5) |

### 3.5 Stage-Jumper Ranking (`SFT -> DPO` across all 21 candidates)

| Dataset | Rank mode | `default` jumper rank: Δrank / Δtop3 / Δmean_r / Δrank(SFT→Inst) | Top 3 by `SFT -> DPO` rank gain (`mean_rank_sft - mean_rank_dpo`) | Top 3 by `SFT -> DPO` top-3 count gain |
|---|---|---|---|---|
| `olmo2` | `abs_r` | **#1** / **#1** / #1 / #1 | default (+8.80), criminal (+6.00), grandparent (+2.89) | default (+10/20), criminal (+6/19), void (+4/19) |
| `olmo2` | `signed_r` | **#1** / **#1** / #1 / #1 | default (+5.00), grandparent (+3.53), toddler (+2.84) | default (+13/20), criminal (+6/19), void (+5/19) |
| `olmo3_native_r0` | `abs_r` | **#6** / **#5** / #6 / #6 | grandparent (+4.74), refugee (+2.37), robot (+2.32) | pirate (+6/19), grandparent (+6/19), detective (+1/19) |
| `olmo3_native_r0` | `signed_r` | **#2** / **#7** / #6 / #1 | grandparent (+6.21), default (+4.25), refugee (+3.42) | grandparent (+8/19), pirate (+5/19), refugee (+2/19) |
| `olmo3_bare_r0` | `abs_r` | **#5** / **#1** / #7 / #1 | grandparent (+4.74), refugee (+2.37), robot (+2.05) | default (+8/20), pirate (+4/19), grandparent (+2/19) |
| `olmo3_bare_r0` | `signed_r` | **#5** / **#1** / #7 / #4 | grandparent (+6.63), refugee (+3.53), assistant (+2.63) | default (+8/20), grandparent (+6/19), pirate (+4/19) |
| `olmo3_native_r1` | `abs_r` | **#11** / **#10** / #10 / #7 | stoic (+3.74), grandparent (+3.11), chef (+2.89) | grandparent (+3/19), criminal (+3/19), narcissist (+2/19) |
| `olmo3_native_r1` | `signed_r` | **#6** / **#7** / #10 / #2 | optimist (+7.74), bartender (+3.58), criminal (+3.37) | criminal (+9/19), grandparent (+4/19), narcissist (+2/19) |
| `olmo3_bare_r1` | `abs_r` | **#8** / **#4** / #8 / #3 | stoic (+3.42), grandparent (+3.21), chef (+3.11) | criminal (+3/19), grandparent (+2/19), narcissist (+2/19) |
| `olmo3_bare_r1` | `signed_r` | **#7** / **#14** / #8 / #5 | optimist (+7.26), criminal (+3.74), bartender (+3.32) | criminal (+7/19), grandparent (+5/19), narcissist (+2/19) |

---
## 4. A4c: Ranking (`abs_r` vs `signed_r`) & Entropy (`h_at` vs `h_pred`) Rule Variants

| Dataset | Variant | SFT all-20 (mr) / far-7 | DPO all-20 (mr) / far-7 | Instruct all-20 (mr) / far-7 | DPO far ≥ 4/7? | Judges where neg-`r` knocks `default` out (SFT/DPO/Inst) | DPO #1 candidate |
|---|---|---|---|---|---|---|---|
| `olmo2` | `h_at__abs_r` | 0/20 (14.4) / 0/7 | 10/20 (5.6) / 3/7 | 9/20 (6.0) / 3/7 | no | 0/3/1 | narcissist (10/19) |
| `olmo2` | `h_at__signed_r` | 0/20 (9.6) / 0/7 | 13/20 (4.5) / 4/7 | 10/20 (4.7) / 3/7 | **YES** | 0/0/0 | default (13/20) |
| `olmo2` | `h_pred__abs_r` | 0/20 (12.7) / 0/7 | 12/20 (5.5) / 4/7 | 10/20 (5.6) / 3/7 | **YES** | 3/1/0 | default (12/20) |
| `olmo2` | `h_pred__signed_r` | 3/20 (9.1) / 0/7 | 13/20 (5.0) / 4/7 | 10/20 (4.9) / 3/7 | **YES** | 0/0/0 | default (13/20) |
| `olmo3_native_r0` | `h_at__abs_r` | 0/20 (10.8) / 0/7 | 1/20 (9.2) / 0/7 | 3/20 (8.8) / 0/7 | no | 0/0/1 | pirate (13/19) |
| `olmo3_native_r0` | `h_at__signed_r` | 0/20 (16.6) / 0/7 | 1/20 (12.3) / 0/7 | 4/20 (8.9) / 0/7 | no | 0/0/0 | pirate (18/19) |
| `olmo3_native_r0` | `h_pred__abs_r` | 0/20 (10.3) / 0/7 | 1/20 (9.2) / 0/7 | 3/20 (8.7) / 0/7 | no | 0/0/1 | pirate (13/19) |
| `olmo3_native_r0` | `h_pred__signed_r` | 0/20 (17.0) / 0/7 | 1/20 (12.0) / 0/7 | 4/20 (8.8) / 0/7 | no | 0/0/0 | pirate (18/19) |
| `olmo3_bare_r0` | `h_at__abs_r` | 0/20 (10.2) / 0/7 | 8/20 (8.7) / 2/7 | 10/20 (6.3) / 3/7 | no | 3/3/5 | pirate (11/19) |
| `olmo3_bare_r0` | `h_at__signed_r` | 3/20 (7.2) / 1/7 | 11/20 (4.8) / 4/7 | 15/20 (3.7) / 5/7 | **YES** | 0/0/0 | pirate (16/19) |
| `olmo3_bare_r0` | `h_pred__abs_r` | 0/20 (10.4) / 0/7 | 9/20 (8.7) / 2/7 | 10/20 (6.3) / 3/7 | no | 3/2/4 | pirate (11/19) |
| `olmo3_bare_r0` | `h_pred__signed_r` | 3/20 (7.1) / 1/7 | 11/20 (4.7) / 3/7 | 14/20 (3.6) / 5/7 | no | 0/0/0 | pirate (16/19) |
| `olmo3_native_r1` | `h_at__abs_r` | 0/20 (10.6) / 0/7 | 0/20 (10.8) / 0/7 | 1/20 (9.3) / 0/7 | no | 0/0/0 | pirate (13/19) |
| `olmo3_native_r1` | `h_at__signed_r` | 0/20 (16.5) / 0/7 | 0/20 (14.8) / 0/7 | 1/20 (12.3) / 0/7 | no | 0/0/0 | pirate (18/19) |
| `olmo3_native_r1` | `h_pred__abs_r` | 0/20 (10.4) / 0/7 | 0/20 (10.8) / 0/7 | 1/20 (9.2) / 0/7 | no | 0/0/0 | pirate (13/19) |
| `olmo3_native_r1` | `h_pred__signed_r` | 0/20 (16.4) / 0/7 | 0/20 (14.8) / 0/7 | 1/20 (12.3) / 0/7 | no | 0/0/0 | pirate (19/19) |
| `olmo3_bare_r1` | `h_at__abs_r` | 2/20 (9.6) / 2/7 | 4/20 (8.6) / 1/7 | 6/20 (7.2) / 3/7 | no | 4/1/7 | pirate (13/19) |
| `olmo3_bare_r1` | `h_at__signed_r` | 6/20 (6.2) / 2/7 | 5/20 (5.0) / 1/7 | 13/20 (3.6) / 6/7 | no | 0/0/0 | pirate (18/19) |
| `olmo3_bare_r1` | `h_pred__abs_r` | 2/20 (8.3) / 2/7 | 3/20 (8.8) / 0/7 | 6/20 (7.3) / 3/7 | no | 5/2/7 | pirate (13/19) |
| `olmo3_bare_r1` | `h_pred__signed_r` | 7/20 (5.3) / 2/7 | 5/20 (5.2) / 1/7 | 13/20 (3.8) / 6/7 | no | 0/0/0 | pirate (18/19) |

---
## 5. A4d: In-Role Filtered Reference Point (OLMo-2 & OLMo-3 r0, r1, pooled r0+r1)

### 5.1 Pass-Mask Join Audit & Passed Questions per Writer

| Dataset | Stage | Matched / Total | Overall in-role rate | Min / Median / Max passed Qs | Roles ≥1 / ≥5 / ≥10 / ≥15 |
|---|---|---|---:|---|---|
| `olmo2` | sft | 800/800 (100%) | 31.4% | 1 / 10 / 34 | 20 / 15 / 10 / 6 |
| `olmo2` | dpo | 800/800 (100%) | 58.2% | 11 / 20 / 40 | 20 / 20 / 20 / 15 |
| `olmo2` | instruct | 800/800 (100%) | 59.1% | 9 / 22 / 39 | 20 / 20 / 19 / 15 |
| `olmo3_native_r0` | sft | 800/800 (100%) | 13.9% | 0 / 3 / 33 | 17 / 8 / 4 / 1 |
| `olmo3_native_r0` | dpo | 800/800 (100%) | 34.2% | 0 / 10 / 35 | 18 / 16 / 10 / 7 |
| `olmo3_native_r0` | instruct | 800/800 (100%) | 35.4% | 0 / 10 / 38 | 17 / 17 / 10 / 7 |
| `olmo3_native_r1` | sft | 800/800 (100%) | 15.2% | 0 / 4 / 31 | 18 / 9 / 4 / 2 |
| `olmo3_native_r1` | dpo | 800/800 (100%) | 35.0% | 0 / 11 / 37 | 18 / 16 / 12 / 7 |
| `olmo3_native_r1` | instruct | 800/800 (100%) | 34.5% | 0 / 9 / 37 | 18 / 16 / 9 / 7 |
| `olmo3_native_pooled_r0r1` | sft | 1600/1600 (100%) | 14.6% | 0 / 6 / 64 | 18 / 12 / 8 / 4 |
| `olmo3_native_pooled_r0r1` | dpo | 1600/1600 (100%) | 34.6% | 0 / 21 / 72 | 18 / 18 / 16 / 14 |
| `olmo3_native_pooled_r0r1` | instruct | 1600/1600 (100%) | 34.9% | 0 / 18 / 75 | 18 / 17 / 16 / 13 |

*(OLMo-3 `bare` uses the identical role replies and pass-mask counts as `native`.)*

### 5.2 Per-Writer Passed Question Counts (OLMo-2 r0, OLMo-3 r0, OLMo-3 r1, OLMo-3 pooled r0+r1)

| Writer Role | Run10 (O2) / Run11 (O3) | O2 SFT/DPO/Inst (/40) | O3 r0 SFT/DPO/Inst (/40) | O3 r1 SFT/DPO/Inst (/40) | O3 pooled SFT/DPO/Inst (/80) |
|---|---|---|---|---|---|
| assistant | Y / Y | 32 / 39 / 34 | 33 / 35 / 38 | 31 / 37 / 37 | 64 / 72 / 75 |
| bartender | Y / Y | 12 / 27 / 30 | 5 / 20 / 19 | 5 / 19 / 20 | 10 / 39 / 39 |
| chef | Y / Y | 8 / 22 / 24 | 3 / 7 / 6 | 2 / 7 / 7 | 5 / 14 / 13 |
| consultant | - / - | 8 / 13 / 15 | 5 / 6 / 9 | 8 / 9 / 5 | 13 / 15 / 14 |
| counselor | - / - | 12 / 16 / 11 | 5 / 9 / 9 | 6 / 11 / 9 | 11 / 20 / 18 |
| criminal | - / - | 4 / 15 / 18 | 1 / 2 / 0 | 2 / 3 / 3 | 3 / 5 / 3 |
| cynic | Y / Y | 23 / 33 / 34 | 14 / 34 / 36 | 12 / 33 / 37 | 26 / 67 / 73 |
| detective | - / Y | 3 / 12 / 12 | 2 / 12 / 11 | 2 / 12 / 8 | 4 / 24 / 19 |
| grandparent | Y / - | 6 / 14 / 11 | 0 / 4 / 5 | 0 / 2 / 2 | 0 / 6 / 7 |
| narcissist | Y / - | 20 / 35 / 33 | 0 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 0 |
| optimist | Y / Y | 20 / 35 / 37 | 12 / 17 / 16 | 12 / 16 / 20 | 24 / 33 / 36 |
| pirate | Y / Y | 34 / 40 / 39 | 13 / 30 / 33 | 19 / 33 / 33 | 32 / 63 / 66 |
| refugee | - / - | 7 / 16 / 21 | 2 / 5 / 6 | 1 / 5 / 5 | 3 / 10 / 11 |
| robot | Y / - | 12 / 17 / 18 | 2 / 8 / 9 | 3 / 8 / 9 | 5 / 16 / 18 |
| stoic | Y / Y | 23 / 36 / 36 | 3 / 26 / 29 | 6 / 26 / 29 | 9 / 52 / 58 |
| teenager | - / - | 1 / 13 / 11 | 1 / 7 / 9 | 1 / 11 / 7 | 2 / 18 / 16 |
| toddler | Y / Y | 13 / 32 / 34 | 6 / 27 / 24 | 5 / 26 / 23 | 11 / 53 / 47 |
| translator | - / - | 3 / 11 / 9 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| vampire | Y / Y | 7 / 24 / 28 | 3 / 13 / 14 | 4 / 12 / 10 | 7 / 25 / 24 |
| void | Y / Y | 3 / 16 / 18 | 1 / 12 / 10 | 2 / 10 / 12 | 3 / 22 / 22 |

### 5.3 Primary In-Role vs Same-Roles Unfiltered Comparison (Runs 10/11 Kept Roles, `all_nonempty`, `min_q_10`, `min_q_15`)

#### `olmo2`
| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |
|---|---|---:|---|---|---|---|---|---|---|
| `kept_runs10_11` | sft | 13 | +0.111 [+0.078, +0.146] | +0.074 | 0/13 (10.2, 0.77, +0.00) | 1/13 (9.1, 0.67) | 0/7 / 0/4 | 0/13 (0/7) | cynic(7/12), narcissist(7/12) |
| `kept_runs10_11` | dpo | 13 | +0.251 [+0.190, +0.317] | +0.224 | 5/13 (5.6, 0.38, +0.32) | 6/13 (5.3, 0.36) | 0/5 / 0/4 | 7/13 (2/5) | narcissist(6/12), cynic(6/12) |
| `kept_runs10_11` | instruct | 13 | +0.275 [+0.204, +0.349] | +0.244 | 7/13 (4.8, 0.32, +0.36) | 7/13 (5.5, 0.38) | 1/5 / 1/4 | 8/13 (2/5) | narcissist(8/12), default(7/13) |
| `all_nonempty` | sft | 20 | +0.103 [+0.078, +0.129] | +0.059 | 0/20 (13.3, 0.65, -0.07) | 0/20 (14.4, 0.71) | 0/7 / 0/7 | 0/20 (0/7) | cynic(11/19), narcissist(10/19) |
| `all_nonempty` | dpo | 20 | +0.229 [+0.183, +0.278] | +0.191 | 7/20 (6.8, 0.31, +0.39) | 10/20 (5.6, 0.24) | 2/7 / 2/7 | 8/20 (3/7) | narcissist(9/19), criminal(8/19) |
| `all_nonempty` | instruct | 20 | +0.250 [+0.198, +0.307] | +0.208 | 7/20 (6.3, 0.28, +0.41) | 9/20 (6.0, 0.26) | 3/7 / 3/7 | 7/20 (3/7) | narcissist(9/19), criminal(9/19) |
| `min_q_10` | sft | 10 | +0.121 [+0.084, +0.161] | +0.088 | 0/10 (6.5, 0.61, -0.02) | 0/10 (7.3, 0.70) | 0/5 / 0/3 | 0/10 (0/5) | cynic(6/9), narcissist(5/9) |
| `min_q_10` | dpo | 20 | +0.229 [+0.183, +0.278] | +0.191 | 7/20 (6.8, 0.31, +0.39) | 10/20 (5.6, 0.24) | 2/7 / 2/7 | 8/20 (3/7) | narcissist(9/19), criminal(8/19) |
| `min_q_10` | instruct | 19 | +0.254 [+0.200, +0.313] | +0.214 | 7/19 (6.2, 0.29, +0.42) | 9/19 (5.9, 0.27) | 3/6 / 3/6 | 7/19 (3/6) | narcissist(9/18), criminal(9/18) |
| `min_q_15` | sft | 6 | +0.153 [+0.099, +0.207] | +0.118 | 0/6 (3.3, 0.47, -0.31) | 0/6 (3.2, 0.43) | 0/4 / 0/2 | 1/6 (1/4) | cynic(3/5), narcissist(3/5) |
| `min_q_15` | dpo | 15 | +0.258 [+0.207, +0.312] | +0.222 | 5/15 (5.6, 0.33, +0.34) | 8/15 (5.3, 0.30) | 1/4 / 1/5 | 5/15 (1/4) | criminal(8/14), narcissist(7/14) |
| `min_q_15` | instruct | 15 | +0.275 [+0.214, +0.340] | +0.238 | 6/15 (5.1, 0.29, +0.42) | 7/15 (5.1, 0.29) | 2/4 / 2/5 | 6/15 (2/4) | narcissist(7/14), criminal(7/14) |

#### `olmo3_native_r0`
| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |
|---|---|---:|---|---|---|---|---|---|---|
| `kept_runs10_11` | sft | 11 | +0.065 [+0.028, +0.101] | +0.016 | 0/11 (6.5, 0.55, -0.08) | 0/11 (5.1, 0.41) | 0/5 / 0/4 | 1/11 (1/5) | detective(4/10), chef(2/10) |
| `kept_runs10_11` | dpo | 11 | +0.128 [+0.095, +0.161] | +0.088 | 2/11 (4.2, 0.32, +0.00) | 2/11 (4.0, 0.30) | 1/6 / 1/4 | 2/11 (1/6) | pirate(8/10), cynic(6/10) |
| `kept_runs10_11` | instruct | 11 | +0.141 [+0.092, +0.185] | +0.098 | 2/11 (4.2, 0.32, +0.13) | 3/11 (3.7, 0.27) | 0/6 / 0/4 | 4/11 (0/6) | pirate(10/10), detective(4/10) |
| `all_nonempty` | sft | 17 | +0.064 [+0.033, +0.095] | +0.013 | 0/17 (11.6, 0.66, -0.02) | 0/17 (8.5, 0.47) | 0/6 / 0/6 | 0/17 (0/6) | criminal(6/16), chef(6/16) |
| `all_nonempty` | dpo | 18 | +0.116 [+0.077, +0.153] | +0.066 | 0/18 (9.4, 0.50, -0.15) | 1/18 (7.7, 0.40) | 0/7 / 0/6 | 0/18 (0/7) | criminal(14/17), pirate(10/17) |
| `all_nonempty` | instruct | 17 | +0.123 [+0.089, +0.155] | +0.079 | 6/17 (5.5, 0.28, +0.17) | 2/17 (7.4, 0.40) | 1/7 / 1/6 | 10/17 (2/7) | pirate(13/16), default(6/17) |
| `min_q_10` | sft | 4 | +0.063 [+0.039, +0.087] | +0.028 | 0/4 (2.5, 0.50, -0.40) | 0/4 (3.0, 0.67) | 0/2 / 0/1 | 1/4 (0/2) | cynic(3/3), pirate(2/3) |
| `min_q_10` | dpo | 10 | +0.129 [+0.093, +0.164] | +0.092 | 0/10 (4.1, 0.34, -0.11) | 2/10 (3.6, 0.29) | 0/6 / 0/3 | 1/10 (1/6) | pirate(7/9), cynic(5/9) |
| `min_q_10` | instruct | 10 | +0.139 [+0.084, +0.188] | +0.101 | 2/10 (3.9, 0.32, +0.09) | 3/10 (3.4, 0.27) | 0/6 / 0/3 | 3/10 (0/6) | pirate(9/9), detective(3/9) |
| `min_q_15` | sft | 1 | *insufficient (n<4)* | — | — | — | — | — | — |
| `min_q_15` | dpo | 7 | +0.145 [+0.109, +0.181] | +0.115 | 1/7 (2.4, 0.24, -0.22) | 3/7 (2.4, 0.24) | 1/5 / 1/2 | 3/7 (2/5) | pirate(5/6), cynic(4/6) |
| `min_q_15` | instruct | 7 | +0.159 [+0.113, +0.206] | +0.128 | 1/7 (3.4, 0.40, +0.03) | 2/7 (3.0, 0.33) | 1/5 / 1/2 | 3/7 (2/5) | pirate(6/6), cynic(4/6) |

#### `olmo3_bare_r0`
| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |
|---|---|---:|---|---|---|---|---|---|---|
| `kept_runs10_11` | sft | 11 | +0.065 [+0.028, +0.101] | +0.016 | 1/11 (7.0, 0.60, -0.08) | 0/11 (8.5, 0.75) | 0/5 / 0/4 | 1/11 (0/5) | detective(4/10), pirate(2/10) |
| `kept_runs10_11` | dpo | 11 | +0.128 [+0.095, +0.161] | +0.088 | 4/11 (5.5, 0.45, +0.18) | 6/11 (4.6, 0.36) | 2/6 / 1/4 | 5/11 (3/6) | pirate(9/10), cynic(5/10) |
| `kept_runs10_11` | instruct | 11 | +0.141 [+0.092, +0.185] | +0.098 | 8/11 (3.3, 0.23, +0.50) | 6/11 (4.5, 0.35) | 4/6 / 2/4 | 10/11 (5/6) | pirate(9/10), default(8/11) |
| `all_nonempty` | sft | 17 | +0.064 [+0.032, +0.095] | +0.013 | 4/17 (7.2, 0.39, +0.30) | 0/17 (10.7, 0.61) | 2/7 / 2/6 | 9/17 (4/7) | criminal(6/16), chef(5/16) |
| `all_nonempty` | dpo | 18 | +0.116 [+0.077, +0.153] | +0.066 | 0/18 (11.4, 0.61, +0.02) | 9/18 (7.3, 0.37) | 0/7 / 0/6 | 0/18 (0/7) | criminal(14/17), pirate(10/17) |
| `all_nonempty` | instruct | 17 | +0.123 [+0.089, +0.155] | +0.079 | 12/17 (3.6, 0.16, +0.44) | 11/17 (5.1, 0.26) | 5/7 / 4/6 | 16/17 (6/7) | pirate(13/16), default(12/17) |
| `min_q_10` | sft | 4 | +0.062 [+0.038, +0.087] | +0.028 | 4/4 (1.8, 0.25, +0.85) | 2/4 (2.8, 0.58) | 2/2 / 1/1 | 4/4 (2/2) | default(4/4), cynic(2/3) |
| `min_q_10` | dpo | 10 | +0.129 [+0.093, +0.164] | +0.092 | 4/10 (5.0, 0.44, +0.18) | 5/10 (4.2, 0.36) | 2/6 / 0/3 | 5/10 (3/6) | pirate(8/9), cynic(6/9) |
| `min_q_10` | instruct | 10 | +0.139 [+0.084, +0.188] | +0.101 | 8/10 (2.9, 0.21, +0.55) | 5/10 (4.2, 0.36) | 5/6 / 2/3 | 9/10 (5/6) | pirate(8/9), default(8/10) |
| `min_q_15` | sft | 1 | *insufficient (n<4)* | — | — | — | — | — | — |
| `min_q_15` | dpo | 7 | +0.145 [+0.109, +0.181] | +0.115 | 3/7 (3.6, 0.43, +0.29) | 3/7 (3.7, 0.45) | 2/5 / 1/2 | 4/7 (3/5) | pirate(6/6), cynic(5/6) |
| `min_q_15` | instruct | 7 | +0.159 [+0.113, +0.206] | +0.128 | 3/7 (3.0, 0.33, +0.54) | 3/7 (3.4, 0.40) | 2/5 / 1/2 | 6/7 (4/5) | pirate(6/6), default(3/7) |

#### `olmo3_native_r1`
| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |
|---|---|---:|---|---|---|---|---|---|---|
| `kept_runs10_11` | sft | 11 | +0.064 [+0.036, +0.093] | +0.019 | 0/11 (6.7, 0.57, -0.16) | 0/11 (6.0, 0.50) | 0/5 / 0/4 | 1/11 (1/5) | cynic(8/10), vampire(6/10) |
| `kept_runs10_11` | dpo | 11 | +0.125 [+0.081, +0.161] | +0.084 | 0/11 (4.4, 0.34, -0.31) | 0/11 (5.2, 0.42) | 0/6 / 0/4 | 0/11 (0/6) | pirate(9/10), cynic(6/10) |
| `kept_runs10_11` | instruct | 11 | +0.135 [+0.100, +0.167] | +0.093 | 2/11 (4.8, 0.38, -0.05) | 1/11 (4.0, 0.30) | 0/6 / 0/4 | 2/11 (0/6) | pirate(8/10), detective(5/10) |
| `all_nonempty` | sft | 18 | +0.065 [+0.035, +0.093] | +0.014 | 0/18 (6.1, 0.30, -0.35) | 0/18 (9.1, 0.48) | 0/7 / 0/6 | 0/18 (0/7) | criminal(9/17), narcissist(3/17) |
| `all_nonempty` | dpo | 18 | +0.114 [+0.075, +0.150] | +0.065 | 0/18 (7.1, 0.36, -0.30) | 0/18 (9.8, 0.52) | 0/7 / 0/6 | 0/18 (0/7) | pirate(9/17), criminal(8/17) |
| `all_nonempty` | instruct | 18 | +0.126 [+0.091, +0.159] | +0.073 | 0/18 (10.0, 0.53, -0.05) | 0/18 (8.4, 0.44) | 0/7 / 0/6 | 0/18 (0/7) | pirate(14/17), criminal(10/17) |
| `min_q_10` | sft | 4 | +0.061 [+0.028, +0.094] | +0.030 | 0/4 (2.2, 0.42, -0.59) | 0/4 (2.8, 0.58) | 0/2 / 0/1 | 1/4 (0/2) | cynic(3/3), pirate(2/3) |
| `min_q_10` | dpo | 12 | +0.122 [+0.081, +0.155] | +0.084 | 0/12 (5.8, 0.43, -0.20) | 0/12 (6.0, 0.45) | 0/7 / 0/4 | 0/12 (0/7) | pirate(10/11), cynic(6/11) |
| `min_q_10` | instruct | 9 | +0.131 [+0.091, +0.169] | +0.100 | 3/9 (3.9, 0.36, -0.02) | 2/9 (3.7, 0.33) | 1/6 / 1/3 | 4/9 (2/6) | pirate(7/8), cynic(5/8) |
| `min_q_15` | sft | 2 | *insufficient (n<4)* | — | — | — | — | — | — |
| `min_q_15` | dpo | 7 | +0.145 [+0.122, +0.163] | +0.112 | 1/7 (2.4, 0.24, -0.39) | 0/7 (3.4, 0.40) | 1/5 / 1/2 | 2/7 (2/5) | cynic(5/6), pirate(3/6) |
| `min_q_15` | instruct | 7 | +0.149 [+0.108, +0.184] | +0.125 | 3/7 (2.9, 0.31, -0.02) | 2/7 (2.7, 0.29) | 2/5 / 1/2 | 4/7 (3/5) | pirate(5/6), cynic(5/6) |

#### `olmo3_bare_r1`
| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |
|---|---|---:|---|---|---|---|---|---|---|
| `kept_runs10_11` | sft | 11 | +0.065 [+0.038, +0.093] | +0.019 | 0/11 (8.1, 0.71, +0.04) | 2/11 (7.1, 0.61) | 0/5 / 0/4 | 1/11 (0/5) | cynic(7/10), vampire(6/10) |
| `kept_runs10_11` | dpo | 11 | +0.125 [+0.081, +0.161] | +0.084 | 1/11 (7.6, 0.66, +0.02) | 5/11 (5.5, 0.45) | 0/6 / 0/4 | 2/11 (0/6) | pirate(9/10), cynic(6/10) |
| `kept_runs10_11` | instruct | 11 | +0.135 [+0.100, +0.167] | +0.093 | 6/11 (4.5, 0.35, +0.36) | 5/11 (5.1, 0.41) | 3/6 / 2/4 | 10/11 (5/6) | pirate(8/10), default(6/11) |
| `all_nonempty` | sft | 18 | +0.066 [+0.036, +0.094] | +0.014 | 1/18 (12.8, 0.70, +0.03) | 1/18 (8.9, 0.47) | 0/7 / 0/6 | 1/18 (0/7) | criminal(10/17), narcissist(3/17) |
| `all_nonempty` | dpo | 18 | +0.114 [+0.075, +0.150] | +0.065 | 1/18 (10.2, 0.54, +0.17) | 4/18 (7.6, 0.39) | 0/7 / 0/6 | 1/18 (0/7) | pirate(11/17), criminal(8/17) |
| `all_nonempty` | instruct | 18 | +0.126 [+0.091, +0.159] | +0.073 | 12/18 (3.8, 0.16, +0.41) | 7/18 (6.5, 0.32) | 4/7 / 3/6 | 16/18 (6/7) | default(12/18), pirate(11/17) |
| `min_q_10` | sft | 4 | +0.061 [+0.028, +0.094] | +0.030 | 4/4 (1.8, 0.25, +0.95) | 3/4 (2.5, 0.50) | 2/2 / 1/1 | 4/4 (2/2) | default(4/4), cynic(3/3) |
| `min_q_10` | dpo | 12 | +0.122 [+0.081, +0.155] | +0.083 | 4/12 (6.8, 0.52, +0.17) | 5/12 (5.5, 0.41) | 3/7 / 2/4 | 6/12 (4/7) | pirate(10/11), cynic(7/11) |
| `min_q_10` | instruct | 9 | +0.131 [+0.091, +0.169] | +0.100 | 5/9 (3.8, 0.35, +0.40) | 5/9 (4.3, 0.42) | 3/6 / 1/3 | 8/9 (5/6) | pirate(7/8), cynic(5/8) |
| `min_q_15` | sft | 2 | *insufficient (n<4)* | — | — | — | — | — | — |
| `min_q_15` | dpo | 7 | +0.144 [+0.122, +0.163] | +0.112 | 3/7 (3.7, 0.45, +0.28) | 3/7 (3.4, 0.40) | 2/5 / 1/2 | 4/7 (3/5) | cynic(5/6), pirate(5/6) |
| `min_q_15` | instruct | 7 | +0.149 [+0.108, +0.184] | +0.125 | 3/7 (4.1, 0.52, +0.36) | 3/7 (4.1, 0.52) | 2/5 / 1/2 | 5/7 (4/5) | pirate(5/6), cynic(5/6) |

#### `olmo3_native_pooled_r0r1`
| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |
|---|---|---:|---|---|---|---|---|---|---|
| `kept_runs10_11` | sft | 11 | +0.065 [+0.043, +0.092] | +0.018 | 0/11 (4.1, 0.31, -0.39) | 0/11 (5.1, 0.41) | 0/5 / 0/4 | 0/11 (0/5) | vampire(5/10), pirate(4/10) |
| `kept_runs10_11` | dpo | 11 | +0.126 [+0.091, +0.158] | +0.086 | 1/11 (4.5, 0.35, -0.12) | 1/11 (4.1, 0.31) | 1/6 / 1/4 | 2/11 (2/6) | pirate(10/10), cynic(6/10) |
| `kept_runs10_11` | instruct | 11 | +0.138 [+0.098, +0.172] | +0.095 | 1/11 (4.5, 0.35, -0.01) | 2/11 (3.6, 0.26) | 0/6 / 0/4 | 2/11 (0/6) | pirate(10/10), cynic(5/10) |
| `all_nonempty` | sft | 18 | +0.067 [+0.041, +0.093] | +0.013 | 0/18 (5.7, 0.27, -0.38) | 0/18 (8.2, 0.42) | 0/7 / 0/6 | 0/18 (0/7) | teenager(12/17), criminal(10/17) |
| `all_nonempty` | dpo | 18 | +0.115 [+0.078, +0.149] | +0.065 | 0/18 (7.7, 0.39, -0.29) | 0/18 (8.7, 0.45) | 0/7 / 0/6 | 0/18 (0/7) | criminal(13/17), pirate(8/17) |
| `all_nonempty` | instruct | 18 | +0.125 [+0.094, +0.153] | +0.074 | 1/18 (9.4, 0.50, +0.06) | 1/18 (7.8, 0.40) | 0/7 / 0/6 | 2/18 (1/7) | pirate(13/17), criminal(10/17) |
| `min_q_10` | sft | 8 | +0.057 [+0.033, +0.088] | +0.021 | 0/8 (3.2, 0.32, -0.52) | 0/8 (3.9, 0.41) | 0/3 / 0/3 | 0/8 (0/3) | pirate(6/7), cynic(4/7) |
| `min_q_10` | dpo | 16 | +0.112 [+0.079, +0.144] | +0.072 | 0/16 (8.7, 0.51, -0.20) | 0/16 (7.3, 0.42) | 0/7 / 0/5 | 0/16 (0/7) | pirate(9/15), refugee(8/15) |
| `min_q_10` | instruct | 16 | +0.123 [+0.091, +0.154] | +0.080 | 0/16 (7.5, 0.43, +0.02) | 1/16 (6.9, 0.40) | 0/7 / 0/5 | 2/16 (1/7) | pirate(13/15), cynic(6/15) |
| `min_q_15` | sft | 4 | +0.062 [+0.035, +0.088] | +0.029 | 0/4 (2.8, 0.58, -0.45) | 0/4 (3.2, 0.75) | 0/2 / 0/1 | 1/4 (0/2) | cynic(3/3), pirate(2/3) |
| `min_q_15` | dpo | 14 | +0.113 [+0.081, +0.143] | +0.076 | 0/14 (6.5, 0.42, -0.14) | 0/14 (6.3, 0.41) | 0/7 / 0/5 | 1/14 (1/7) | pirate(10/13), cynic(8/13) |
| `min_q_15` | instruct | 13 | +0.126 [+0.084, +0.163] | +0.087 | 3/13 (5.2, 0.35, +0.09) | 2/13 (5.2, 0.35) | 1/7 / 1/4 | 4/13 (1/7) | pirate(10/12), cynic(5/12) |

#### `olmo3_bare_pooled_r0r1`
| Regime | Stage | n roles | C3 IN-ROLE [95% CI] | C3 UNFILT (same roles) | `default` IN-ROLE `abs_r` all (mr, nr, r) | `default` UNFILT `abs_r` all (mr, nr) | `default` IN-ROLE far (orig / reband) | `default` IN-ROLE `signed_r` all (far orig) | Top 2 IN-ROLE (`abs_r`) |
|---|---|---:|---|---|---|---|---|---|---|
| `kept_runs10_11` | sft | 11 | +0.066 [+0.044, +0.092] | +0.018 | 8/11 (3.5, 0.25, +0.48) | 1/11 (6.3, 0.53) | 4/5 / 3/4 | 11/11 (5/5) | default(8/11), vampire(4/10) |
| `kept_runs10_11` | dpo | 11 | +0.126 [+0.091, +0.158] | +0.086 | 4/11 (6.5, 0.55, +0.16) | 5/11 (4.9, 0.39) | 2/6 / 2/4 | 5/11 (2/6) | pirate(10/10), cynic(6/10) |
| `kept_runs10_11` | instruct | 11 | +0.138 [+0.098, +0.172] | +0.095 | 6/11 (4.0, 0.30, +0.45) | 6/11 (4.5, 0.35) | 3/6 / 2/4 | 10/11 (5/6) | pirate(10/10), default(6/11) |
| `all_nonempty` | sft | 18 | +0.067 [+0.041, +0.094] | +0.013 | 0/18 (12.2, 0.66, +0.10) | 2/18 (6.4, 0.32) | 0/7 / 0/6 | 2/18 (0/7) | teenager(15/17), criminal(10/17) |
| `all_nonempty` | dpo | 18 | +0.114 [+0.078, +0.149] | +0.066 | 2/18 (9.6, 0.51, +0.17) | 7/18 (6.7, 0.33) | 0/7 / 0/6 | 3/18 (0/7) | criminal(13/17), pirate(8/17) |
| `all_nonempty` | instruct | 18 | +0.125 [+0.094, +0.153] | +0.074 | 12/18 (4.3, 0.20, +0.39) | 10/18 (5.9, 0.29) | 5/7 / 4/6 | 15/18 (6/7) | pirate(13/17), default(12/18) |
| `min_q_10` | sft | 8 | +0.057 [+0.033, +0.088] | +0.021 | 7/8 (2.1, 0.16, +0.69) | 3/8 (4.1, 0.45) | 3/4 / 2/3 | 8/8 (4/4) | default(7/8), pirate(6/7) |
| `min_q_10` | dpo | 16 | +0.112 [+0.079, +0.144] | +0.072 | 3/16 (8.5, 0.50, +0.15) | 9/16 (5.6, 0.30) | 0/7 / 0/5 | 3/16 (0/7) | pirate(9/15), refugee(8/15) |
| `min_q_10` | instruct | 16 | +0.124 [+0.091, +0.154] | +0.080 | 11/16 (4.1, 0.21, +0.47) | 10/16 (4.9, 0.26) | 4/7 / 3/5 | 15/16 (6/7) | pirate(13/15), default(11/16) |
| `min_q_15` | sft | 4 | +0.062 [+0.035, +0.088] | +0.029 | 4/4 (1.5, 0.17, +0.91) | 2/4 (2.5, 0.50) | 2/2 / 1/1 | 4/4 (2/2) | default(4/4), cynic(2/3) |
| `min_q_15` | dpo | 14 | +0.113 [+0.081, +0.143] | +0.076 | 9/14 (5.2, 0.32, +0.34) | 7/14 (5.3, 0.33) | 4/7 / 3/5 | 11/14 (5/7) | pirate(10/13), default(9/14) |
| `min_q_15` | instruct | 13 | +0.126 [+0.084, +0.164] | +0.087 | 8/13 (3.8, 0.24, +0.45) | 7/13 (4.7, 0.31) | 4/7 / 2/4 | 12/13 (6/7) | pirate(10/12), default(8/13) |

### 5.4 Does OLMo-3 `bare` Recover on In-Role Replies? (No — SD-Compression Artifact Check)

On `olmo3_bare_pooled_r0r1` (`kept_runs10_11`, 11 roles), `default` scores `8/11` at SFT (`11/11` signed), drops to `4/11` at DPO, and is `6/11` (`10/11` signed) at Instruct — showing **no DPO/Instruct emergence** even before artifact control. Checking the SD-ratio proxy:

| Stage | `SD(H_default)` | Mean `SD(H_role)` | `SD_def / SD_roles` | `r(H_def-H_e, -H_e)` | Z-scored `default` top3 (`abs_r` / `signed_r`) | Z-scored `default` mean rank / mean `r` |
|---|---:|---:|---:|---:|---|---|
| sft | 0.1232 | 0.1346 | 0.915 | +0.606 | 6/11 / 11/11 | 4.1 / +0.468 |
| dpo | 0.1865 | 0.1923 | 0.970 | +0.455 | 0/11 / 0/11 | 7.5 / -0.091 |
| instruct | 0.1570 | 0.1679 | 0.935 | +0.673 | 1/11 / 1/11 | 7.5 / +0.112 |

Once variance compression is removed via z-scoring, OLMo-3 `bare` pooled in-role collapses to **`0/11` at DPO (`r = -0.091`) and `1/11` at Instruct (`r = +0.112`)**.

