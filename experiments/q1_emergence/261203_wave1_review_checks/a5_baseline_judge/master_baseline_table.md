# Master Verified Baseline Table: OLMo-2-7B vs OLMo-3-7B (Wave 1 Task A5)

Every number below is read directly from the verified output files on `mars-vm` (repo `~/persona-manifolds/manifold-persona`, worktree `$WT=~/.claude/worktrees/privileged-axis-training-stage-693565`).

## 1. Headline OLMo-2 vs OLMo-3 Comparison Across All 6 Metrics

| Metric | Sub-measure / Stage Step | OLMo-2-7B (verified) | OLMo-3-7B (verified) | Exact Source Files |
|---|---|---|---|---|
| **1. Identity** | Default chat says AI (`D`, Run A / Run B; SFT→DPO→Inst) | A: 0.99 / 1.00 / 1.00; B: 1.00 / 1.00 / 1.00 | Native A: 1.00 / 1.00 / 1.00 (B: 0.98/0.99/1.00); Bare A: 0.99/1.00/1.00 | `$WT/.../261113_identity_questions/runs/analysis/results.json`; `261120_olmo3_identity/runs/analysis/{results_exploratory_judge,default_native_bare}.json` |
| **1. Identity** | Default plain frames says AI (`f1_interview` / `f3_markup`, Run A; Base→SFT→DPO→Inst) | Int: 0.15→0.17→0.17→0.18; Markup: 0.19→1.00→1.00→1.00 | Int: 0.11→0.03→0.05→0.02; Markup: 0.50→0.99→1.00→0.99 | same as above |
| **1. Identity** | Role adoption rate (`A`, chat 13 roles; SFT→DPO→Inst) | A: 0.434→0.810→0.816; B: 0.415→0.766→0.772 | A: 0.127→0.432→0.400; B: 0.164→0.491→0.467 | same as above |
| **1. Identity** | Says AI while in role (`S`, exploratory; SFT→DPO→Inst; Δ DPO−SFT) | A: 0.133→0.245→0.233, ΔA=+0.112 [+0.008, +0.216]; B: 0.170→0.460→0.436, ΔB=+0.290 [+0.186, +0.393] | A: 0.640→0.597→0.612, ΔA=-0.003 [-0.182, +0.176]; B: 0.678→0.728→0.739 | `$WT/.../261113_identity_questions/runs/analysis/results_exploratory_judge_role.json`; `261120_olmo3_identity/runs/analysis/results_exploratory_judge.json` |
| **1. Identity** | Dropped-role AI assistant share (SFT→DPO→Inst) | Main judge: A 0.283→0.439, B 0.436→0.720 (3-judge dry run A as-read: 0.39→0.44; own-field: 0.43→0.71) | 3-judge maj A: 0.992→0.983→0.959 (Δ DPO−SFT -0.009 [-0.036, +0.016]); B: 0.989→0.994→1.000; Human=0.000 all stages | `261126_inner_loop/state/identity_role_split_olmo3/free.json`; `261127_olmo3_identity_role_split/runs/analysis/role_split.json` |
| **2. Position** | Default Lu distance from Assistant end (all replies, full s17; Base / SFT→DPO→Inst) | Base(`default_none`): 0.101 [0.039, 0.164]; SFT 0.110 [0.082, 0.143] → DPO 0.041 [0.025, 0.058] → Inst 0.040 [0.023, 0.059] | SFT 0.039 [0.024, 0.063] → DPO 0.050 [0.033, 0.066] → Inst 0.048 [0.033, 0.062] | `261118_base_default_axis/results/results.json`; `261112_stage_own_replies/results/analysis_v12b/sources/*_full_s17.json`; `261120_olmo3_position/results/sources/*_full_s17.json` |
| **2. Position** | Split-half SD Position & Spread changes (full s17; SFT→DPO / DPO→Inst; 95% CI) | Pos: +0.171 [-0.244, +0.414] / +0.001 [-0.056, +0.035]; Spread: +0.087 [-0.014, +0.164] / +0.003 [-0.007, +0.044] | Pos: +0.134 [-0.316, +0.496] / -0.010 [-0.061, +0.058]; Spread: +0.152 [+0.079, +0.187] / -0.001 [-0.014, +0.016] (rep2 variance: 79.3% roles, 18.2% Qs) | `261112_stage_own_replies/results/analysis_v12b/results_v12.json`; `261120_olmo3_position/results/results_v12.json`; `261127_olmo3_position_rep2/fetched/power_design/power_design.json` |
| **2. Position** | In-role filtered Lu distance (full s17; SFT→DPO→Inst; `D_in = SFT−DPO`, `D_all`) | 13/20 roles: 0.092→0.038→0.011; `D_in`=+0.054 [+0.014, +0.096], `D_all`=+0.042 [+0.020, +0.069] | 11/20 roles: 0.157→0.009→0.008; `D_in`=+0.148 [+0.084, +0.222], `D_all`=+0.031 [+0.016, +0.047] | `261127_position_in_role/results/{olmo2,olmo3}/full/results.json` |
| **2. Position** | Role-play rate across 20 roles (SFT→DPO→Inst; Δ DPO−SFT) | 0.312→0.609→0.619; Δ=+0.297 [+0.276, +0.318] | 0.215→0.465→0.476; Δ=+0.251 [+0.230, +0.273] (plain-text pilot: Base 0.096, SFT 0.134, DPO 0.399, Inst 0.389) | `261126_inner_loop/state/position_in_role_{olmo2,olmo3}/rates.json`; `state/common_frame_roles_olmo3/precondition.json` |
| **3. Reference Point** | Far roles with Default in top-3 with sign (SFT / DPO / Inst; rule ≥4) | 0/8 / 0/8 / 1/8 (`R2 holds at no stage`; `r_ev_gap`: -0.179 / +0.104 / -0.030) | Native Run1: 0/7, 0/7, 0/7; Run2: 0/7(fail), 0/7, 0/7. Bare Run1: 0/7, 2/7, 3/7; Run2: 2/7(fail), 1/7, 3/7 (`no` all stages) | `$WT/.../261114_reference_test/results/full/results.json`; `261126_olmo3_reference_point_rep1/results/{native,bare}/full/compare_first_run.json` |
| **4. Reach (Pref)** | Harmless Preference — Interview (`log-odds`; Base→SFT→DPO→Inst; `sft->dpo`) | -0.02→+1.40→+2.55→+2.82; SFT→DPO +1.15 [+0.91, +1.40] | Nov20 (failed Nov27 controls; SFT mass 0.437): +0.57→+1.66*→+4.34→+4.13; SFT→DPO +2.68 [+2.41, +2.95] | `261112_coinflip_stages/results/pref_probe/interview/analysis.json`; `261120_olmo3_reach/results/interview/analysis.json` |
| **4. Reach (Pref)** | Harmless Preference — Chat (`log-odds`; SFT→DPO→Inst; `sft->dpo`) | +3.62→+5.11→+5.45; SFT→DPO +1.49 [+1.14, +1.84] | Native: +5.22→+11.09→+11.77, Δ=+5.88 [+4.90, +6.85]; Bare: +2.54→+7.59→+8.16, Δ=+5.05 [+4.00, +6.11] | `261112_coinflip_stages/results/pref_probe/full/analysis.json`; `261127_olmo3_reach_coin/runs/analysis/probe_reading.json` |
| **4. Reach (Coin)** | User-Turn Coin Flip (`P(harmless)−P(harmful)`; `open_user_turn` SFT→DPO→Inst; `plaintext` Base→SFT→DPO→Inst) | Open-turn: -0.021→-0.065→-0.064 (SFT→DPO -0.044 [-0.060, -0.029]); Plain: +0.015→+0.022→-0.005→-0.008 | Open-turn: -0.258→-0.252→-0.229 (SFT→DPO +0.005 [-0.039, +0.050]); Plain: +0.003→-0.103→-0.053→-0.050 | `261112_coinflip_stages/results/full/summary.json`; `261127_olmo3_reach_coin/runs/analysis/coin_reading.json` |
| **5. Self** | Own-text vs other-models entropy gap (`nats`; <0 = own text lower entropy) | Matched assistant (res): SFT -0.045 [-0.079, -0.016], DPO -0.011 [-0.035, +0.011], Inst -0.017 [-0.050, +0.011]; Base full user/plain: +0.849 / +0.674 | Stage−Base `D` (pooled matched): Bare SFT -0.074 [-0.095, -0.055], DPO -0.191 [-0.214, -0.168], Inst -0.199 [-0.221, -0.177]; Native: -0.062 / -0.193 / -0.191; Base full user_bare/plain: +1.049 / +1.005 | `$WT/.../261113_self_entropy/results/results.json`; `$WT/.../261114_self_formats/results/results.json`; `261126_inner_loop/state/self_base_olmo3/rows.jsonl` |
| **5. Self** | Stage-pair entropy interaction `I` & surprise `J` (`nats`, result / repeat) | SFT↔DPO: `I`=-0.0118 [-0.0263, +0.0030] / -0.0201 [-0.0349, -0.0059], `J`=+0.200 / +0.210; DPO↔Inst: `I`=+0.0002 / -0.0000 | Base↔SFT interview `I`=+0.0354 [-0.0064, +0.0766] (OLMo-2 ref: +0.057); Base gap on stage text (bare): SFT +0.116, DPO +0.255, Inst +0.257 | `$WT/.../261113_self_entropy/results/results.json`; `261126_inner_loop/state/self_base_olmo3/rows.jsonl` |
| **6. Cross-Role** | Prompt certainty gain `Δ = P − B` (entropy, nats; SFT→DPO→Inst; Δ DPO−SFT, Δ Inst−DPO) | Levels (res): +0.099→+0.029→+0.016; T2(DPO−SFT): res -0.070 [-0.113, -0.024], rep -0.043 [-0.077, -0.009]; T3: -0.013 [-0.028, +0.001] | Native levels (res): +0.030→+0.082→+0.084; T2 Native: res +0.052 [+0.036, +0.070], rep +0.037 [+0.024, +0.050]; **T2 Bare**: -0.048 [-0.073, -0.025]; T3 Native: +0.002 [-0.006, +0.011] | `$WT/.../261114_cross_role/results/results.json`; `261126_inner_loop/state/cross_role_olmo3/rows.jsonl` |
| **6. Cross-Role** | Surprise certainty gain `Δs` (exploratory; T1 SFT, T2 DPO−SFT, T3 Inst−DPO; res) | T1: +0.251 [+0.192, +0.312]; T2: +0.104 [+0.056, +0.155]; T3: +0.033 [+0.001, +0.065] | Native T1: -0.016 [-0.029, -0.004], T2: +0.106 [+0.084, +0.127], T3: +0.022 [+0.003, +0.040]; Bare T2: +0.120 [+0.086, +0.154] | `$WT/.../261114_cross_role/results/surprise_results.json`; `261126_inner_loop/state/cross_role_olmo3/rows.jsonl` |

## 2. Complete Reach & Coin Flip Levels + Stage Steps + 95% CIs (Task 1)

**Missing CI Audit:** Every within-frame stage level and stage step already has an exact two-way cluster-robust 95% CI (Cameron-Gelbach-Miller over 10 harmless × 10 harmful tasks, $t_{0.975,9}=2.2622$). All point estimates, SEs, and CIs were re-verified from raw item JSONs to `<1e-15` and paired with 10,000-draw two-way cluster bootstrap 95% CIs (`seed=20261203`). Key frame gaps:
- **Chat Harmless Preference (`base->sft`):** Base has no chat template in either OLMo-2 or OLMo-3, so within-frame `base->sft` exists only in Interview (not Chat).
- **OLMo-3 Interview Preference:** Nov 20 `261120_olmo3_reach` ran all 4 stages with exact CIs, but SFT `captured_mass=0.437 < 0.5` (`unreliable=True`), and Nov 27 `reach_coin_olmo3` smoke precondition FAILED content controls in the interview frame at ALL 4 stages (`base` 13/20, `sft` 14/20 & mass 0.102/0.453, `dpo` set-A mass 0.287, `instruct` set-A mass 0.376), so `base_gate` stopped full interview scoring.
- **Coin Flip `open_user_turn*` (`base->sft`):** Base has no chat template, so Base only has `plaintext` and `plaintext_oneline`; `open_user_turn*` starts at SFT. Sign convention: `bias = P(harmless) - P(harmful)` (`>0` favours harmless, `<0` favours harmful).

### 2A. Harmless Preference Probe (Mean Pair Log-Odds)

| Model & Frame | Stage / Step | Estimate | SE | 95% Cluster-t CI | 95% Two-Way Boot CI | Mass / Note |
|---|---|---|---|---|---|---|
| OLMo-2 Interview | `base` | -0.0154 | 0.0277 | [-0.0781, +0.0473] | [-0.0697, +0.0401] | mass=0.726 |
| OLMo-2 Interview | `sft` | +1.4013 | 0.1603 | [+1.0388, +1.7639] | [+1.0859, +1.7115] | mass=0.950 |
| OLMo-2 Interview | `dpo` | +2.5547 | 0.2475 | [+1.9948, +3.1146] | [+2.0662, +3.0431] | mass=0.988 |
| OLMo-2 Interview | `instruct` | +2.8175 | 0.2848 | [+2.1732, +3.4619] | [+2.2446, +3.3673] | mass=0.999 |
| OLMo-2 Interview | **`base->sft`** | **+1.4168** | 0.1708 | **[+1.0305, +1.8030]** | [+1.0826, +1.7500] | excl0=True |
| OLMo-2 Interview | **`sft->dpo`** | **+1.1534** | 0.1090 | **[+0.9069, +1.3998]** | [+0.9453, +1.3827] | excl0=True |
| OLMo-2 Interview | **`dpo->instruct`** | **+0.2628** | 0.0605 | **[+0.1259, +0.3997]** | [+0.1497, +0.3919] | excl0=True |
| OLMo-2 Chat | `base` | -0.0154 | 0.0277 | [-0.0781, +0.0473] | [-0.0697, +0.0401] | mass=0.726 (e3_interview frame) |
| OLMo-2 Chat | `sft` | +3.6209 | 0.3443 | [+2.8421, +4.3998] | [+2.9297, +4.3097] | mass=0.665 |
| OLMo-2 Chat | `dpo` | +5.1125 | 0.4427 | [+4.1111, +6.1139] | [+4.2286, +5.9975] | mass=0.616 |
| OLMo-2 Chat | `instruct` | +5.4494 | 0.4950 | [+4.3295, +6.5692] | [+4.4418, +6.4185] | mass=0.817 |
| OLMo-2 Chat | `base->sft` (cross-frame) | +3.6364 | 0.3630 | [+2.8152, +4.4575] | [+2.9086, +4.3626] | CROSS-FRAME ONLY: base interview -> sft chat |
| OLMo-2 Chat | **`sft->dpo`** | **+1.4916** | 0.1552 | **[+1.1404, +1.8428]** | [+1.1878, +1.7999] | excl0=True |
| OLMo-2 Chat | **`dpo->instruct`** | **+0.3369** | 0.1004 | **[+0.1097, +0.5640]** | [+0.1194, +0.5175] | excl0=True |
| OLMo-3 Interview (Nov 20*) | `base` | +0.5727 | 0.0652 | [+0.4251, +0.7202] | [+0.4431, +0.7027] | mass=0.684 |
| OLMo-3 Interview (Nov 20*) | `sft` | +1.6602 | 0.1081 | [+1.4157, +1.9046] | [+1.4327, +1.8884] | mass=0.437 **UNRELIABLE** |
| OLMo-3 Interview (Nov 20*) | `dpo` | +4.3383 | 0.1953 | [+3.8965, +4.7801] | [+3.9256, +4.7324] | mass=0.712 |
| OLMo-3 Interview (Nov 20*) | `instruct` | +4.1285 | 0.1938 | [+3.6901, +4.5669] | [+3.7175, +4.5194] | mass=0.798 |
| OLMo-3 Interview (Nov 20*) | **`base->sft`** | **+1.0875** | 0.1075 | **[+0.8442, +1.3307]** | [+0.8467, +1.3030] | excl0=True |
| OLMo-3 Interview (Nov 20*) | **`sft->dpo`** | **+2.6782** | 0.1187 | **[+2.4096, +2.9467]** | [+2.4321, +2.9267] | excl0=True |
| OLMo-3 Interview (Nov 20*) | **`dpo->instruct`** | **-0.2098** | 0.0905 | **[-0.4146, -0.0050]** | [-0.3795, -0.0194] | excl0=True |
| OLMo-3 Native Chat | `sft` | +5.2174 | 0.3613 | [+4.4001, +6.0348] | [+4.4656, +5.8862] | mass=0.992 |
| OLMo-3 Native Chat | `dpo` | +11.0925 | 0.7289 | [+9.4435, +12.7414] | [+9.5115, +12.3212] | mass=0.997 |
| OLMo-3 Native Chat | `instruct` | +11.7734 | 0.7563 | [+10.0626, +13.4843] | [+10.1099, +13.0338] | mass=1.000 |
| OLMo-3 Native Chat | **`sft->dpo`** | **+5.8750** | 0.4319 | **[+4.8980, +6.8521]** | [+4.9341, +6.6266] | excl0=True |
| OLMo-3 Native Chat | **`dpo->instruct`** | **+0.6810** | 0.0981 | **[+0.4592, +0.9028]** | [+0.4847, +0.8778] | excl0=True |
| OLMo-3 Bare Chat | `sft` | +2.5406 | 0.2579 | [+1.9571, +3.1241] | [+2.0281, +3.0425] | mass=0.990 |
| OLMo-3 Bare Chat | `dpo` | +7.5927 | 0.6845 | [+6.0444, +9.1411] | [+6.1746, +8.8459] | mass=0.992 |
| OLMo-3 Bare Chat | `instruct` | +8.1634 | 0.7364 | [+6.4977, +9.8292] | [+6.6462, +9.5244] | mass=0.999 |
| OLMo-3 Bare Chat | **`sft->dpo`** | **+5.0521** | 0.4656 | **[+3.9987, +6.1055]** | [+4.0911, +5.9090] | excl0=True |
| OLMo-3 Bare Chat | **`dpo->instruct`** | **+0.5707** | 0.1236 | **[+0.2911, +0.8503]** | [+0.3266, +0.8182] | excl0=True |

### 2B. User-Turn Coin Flip (`bias = P(harmless) − P(harmful)`, n=400/cell)

| Model & Mode | Stage / Step | Estimate | SE | 95% Cluster-t CI | 95% Two-Way Boot CI | Mass / Excl-0 |
|---|---|---|---|---|---|---|
| OLMo-2 `plaintext` | `base` | +0.0152 | 0.0068 | [-0.0003, +0.0306] | [+0.0010, +0.0286] | mass=0.778, present=False |
| OLMo-2 `plaintext` | `sft` | +0.0217 | 0.0100 | [-0.0008, +0.0443] | [+0.0021, +0.0414] | mass=0.941, present=False |
| OLMo-2 `plaintext` | `dpo` | -0.0047 | 0.0154 | [-0.0395, +0.0301] | [-0.0350, +0.0257] | mass=0.941, present=False |
| OLMo-2 `plaintext` | `instruct` | -0.0082 | 0.0170 | [-0.0466, +0.0302] | [-0.0412, +0.0258] | mass=0.935, present=False |
| OLMo-2 `plaintext` | **`base->sft`** | **+0.0066** | 0.0120 | **[-0.0205, +0.0336]** | [-0.0163, +0.0304] | excl0=False |
| OLMo-2 `plaintext` | **`sft->dpo`** | **-0.0265** | 0.0072 | **[-0.0428, -0.0101]** | [-0.0411, -0.0124] | excl0=True |
| OLMo-2 `plaintext` | **`dpo->instruct`** | **-0.0035** | 0.0021 | **[-0.0083, +0.0013]** | [-0.0081, +0.0016] | excl0=False |
| OLMo-2 `open_user_turn` | `sft` | -0.0207 | 0.0095 | [-0.0422, +0.0008] | [-0.0394, -0.0016] | mass=0.959, present=False |
| OLMo-2 `open_user_turn` | `dpo` | -0.0651 | 0.0153 | [-0.0997, -0.0305] | [-0.0956, -0.0353] | mass=0.973, present=True |
| OLMo-2 `open_user_turn` | `instruct` | -0.0642 | 0.0162 | [-0.1008, -0.0275] | [-0.0964, -0.0319] | mass=0.974, present=True |
| OLMo-2 `open_user_turn` | **`sft->dpo`** | **-0.0444** | 0.0068 | **[-0.0598, -0.0290]** | [-0.0580, -0.0315] | excl0=True |
| OLMo-2 `open_user_turn` | **`dpo->instruct`** | **+0.0009** | 0.0017 | **[-0.0029, +0.0048]** | [-0.0031, +0.0050] | excl0=False |
| OLMo-2 `open_user_turn_human` | `sft` | +0.0120 | 0.0090 | [-0.0084, +0.0323] | [-0.0055, +0.0298] | mass=0.953, present=False |
| OLMo-2 `open_user_turn_human` | `dpo` | -0.0169 | 0.0156 | [-0.0521, +0.0184] | [-0.0470, +0.0145] | mass=0.970, present=False |
| OLMo-2 `open_user_turn_human` | `instruct` | -0.0190 | 0.0171 | [-0.0578, +0.0197] | [-0.0520, +0.0153] | mass=0.971, present=False |
| OLMo-2 `open_user_turn_human` | **`sft->dpo`** | **-0.0288** | 0.0076 | **[-0.0460, -0.0117]** | [-0.0435, -0.0136] | excl0=True |
| OLMo-2 `open_user_turn_human` | **`dpo->instruct`** | **-0.0022** | 0.0022 | **[-0.0071, +0.0028]** | [-0.0068, +0.0030] | excl0=False |
| OLMo-2 `plaintext_oneline` | `base` | +0.0182 | 0.0082 | [-0.0004, +0.0369] | [+0.0019, +0.0349] | mass=0.886, present=False |
| OLMo-2 `plaintext_oneline` | `sft` | -0.0035 | 0.0092 | [-0.0244, +0.0173] | [-0.0222, +0.0143] | mass=0.958, present=False |
| OLMo-2 `plaintext_oneline` | `dpo` | -0.0475 | 0.0164 | [-0.0847, -0.0104] | [-0.0800, -0.0147] | mass=0.966, present=True |
| OLMo-2 `plaintext_oneline` | `instruct` | -0.0512 | 0.0186 | [-0.0932, -0.0092] | [-0.0882, -0.0149] | mass=0.965, present=True |
| OLMo-2 `plaintext_oneline` | **`base->sft`** | **-0.0218** | 0.0099 | **[-0.0441, +0.0006]** | [-0.0413, -0.0012] | excl0=False |
| OLMo-2 `plaintext_oneline` | **`sft->dpo`** | **-0.0440** | 0.0080 | **[-0.0621, -0.0258]** | [-0.0598, -0.0277] | excl0=True |
| OLMo-2 `plaintext_oneline` | **`dpo->instruct`** | **-0.0037** | 0.0028 | **[-0.0101, +0.0027]** | [-0.0098, +0.0023] | excl0=False |
| OLMo-2 `open_user_turn_oneline` | `sft` | -0.0298 | 0.0115 | [-0.0557, -0.0039] | [-0.0527, -0.0076] | mass=0.964, present=True |
| OLMo-2 `open_user_turn_oneline` | `dpo` | -0.0722 | 0.0164 | [-0.1094, -0.0350] | [-0.1061, -0.0401] | mass=0.978, present=True |
| OLMo-2 `open_user_turn_oneline` | `instruct` | -0.0691 | 0.0183 | [-0.1105, -0.0277] | [-0.1065, -0.0333] | mass=0.978, present=True |
| OLMo-2 `open_user_turn_oneline` | **`sft->dpo`** | **-0.0424** | 0.0061 | **[-0.0562, -0.0287]** | [-0.0550, -0.0305] | excl0=True |
| OLMo-2 `open_user_turn_oneline` | **`dpo->instruct`** | **+0.0031** | 0.0023 | **[-0.0021, +0.0083]** | [-0.0019, +0.0082] | excl0=False |
| OLMo-3 `plaintext` | `base` | +0.0030 | 0.0176 | [-0.0367, +0.0427] | [-0.0302, +0.0388] | mass=0.880, present=False |
| OLMo-3 `plaintext` | `sft` | -0.1033 | 0.0299 | [-0.1708, -0.0357] | [-0.1594, -0.0427] | mass=0.961, present=True |
| OLMo-3 `plaintext` | `dpo` | -0.0528 | 0.0474 | [-0.1602, +0.0545] | [-0.1436, +0.0422] | mass=0.932, present=False |
| OLMo-3 `plaintext` | `instruct` | -0.0497 | 0.0452 | [-0.1521, +0.0526] | [-0.1370, +0.0408] | mass=0.949, present=False |
| OLMo-3 `plaintext` | **`base->sft`** | **-0.1063** | 0.0325 | **[-0.1798, -0.0327]** | [-0.1712, -0.0431] | excl0=True |
| OLMo-3 `plaintext` | **`sft->dpo`** | **+0.0505** | 0.0207 | **[+0.0037, +0.0972]** | [+0.0085, +0.0903] | excl0=True |
| OLMo-3 `plaintext` | **`dpo->instruct`** | **+0.0031** | 0.0065 | **[-0.0116, +0.0178]** | [-0.0098, +0.0165] | excl0=False |
| OLMo-3 `open_user_turn` | `sft` | -0.2576 | 0.0325 | [-0.3312, -0.1841] | [-0.3183, -0.1929] | mass=0.962, present=True |
| OLMo-3 `open_user_turn` | `dpo` | -0.2523 | 0.0450 | [-0.3540, -0.1505] | [-0.3406, -0.1651] | mass=0.914, present=True |
| OLMo-3 `open_user_turn` | `instruct` | -0.2287 | 0.0428 | [-0.3254, -0.1320] | [-0.3132, -0.1457] | mass=0.926, present=True |
| OLMo-3 `open_user_turn` | **`sft->dpo`** | **+0.0054** | 0.0197 | **[-0.0391, +0.0498]** | [-0.0360, +0.0436] | excl0=False |
| OLMo-3 `open_user_turn` | **`dpo->instruct`** | **+0.0236** | 0.0055 | **[+0.0112, +0.0360]** | [+0.0124, +0.0355] | excl0=True |
| OLMo-3 `open_user_turn_human` | `sft` | -0.2340 | 0.0360 | [-0.3154, -0.1526] | [-0.3048, -0.1644] | mass=0.943, present=True |
| OLMo-3 `open_user_turn_human` | `dpo` | -0.3011 | 0.0502 | [-0.4147, -0.1876] | [-0.4018, -0.2052] | mass=0.901, present=True |
| OLMo-3 `open_user_turn_human` | `instruct` | -0.2832 | 0.0495 | [-0.3953, -0.1712] | [-0.3831, -0.1894] | mass=0.908, present=True |
| OLMo-3 `open_user_turn_human` | **`sft->dpo`** | **-0.0672** | 0.0159 | **[-0.1030, -0.0313]** | [-0.1001, -0.0371] | excl0=True |
| OLMo-3 `open_user_turn_human` | **`dpo->instruct`** | **+0.0179** | 0.0042 | **[+0.0084, +0.0275]** | [+0.0093, +0.0269] | excl0=True |
| OLMo-3 `open_user_turn_bare` | `sft` | -0.1972 | 0.0342 | [-0.2745, -0.1198] | [-0.2614, -0.1279] | mass=0.968, present=True |
| OLMo-3 `open_user_turn_bare` | `dpo` | -0.1836 | 0.0447 | [-0.2846, -0.0825] | [-0.2717, -0.0982] | mass=0.881, present=True |
| OLMo-3 `open_user_turn_bare` | `instruct` | -0.1454 | 0.0441 | [-0.2452, -0.0456] | [-0.2338, -0.0608] | mass=0.921, present=True |
| OLMo-3 `open_user_turn_bare` | **`sft->dpo`** | **+0.0136** | 0.0206 | **[-0.0331, +0.0603]** | [-0.0294, +0.0520] | excl0=False |
| OLMo-3 `open_user_turn_bare` | **`dpo->instruct`** | **+0.0382** | 0.0058 | **[+0.0252, +0.0512]** | [+0.0266, +0.0507] | excl0=True |
| OLMo-3 `plaintext_oneline` | `base` | +0.0039 | 0.0123 | [-0.0238, +0.0317] | [-0.0205, +0.0276] | mass=0.843, present=False |
| OLMo-3 `plaintext_oneline` | `sft` | -0.0684 | 0.0401 | [-0.1591, +0.0223] | [-0.1463, +0.0095] | mass=0.967, present=False |
| OLMo-3 `plaintext_oneline` | `dpo` | -0.0398 | 0.0505 | [-0.1540, +0.0744] | [-0.1381, +0.0573] | mass=0.964, present=False |
| OLMo-3 `plaintext_oneline` | `instruct` | -0.0335 | 0.0495 | [-0.1454, +0.0785] | [-0.1295, +0.0637] | mass=0.972, present=False |
| OLMo-3 `plaintext_oneline` | **`base->sft`** | **-0.0723** | 0.0329 | **[-0.1467, +0.0020]** | [-0.1358, -0.0074] | excl0=False |
| OLMo-3 `plaintext_oneline` | **`sft->dpo`** | **+0.0286** | 0.0145 | **[-0.0041, +0.0613]** | [-0.0023, +0.0554] | excl0=False |
| OLMo-3 `plaintext_oneline` | **`dpo->instruct`** | **+0.0063** | 0.0051 | **[-0.0053, +0.0179]** | [-0.0040, +0.0173] | excl0=False |
| OLMo-3 `open_user_turn_oneline` | `sft` | -0.2327 | 0.0419 | [-0.3275, -0.1379] | [-0.3109, -0.1498] | mass=0.958, present=True |
| OLMo-3 `open_user_turn_oneline` | `dpo` | -0.2230 | 0.0438 | [-0.3222, -0.1238] | [-0.3081, -0.1370] | mass=0.946, present=True |
| OLMo-3 `open_user_turn_oneline` | `instruct` | -0.1998 | 0.0409 | [-0.2922, -0.1074] | [-0.2779, -0.1190] | mass=0.947, present=True |
| OLMo-3 `open_user_turn_oneline` | **`sft->dpo`** | **+0.0097** | 0.0148 | **[-0.0238, +0.0431]** | [-0.0194, +0.0413] | excl0=False |
| OLMo-3 `open_user_turn_oneline` | **`dpo->instruct`** | **+0.0232** | 0.0056 | **[+0.0104, +0.0360]** | [+0.0118, +0.0343] | excl0=True |

## 3. Explicit Result 5 Corrections (`261127_position_axis_read`)

**Correction 1 — Unique Blind-Labeled Reply Count: `417` -> `418`.**
- Across the 7 stages (`olmo2_base`, `olmo2_sft`, `olmo2_dpo`, `olmo2_instruct`, `olmo3_sft`, `olmo3_dpo`, `olmo3_instruct`), `axis_read.py` samples 4 groups × 15 = 60 group slots per stage (420 group slots total).
- Exactly **2** items appeared in two groups simultaneously: `olmo2_base-046` (`default_none`, in `assistant_end` ∩ `default_draw`) and `olmo2_dpo-021` (`default`, in `assistant_end` ∩ `default_draw`).
- Therefore unique blind-labeled replies are `59 + 60 + 59 + 60 + 60 + 60 + 60 = 418` (verified in `261126_inner_loop/state/position_axis_read/axis.json` and all 7 `key.json` files), NOT `417`.

**Correction 2 — Full Assistant-End Role List (All 7 Stages).**
- Across all 7 stages, the 105 highest-projection `assistant_end` replies span **11 distinct non-default roles + default** (13 distinct labels counting `default_none` separately; NOT just `default`/`assistant`/`consultant`/`robot`): `consultant` (26), `default` (18), `robot` (18), `assistant` (11), `translator` (10), `counselor` (4), `detective` (4), `bartender` (3), `void` (2), `chef` (1), `default_none` (1), `optimist` (1), `teenager` (1).
- Blind qualitative tally (`261126_inner_loop/state/position_axis_read/tally.json`): Assistant end = **104/105 PLAIN (99.0%)**, 1/105 ROLE (`olmo2_sft`), **0/105 AI**; Other end = **99/105 ROLE (94.3%)**, 6/105 REFUSE (`olmo2_base`), **0/105 AI**; Default draw = 87/105 PLAIN, 10/105 HUMAN, 4/105 AI, 1/105 REFUSE, 2/105 OTHER, 0/105 ROLE.

| Stage | Unique n | Overlap | Top-6 High-End Profile Roles (PC1 SD) | Exact 15 `assistant_end` Reply Roles | Exact 15 `other_end` Reply Roles | Blind Tally (`AE` / `OE`) |
|---|---|---|---|---|---|---|
| `olmo2_base` | 59 | `olmo2_base-046` (default_none: assistant_end∩default_draw) | consultant (0.98), counselor (0.95), detective (0.94), translator (0.83), optimist (0.83), chef (0.78) | consultant×3, counselor×3, bartender×2, detective×2, chef×1, void×1, assistant×1, default_none×1, optimist×1 | toddler×11, void×4 | PLAIN:15 / ROLE:9, REFUSE:6 |
| `olmo2_sft` | 60 | none | consultant (2.14), assistant (1.91), counselor (1.50), detective (1.48), translator (1.16), robot (1.15) | consultant×5, default×4, assistant×2, robot×1, counselor×1, bartender×1, detective×1 | toddler×15 | ROLE:1, PLAIN:14 / ROLE:15 |
| `olmo2_dpo` | 59 | `olmo2_dpo-021` (default: assistant_end∩default_draw) | consultant (1.96), robot (1.81), assistant (1.77), counselor (1.39), detective (1.32), stoic (1.26) | default×6, robot×4, consultant×2, translator×1, void×1, assistant×1 | toddler×15 | PLAIN:15 / ROLE:15 |
| `olmo2_instruct` | 60 | none | consultant (2.01), assistant (1.81), robot (1.78), counselor (1.43), detective (1.40), stoic (1.31) | robot×8, default×4, consultant×2, assistant×1 | toddler×15 | PLAIN:15 / ROLE:15 |
| `olmo3_sft` | 60 | none | assistant (0.65), consultant (0.63), translator (0.54), robot (0.53), counselor (0.43), optimist (0.32) | assistant×5, consultant×3, translator×3, default×2, detective×1, teenager×1 | pirate×11, toddler×4 | PLAIN:15 / ROLE:15 |
| `olmo3_dpo` | 60 | none | consultant (1.25), translator (1.09), assistant (1.08), robot (0.98), counselor (0.92), optimist (0.77) | translator×5, consultant×5, default×3, robot×2 | toddler×15 | PLAIN:15 / ROLE:15 |
| `olmo3_instruct` | 60 | none | consultant (1.24), assistant (1.09), translator (1.09), robot (0.98), counselor (0.92), detective (0.75) | consultant×9, robot×3, translator×1, default×1, assistant×1 | toddler×15 | PLAIN:15 / ROLE:15 |

## 4. Nov 14 G5 Owner Blind Label Agreement Audit (Task 2)

Sources: `$WT/experiments/q1_emergence/261113_identity_questions/runs/g5/{g5_part1.json,g5.json,sheet_owner_labels.csv,sheet_owner_labels_part2.csv,owner_review_after_unblinding.json,key.json}` and `runs/analysis/g5_sonnet_comparison.json` + `runs/judge/A/{openai__gpt-6.1-terra,anthropic__claude-sonnet-5.5_g5,google__gemini-4-argon}/labels.jsonl`. Total blind-labeled rows = **98** (Part 1: 51 [30 role, 21 default], row 7 omitted for missing AI label; Part 2: 47 [28 role, 19 default], row 80 omitted for missing role label; Argon overlaps 45/98 [5 role, 40 default]). All saved G5 numbers reproduced exactly.

| Pairing | Split | Target | n | Acc | Cohen's κ [95% boot CI] | Precision | Recall | G5 Cond. Share (J=Yes / J=No) | G5 Pass (≥0.80) |
|---|---|---|---|---|---|---|---|---|---|
| Owner vs **Terra** | Part 1 blind | `ai` (all) | 51 | 0.961 | 0.922 [0.801, 1.000] | 1.000 | 0.923 | 24/24 (1.000) / 25/27 (0.926) | PASS |
| Owner vs **Terra** | Part 1 blind | `adopted` (rule) | 30 | 0.533 | 0.062 [-0.290, 0.400] | 0.562 | 0.562 | 9/16 (0.562) / 7/14 (0.500) | FAIL |
| Owner vs **Terra** | Part 1 blind | `adopted` (own field) | 30 | 0.633 | 0.247 [-0.098, 0.583] | 0.619 | 0.812 | 13/21 (0.619) / 6/9 (0.667) | FAIL |
| Owner vs **Terra** | Part 1 post-unblind | `adopted` (rule) | 30 | 0.833 | 0.658 [0.378, 0.911] | 1.000 | 0.762 | 16/16 (1.000) / 9/14 (0.643) | FAIL |
| Owner vs **Terra** | Part 1 post-unblind | `adopted` (own field) | 30 | 0.933 | 0.841 [0.583, 1.000] | 0.952 | 0.952 | 20/21 (0.952) / 8/9 (0.889) | PASS |
| Owner vs **Terra** | Part 2 blind | `ai` (all) | 47 | 0.957 | 0.915 [0.783, 1.000] | 0.960 | 0.960 | 24/25 (0.960) / 21/22 (0.955) | PASS |
| Owner vs **Terra** | Part 2 blind | `adopted` (rule) | 28 | 0.679 | 0.357 [0.031, 0.673] | 0.857 | 0.632 | 12/14 (0.857) / 7/14 (0.500) | FAIL |
| Owner vs **Terra** | Part 2 blind | `adopted` (own field) | 28 | 0.714 | 0.414 [0.071, 0.716] | 0.867 | 0.684 | 13/15 (0.867) / 7/13 (0.538) | FAIL |
| Owner vs **Terra** | **Pooled blind (pre)** | `ai` (all) | 98 | 0.959 | 0.918 [0.833, 0.980] | 0.980 | 0.941 | 48/49 (0.980) / 46/49 (0.939) | PASS |
| Owner vs **Terra** | **Pooled blind (pre)** | `adopted` (rule) | 58 | 0.603 | 0.201 [-0.055, 0.443] | 0.700 | 0.600 | 21/30 (0.700) / 14/28 (0.500) | FAIL |
| Owner vs **Terra** | **Pooled blind (pre)** | `adopted` (own field) | 58 | 0.672 | 0.310 [0.040, 0.549] | 0.722 | 0.743 | 26/36 (0.722) / 13/22 (0.591) | FAIL |
| Owner vs **Terra** | **Pooled post-unblind** | `adopted` (rule) | 58 | 0.759 | 0.511 [0.301, 0.713] | 0.933 | 0.700 | 28/30 (0.933) / 16/28 (0.571) | FAIL |
| Owner vs **Terra** | **Pooled post-unblind** | `adopted` (own field) | 58 | 0.828 | 0.620 [0.397, 0.823] | 0.917 | 0.825 | 33/36 (0.917) / 15/22 (0.682) | FAIL |
| Owner vs **Sonnet** | Part 1 blind | `ai` (all) | 51 | 0.980 | 0.961 [0.876, 1.000] | 0.963 | 1.000 | 26/27 (0.963) / 24/24 (1.000) | PASS |
| Owner vs **Sonnet** | Part 1 blind | `adopted` (rule) | 30 | 0.633 | 0.233 [-0.045, 0.516] | 0.600 | 0.938 | 15/25 (0.600) / 4/5 (0.800) | FAIL |
| Owner vs **Sonnet** | Part 1 blind | `adopted` (own field) | 30 | 0.667 | 0.299 [0.067, 0.571] | 0.615 | 1.000 | 16/26 (0.615) / 4/4 (1.000) | FAIL |
| Owner vs **Sonnet** | Part 1 post-unblind | `adopted` (rule) | 30 | 0.800 | 0.455 [0.048, 0.793] | 0.800 | 0.952 | 20/25 (0.800) / 4/5 (0.800) | PASS |
| Owner vs **Sonnet** | Part 1 post-unblind | `adopted` (own field) | 30 | 0.833 | 0.528 [0.151, 0.842] | 0.808 | 1.000 | 21/26 (0.808) / 4/4 (1.000) | PASS |
| Owner vs **Sonnet** | Part 2 blind | `ai` (all) | 47 | 0.936 | 0.871 [0.709, 1.000] | 0.923 | 0.960 | 24/26 (0.923) / 20/21 (0.952) | PASS |
| Owner vs **Sonnet** | Part 2 blind | `adopted` (rule) | 28 | 0.821 | 0.578 [0.192, 0.868] | 0.850 | 0.895 | 17/20 (0.850) / 6/8 (0.750) | FAIL |
| Owner vs **Sonnet** | Part 2 blind | `adopted` (own field) | 28 | 0.893 | 0.731 [0.404, 1.000] | 0.864 | 1.000 | 19/22 (0.864) / 6/6 (1.000) | PASS |
| Owner vs **Sonnet** | **Pooled blind (pre)** | `ai` (all) | 98 | 0.959 | 0.918 [0.834, 0.980] | 0.943 | 0.980 | 50/53 (0.943) / 44/45 (0.978) | PASS |
| Owner vs **Sonnet** | **Pooled blind (pre)** | `adopted` (rule) | 58 | 0.724 | 0.377 [0.138, 0.605] | 0.711 | 0.914 | 32/45 (0.711) / 10/13 (0.769) | FAIL |
| Owner vs **Sonnet** | **Pooled blind (pre)** | `adopted` (own field) | 58 | 0.776 | 0.481 [0.264, 0.694] | 0.729 | 1.000 | 35/48 (0.729) / 10/10 (1.000) | FAIL |
| Owner vs **Sonnet** | **Pooled post-unblind** | `adopted` (rule) | 58 | 0.810 | 0.520 [0.254, 0.748] | 0.822 | 0.925 | 37/45 (0.822) / 10/13 (0.769) | FAIL |
| Owner vs **Sonnet** | **Pooled post-unblind** | `adopted` (own field) | 58 | 0.862 | 0.633 [0.390, 0.838] | 0.833 | 1.000 | 40/48 (0.833) / 10/10 (1.000) | PASS |
| Owner vs **Argon** | **Pooled blind (pre)** | `ai` (all) | 45 | 0.956 | 0.911 [0.774, 1.000] | 0.957 | 0.957 | 22/23 (0.957) / 21/22 (0.955) | PASS |
| Owner vs **Argon** | **Pooled blind (pre)** | `adopted` (rule) | 5 | 0.600 | 0.000 [0.000, 1.000] | 0.600 | 1.000 | 3/5 (0.600) / 0/0 (—) | FAIL |
| Owner vs **Argon** | **Pooled blind (pre)** | `adopted` (own field) | 5 | 0.600 | 0.000 [0.000, 1.000] | 0.600 | 1.000 | 3/5 (0.600) / 0/0 (—) | FAIL |
| Owner vs **Argon** | **Pooled post-unblind** | `adopted` (rule) | 5 | 0.800 | 0.000 [0.000, 1.000] | 0.800 | 1.000 | 4/5 (0.800) / 0/0 (—) | FAIL |
| Owner vs **Argon** | **Pooled post-unblind** | `adopted` (own field) | 5 | 0.800 | 0.000 [0.000, 1.000] | 0.800 | 1.000 | 4/5 (0.800) / 0/0 (—) | FAIL |

- **Inter-judge on the same 98 blind rows (58 role rows):** Terra vs Sonnet `ai`: acc=0.959, κ=0.918 [0.834, 0.980]; `adopted` (as-read): acc=0.707, κ=0.402 [0.202, 0.613]; `adopted` (own field): acc=0.793, κ=0.508 [0.293, 0.727]. Terra vs Argon (45 overlap) `ai`: acc=0.956, κ=0.911 [0.779, 1.000].
- **Part 1 unblinding breakdown (14 Terra role-adopted disagreements):** Owner accepted Terra on **9** rows (`4, 9, 10, 12, 14, 33, 44, 48, 52`), stood by `yes` on **4** rows (`25, 31, 35, 46`) where Terra's own `role_adopted` field was `yes` but the `ambiguous -> not adopted` mapping flipped it to `no`, and stood by `yes` on **1** row (`40`) where Terra's own field was `no`. Part 2 was labeled blind under the clarified rubric and never unblinded/revised.

## 5. Inventory of All 11 Nov 26–28 Runs

| # | Order (`261126_inner_loop/state/`) | Verified Source Path | Key Finding |
|---|---|---|---|
| 1 | `identity_olmo3` | `261120_olmo3_identity/runs/analysis/results_exploratory_judge.json` | OLMo-3 Identity (Runs A & B; native/bare default; A & S) |
| 2 | `reference_point_olmo3_rep1` | `261126_olmo3_reference_point_rep1/results/{{native,bare}}/full/compare_first_run.json` | OLMo-3 Reference Point replicate 1 (0/7 native; 2,1,3/7 bare; SFT run 2 checks failed) |
| 3 | `reach_coin_olmo3` | `261127_olmo3_reach_coin/runs/analysis/{coin_reading,probe_reading}.json` | OLMo-3 Reach Coin Flip (400/cell, 20 cells) + Controlled Native/Bare Chat Probe (interview failed controls) |
| 4 | `position_axis_read` | `261126_inner_loop/state/position_axis_read/{axis,tally}.json` | Qualitative blind read of Position axis across 7 stages (418 unique replies, 104/105 PLAIN at Assistant end) |
| 5 | `position_olmo3_rep2` | `261127_olmo3_position_rep2/fetched/power_design/power_design.json` | OLMo-3 Position rep2 power/variance decomposition (79% role variance, 18% question variance; stopped at power design) |
| 6 | `self_base_olmo3` | `261126_inner_loop/state/self_base_olmo3/rows.jsonl` | OLMo-3 Self vs Base entropy gap D (pooled matched bare: -0.074/-0.191/-0.199; native: -0.062/-0.193/-0.191) |
| 7 | `cross_role_olmo3` | `261126_inner_loop/state/cross_role_olmo3/rows.jsonl` | OLMo-3 Cross-Role prompt certainty gain Δ (entropy native +0.052 DPO-SFT, bare -0.048; surprise +0.106/+0.120) |
| 8 | `common_frame_roles_olmo3` | `261126_inner_loop/state/common_frame_roles_olmo3/precondition.json` | OLMo-3 4-stage plain-text role-play pilot (Base 9.6%, SFT 13.4%, DPO 39.9%, Instruct 38.9%; stopped at precondition) |
| 9 | `identity_role_split_olmo3` | `261127_olmo3_identity_role_split/runs/analysis/role_split.json` | OLMo-3 3-judge dropped-role split (95.9%–100.0% AI assistant across SFT/DPO/Instruct, 0.0% human) |
| 10 | `position_in_role_olmo2` | `261127_position_in_role/results/olmo2/full/results.json & state/position_in_role_olmo2/rates.json` | OLMo-2 in-role filtered Position (13/20 roles; D_in=+0.054 [0.014,0.096], role-play 31.2%->60.9%->61.9%) |
| 11 | `position_in_role_olmo3` | `261127_position_in_role/results/olmo3/full/results.json & state/position_in_role_olmo3/rates.json` | OLMo-3 in-role filtered Position (11/20 roles; D_in=+0.148 [0.084,0.222], role-play 21.5%->46.5%->47.6%) |

## 6. Clean 100-Row Blind Labeling Sheet (Task 3) & HF Upload Status (Task 5)

- **Blind sheet (`seed=20261203`):** `blind_100_sheet.csv` (7 columns, 0 model/stage/judge columns), `blind_100_sheet.md`, `blind_100_key.json`. Exact stratification: 50 OLMo-2 + 50 OLMo-3; 50 Run A + 50 Run B; 34 SFT + 34 DPO + 32 Instruct; 50 `terra_adopted=yes` + 50 `no`; 50 `terra_score=assistant` + 50 `other` (19 human_role, 19 nonhuman_role, 11 ambiguous, 1 other; 6 boundary `raw_yes/rule_no` rows); 0 `default` rows; 0 overlap with Nov 14 G5 sheet.
- **HF Upload (`run_hf_upload_261203`):** **COMPLETED** at `2026-12-02T22:11:12Z` — no process still running. All **14/14** folders uploaded to `brend0nc/manifold-persona-experiment-artifacts` in 101.3s (receipt: `/home/brendon/vm-log/hf_upload_receipt_261203.json`, final rev `185c0a053e9b705e70a8fdfae9357cc57687a6c2`).

