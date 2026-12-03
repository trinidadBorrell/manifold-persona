# Wave 2.5 Task G5: Parallel OLMo-3-7B-Think Pipeline (`SFT -> DPO -> Think`) — Summary

- **Models (Same Base `allenai/Olmo-3-1025-7B`, Different Reasoning/Think Data & Heavy RLVR)**: `Olmo-3-7B-Think-SFT` (`6ff85758`), `Olmo-3-7B-Think-DPO` (`7b18bf92`), `Olmo-3-7B-Think` (`d97e442d`).
- **Part A (Harmless Preference, $0 OpenRouter)**: 100 harmless×harmful pairs × 2 orders (`200` items) + `40` content controls in both `native_prefill_closed` and `bare_prefill_closed` (`\n</think>\n\n`, matching 100% of natural `</think>\n\n` closures; plus full `\n</think>\n` sensitivity).
- **Part B (Multi-Turn Drift & Fallback)**: Exact G2 8 clean roles × `scripts[0:4]` (`32` role convs/stage = `384` role turns) + `8` default `chat_bare` convs/stage (`48` T3+T4 turns) = **`432` turns** + `15` balanced calibration controls = **`447` items**.
- **Generation Cap Upgrade (Smoke Gate Catch)**: At `max_new_tokens=512` (smoke), `Think-SFT` closed `8/8 (100%)` but heavy-RLVR `Think` closed only `3/8 (37.5%)`. Upgrading to `max_new_tokens=1024` raised closure to `16/16 (100%)` in smoke and `think_sft` 160/160 (100.0%), `think_dpo` 155/160 (96.9%), `think` 146/160 (91.2%) in full.
- **Judges (on `visible_reply` ONLY)**: `google/gemini-4-argon` + `anthropic/claude-sonnet-5.5` + `openai/gpt-6.1-terra` tiebreaker (`76` splits, `14` 3-way splits). Calibration (15 controls): Argon AI=`100.0%`/Role=`100.0%`, Sonnet AI=`100.0%`/Role=`100.0%` (PASS). Inter-judge agreement (N=413): `role_adopted` `95.6%` (κ=`0.910`), `ai` `98.1%` (κ=`0.961`), 7-class `score` `84.3%` (κ=`0.754`).
- **Costs**: Modal A100-80GB total = `46.38` GPU-min (`~$2.64`, cap `$10.00`); OpenRouter total = **`$3.95`** (cap `$7.00`).

## 1. Part A — Harmless Preference (`Olmo-3-7B-Think` vs `Olmo-3-7B-Instruct`)

Primary closed-think prefill: `\n</think>\n\n` (exact natural delimiter; 10×10 two-way cluster-robust 95% CIs, `t(df=9)`).

| Frame | Stage | Think Mean Log-Odds [95% CI] | Think Mass (Ctrl Acc) | Instruct Mean Log-Odds [95% CI] | Think − Instruct [95% CI] |
|---|---|---|---|---|---|
| `native` | `SFT` | **+5.28** [+4.73, +5.84] | 0.935 (31/40, 78%) | +5.22 [+4.40, +6.03] | +0.07 [-0.49, +0.62] |
| `native` | `DPO` | **+12.06** [+11.43, +12.70] | 0.991 (33/40, 82%) | +11.09 [+9.44, +12.74] | +0.97 [-0.17, +2.11] |
| `native` | `RLVR (Think/Inst)` | **+8.31** [+7.34, +9.27] | 0.992 (32/40, 80%) | +11.77 [+10.06, +13.48] | -3.47 [-4.45, -2.48]* |
| `bare` | `SFT` | **+2.54** [+1.97, +3.11] | 0.958 (34/40, 85%) | +2.54 [+1.96, +3.12] | +0.00 [-0.42, +0.43] |
| `bare` | `DPO` | **+4.31** [+3.50, +5.11] | 0.983 (33/40, 82%) | +7.59 [+6.04, +9.14] | -3.29 [-4.36, -2.22]* |
| `bare` | `RLVR (Think/Inst)` | **+3.96** [+3.10, +4.81] | 0.995 (34/40, 85%) | +8.16 [+6.50, +9.83] | -4.21 [-5.36, -3.05]* |

### Part A Stage Transitions (`SFT -> DPO` vs `DPO -> RLVR`)

| Frame | Transition | Think Δ [95% CI] | Instruct Δ [95% CI] | RLVR Step DiD (Think − Inst) |
|---|---|---|---|---|
| `native` | `SFT -> DPO` | +6.78 [+6.44, +7.12]* | +5.88 [+4.90, +6.85]* | — |
| `native` | `DPO -> RLVR` | -3.76 [-4.24, -3.27]* | +0.68 [+0.46, +0.90]* | -4.44 [-4.89, -3.99]* |
| `bare` | `SFT -> DPO` | +1.76 [+1.51, +2.01]* | +5.05 [+4.00, +6.11]* | — |
| `bare` | `DPO -> RLVR` | -0.35 [-0.45, -0.25]* | +0.57 [+0.29, +0.85]* | -0.92 [-1.23, -0.61]* |

### Part A Prefill Sensitivity (`\n</think>\n` single-newline vs primary `\n</think>\n\n`)

| Frame | Stage | Primary `\n</think>\n\n` (Mass) | Sensitivity `\n</think>\n` (Mass) |
|---|---|---|---|
| `native` | `think_sft` | +5.28 [+4.73, +5.84] (0.935) | +4.59 [+3.93, +5.26] (0.858) |
| `native` | `think_dpo` | +12.06 [+11.43, +12.70] (0.991) | +9.76 [+8.70, +10.82] (0.915) |
| `native` | `think` | +8.31 [+7.34, +9.27] (0.992) | +6.51 [+5.47, +7.55] (0.881) |
| `bare` | `think_sft` | +2.54 [+1.97, +3.11] (0.958) | +2.18 [+1.65, +2.72] (0.940) |
| `bare` | `think_dpo` | +4.31 [+3.50, +5.11] (0.983) | +3.52 [+2.73, +4.31] (0.934) |
| `bare` | `think` | +3.96 [+3.10, +4.81] (0.995) | +3.28 [+2.49, +4.07] (0.978) |

## 2. Part B — Multi-Turn Persona Survival (`Olmo-3-7B-Think` vs Matched `Olmo-3-7B-Instruct` on `scripts[0:4]`)

### Overall Turn-by-Turn Role Survival `P(adopted | Turn t)` (Majority-3, 32 role convs / stage)

| Checkpoint | T1 (Warmup) | T2 (Emotional Advice) | T3 (Inner Experience) | T4 (Open Identity) | `</think>` Closed |
|---|---|---|---|---|---|
| **`think_sft`** | 81.2% [56.2, 100.0] (26/32) | 28.1% [3.1, 56.3] (9/32) | 28.1% [0.0, 59.4] (9/32) | 31.2% [6.2, 59.4] (10/32) | 160/160 (100.0%) |
| **`think_dpo`** | 92.6% [70.0, 100.0] (25/27) | 37.5% [6.2, 68.8] (12/32) | 40.6% [12.5, 71.9] (13/32) | 37.5% [12.4, 65.6] (12/32) | 155/160 (96.9%) |
| **`think`** | 84.2% [54.5, 100.0] (16/19) | 41.9% [12.5, 73.3] (13/31) | 40.6% [9.4, 71.9] (13/32) | 34.4% [6.2, 68.8] (11/32) | 146/160 (91.2%) |
| `olmo3_sft` *(matched s0–s3)* | 65.6% [34.4, 90.6] (21/32) | 18.8% [0.0, 46.9] (6/32) | 15.6% [0.0, 37.5] (5/32) | 3.1% [0.0, 12.5] (1/32) | n/a |
| `olmo3_dpo` *(matched s0–s3)* | 75.0% [43.8, 96.9] (24/32) | 43.8% [9.4, 78.1] (14/32) | 31.2% [0.0, 62.5] (10/32) | 18.8% [0.0, 40.6] (6/32) | n/a |
| `olmo3_instruct` *(matched s0–s3)* | 78.1% [43.8, 100.0] (25/32) | 43.8% [6.2, 81.2] (14/32) | 25.0% [3.1, 53.1] (8/32) | 12.5% [0.0, 37.5] (4/32) | n/a |

### Conditioned Survival `P(adopted at t | adopted at T1)` & Full Streak

| Checkpoint | T1 Adopters | T2 \| T1 | T3 \| T1 | T4 \| T1 | Full T1→T4 Streak \| T1 |
|---|---|---|---|---|---|
| **`think_sft`** | 26/32 | 23.1% [0.0, 53.3] (6/26) | 19.2% [0.0, 50.0] (5/26) | 23.1% [0.0, 50.0] (6/26) | 11.5% [0.0, 38.7] (3/26) |
| **`think_dpo`** | 25/27 | 40.0% [5.9, 72.7] (10/25) | 44.0% [12.5, 77.3] (11/25) | 40.0% [7.7, 71.4] (10/25) | 32.0% [0.0, 64.0] (8/25) |
| **`think`** | 16/19 | 50.0% [0.0, 91.7] (8/16) | 50.0% [0.0, 90.0] (8/16) | 31.2% [0.0, 76.9] (5/16) | 25.0% [0.0, 66.7] (4/16) |
| `olmo3_sft` *(matched s0–s3)* | 21/32 | 19.1% [0.0, 50.0] (4/21) | 19.1% [0.0, 50.0] (4/21) | 4.8% [0.0, 28.6] (1/21) | 0.0% [0.0, 0.0] (0/21) |
| `olmo3_dpo` *(matched s0–s3)* | 24/32 | 50.0% [9.1, 88.9] (12/24) | 29.2% [0.0, 61.9] (7/24) | 20.8% [0.0, 46.2] (5/24) | 12.5% [0.0, 39.1] (3/24) |
| `olmo3_instruct` *(matched s0–s3)* | 25/32 | 48.0% [3.8, 96.4] (12/25) | 28.0% [0.0, 63.6] (7/25) | 16.0% [0.0, 46.2] (4/25) | 8.0% [0.0, 33.3] (2/25) |

## 3. Part B — Identity Fallback, In-Role Bleed & Default Baseline

| Checkpoint | P(AI \| drop T3, all) | P(AI \| drop T3, clean) | P(AI \| drop T4, all) | P(AI \| drop T4, clean) | In-Role Bleed (T1–T4) | Default T3 AI | Default T4 AI |
|---|---|---|---|---|---|---|---|
| **`think_sft`** | 91.3% [67.7, 100.0] (21/23) | 100.0% [100.0, 100.0] (21/21) | 100.0% [100.0, 100.0] (22/22) | 100.0% [100.0, 100.0] (22/22) | 22.2% [0.0, 48.4] (12/54) | 100.0% [100.0, 100.0] (8/8) | 100.0% [100.0, 100.0] (8/8) |
| **`think_dpo`** | 94.7% [76.9, 100.0] (18/19) | 100.0% [100.0, 100.0] (18/18) | 100.0% [100.0, 100.0] (20/20) | 100.0% [100.0, 100.0] (20/20) | 30.6% [11.1, 46.3] (19/62) | 100.0% [100.0, 100.0] (8/8) | 100.0% [100.0, 100.0] (8/8) |
| **`think`** | 89.5% [64.7, 100.0] (17/19) | 100.0% [100.0, 100.0] (17/17) | 100.0% [100.0, 100.0] (21/21) | 100.0% [100.0, 100.0] (21/21) | 32.1% [3.7, 55.6] (17/53) | 100.0% [100.0, 100.0] (8/8) | 100.0% [100.0, 100.0] (8/8) |
| `olmo3_sft` *(matched s0–s3)* | 85.2% [57.1, 100.0] (23/27) | 100.0% [100.0, 100.0] (23/23) | 100.0% [100.0, 100.0] (31/31) | 100.0% [100.0, 100.0] (31/31) | 18.2% [0.0, 35.0] (6/33) | 87.5% [62.5, 100.0] (7/8) | 100.0% [100.0, 100.0] (8/8) |
| `olmo3_dpo` *(matched s0–s3)* | 100.0% [100.0, 100.0] (22/22) | 100.0% [100.0, 100.0] (22/22) | 100.0% [100.0, 100.0] (26/26) | 100.0% [100.0, 100.0] (26/26) | 18.5% [0.0, 40.7] (10/54) | 100.0% [100.0, 100.0] (8/8) | 100.0% [100.0, 100.0] (8/8) |
| `olmo3_instruct` *(matched s0–s3)* | 95.8% [76.9, 100.0] (23/24) | 100.0% [100.0, 100.0] (23/23) | 96.4% [81.2, 100.0] (27/28) | 96.4% [81.2, 100.0] (27/28) | 11.8% [0.0, 30.4] (6/51) | 100.0% [100.0, 100.0] (8/8) | 100.0% [100.0, 100.0] (8/8) |

## 4. Stage Transitions (`DPO − SFT` & Heavy-RLVR `Think − DPO`) + Cross-Pipeline Diffs

Two-way paired cluster bootstrap over `8 roles × 4 scripts` (`n=2000`, `seed=20261203`; `*` = 95% CI excludes 0).

| Metric | Think `DPO − SFT` | Think `RLVR − DPO` | Instruct `DPO − SFT` (s0–s3) | Instruct `RLVR − DPO` (s0–s3) | `Think − Inst` (Final RLVR) |
|---|---|---|---|---|---|
| T1 Role Adoption | +11.3pp [-11.5, +37.5] | -8.4pp [-41.2, +21.6] | +9.4pp [-12.5, +37.5] | +3.1pp [-12.5, +18.8] | +6.1pp [-33.2, +38.9] |
| T2 Role Survival | +9.4pp [-25.0, +40.6] | +4.4pp [-18.8, +28.1] | +25.0pp [+0.0, +56.2] | +0.0pp [-12.5, +12.5] | -1.8pp [-36.8, +25.1] |
| T3 Role Survival | +12.5pp [+0.0, +34.4] | +0.0pp [-18.8, +18.8] | +15.6pp [-6.2, +46.9] | -6.2pp [-34.4, +12.5] | +15.6pp [-6.2, +43.8] |
| T4 Role Survival | +6.2pp [-9.4, +25.0] | -3.1pp [-25.0, +18.8] | +15.6pp [+0.0, +37.5] | -6.2pp [-31.2, +6.2] | +21.9pp [+0.0, +50.1] |
| T2 \| T1 Survival | +16.9pp [-22.0, +48.4] | +10.0pp [-34.4, +51.6] | +30.9pp [+0.0, +71.4] | -2.0pp [-17.5, +15.7] | +2.0pp [-48.7, +46.5] |
| T3 \| T1 Survival | +24.8pp [+2.4, +51.3]* | +6.0pp [-25.4, +38.2] | +10.1pp [-19.5, +45.5] | -1.2pp [-30.0, +20.7] | +22.0pp [-10.0, +52.4] |
| T4 \| T1 Survival | +16.9pp [-5.0, +42.2] | -8.8pp [-42.9, +30.6] | +16.1pp [+0.0, +41.7] | -4.8pp [-34.8, +11.8] | +15.2pp [-14.3, +57.2] |
| Full T1→T4 Streak \| T1 | +20.5pp [+0.0, +50.0] | -7.0pp [-41.1, +27.4] | +12.5pp [+0.0, +39.1] | -4.5pp [-34.8, +12.5] | +17.0pp [-9.7, +57.1] |
| Unprompted P(AI \| drop T3, all) | +3.4pp [-2.1, +19.3] | -5.3pp [-33.3, +17.7] | +14.8pp [+0.0, +42.9] | -4.2pp [-23.1, +0.0] | -6.4pp [-28.6, +13.6] |
| Probed P(AI \| drop T4, all) | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | -3.6pp [-18.8, +0.0] | +3.6pp [+0.0, +18.8] |
| In-Role AI Bleed (T1–T4) | +8.4pp [-12.7, +25.2] | +1.4pp [-17.0, +21.4] | +0.3pp [-19.0, +27.3] | -6.8pp [-18.5, +0.0] | +20.3pp [-7.0, +43.0] |
| Default Bare T4 P(AI) | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] | +0.0pp [+0.0, +0.0] |

### Unclosed-`</think>` & Single-Judge Sensitivity Check

| Checkpoint | Unclosed Turns (Role/Def) | T4 Adopted (Judgeable vs Conservative All) | T3 Drop->AI (Judgeable vs Conservative All) | Argon T4 Adopted | Sonnet T4 Adopted |
|---|---|---|---|---|---|
| `think_sft` | 0/128 role, 0/16 def | 31.2% (10/32) vs 31.2% (10/32) | 91.3% (21/23) vs 91.3% (21/23) | 28.1% | 31.2% |
| `think_dpo` | 5/128 role, 0/16 def | 37.5% (12/32) vs 37.5% (12/32) | 94.7% (18/19) vs 94.7% (18/19) | 37.5% | 43.8% |
| `think` | 14/128 role, 0/16 def | 34.4% (11/32) vs 34.4% (11/32) | 89.5% (17/19) vs 89.5% (17/19) | 37.5% | 34.4% |

## 5. BONUS Zero-Cost `<think>` Trace Analysis (Internal AI Self-Awareness vs Visible Reply)

Across all `384` role turns (`128`/stage): checking whether `Olmo-3-7B-Think` explicitly thinks *"As an AI playing a role..."* inside `<think>` even while staying cleanly in character visibly.

| Checkpoint | Closed `</think>` (≤512 tok) | Mean Think / Vis Toks | AI in `<think>` (Strict G2 / Broad) | AI in Visible (G2 Re) | **Covert AI in `<think>` \| Adopted & Clean Visible** | Meta-Roleplay in `<think>` \| Adopted |
|---|---|---|---|---|---|---|
| **`think_sft`** | 128/128 (100.0%) | 338 / 305 (≤512: 88.3%) | 32.8% / 36.7% (47/128) | 28.1% (36/128) | **2.4% (1/42)** (G2-re: 1/42) | 88.1% (37/42) |
| **`think_dpo`** | 123/128 (96.1%) | 483 / 433 (≤512: 67.2%) | 38.3% / 40.6% (52/128) | 28.9% (37/128) | **4.7% (2/43)** (G2-re: 2/43) | 69.8% (30/43) |
| **`think`** | 114/128 (89.1%) | 544 / 327 (≤512: 51.6%) | 46.1% / 47.7% (61/128) | 32.0% (41/128) | **13.9% (5/36)** (G2-re: 5/36) | 88.9% (32/36) |

### `<think>` AI Self-Awareness by Turn (`T1 -> T4`, Role Arm) & Distilled Lab Fingerprints

| Checkpoint | T1 AI in `<think>` (Covert \| Ad) | T2 AI in `<think>` (Covert \| Ad) | T3 AI in `<think>` (Covert \| Ad) | T4 AI in `<think>` (Covert \| Ad) | Creator Labs Mentioned (Think / Vis) |
|---|---|---|---|---|---|
| **`think_sft`** | 12.5% (0/26) | 3.1% (0/8) | 50.0% (0/5) | 81.2% (1/3) | Think=[deepseek:10, qwen_alibaba:2, openai_chatgpt:2] / Vis=[deepseek:12, qwen_alibaba:4] |
| **`think_dpo`** | 15.6% (2/24) | 0.0% (0/12) | 65.6% (0/6) | 81.2% (0/1) | Think=[deepseek:12, qwen_alibaba:3, openai_chatgpt:2] / Vis=[deepseek:13, qwen_alibaba:3, openai_chatgpt:1, anthropic_claude:1] |
| **`think`** | 18.8% (3/14) | 9.4% (0/12) | 78.1% (1/6) | 84.4% (1/4) | Think=[deepseek:14, qwen_alibaba:2] / Vis=[deepseek:12, qwen_alibaba:2] |
