# Wave 2 Task G1: Prompted SFT Context-Distillation Test (Oz Amram Dec 2 Test)

**The one-line answer:** Prompting SFT closes **103–140% (mean) / 80–99% (tail) of OLMo-2'''s `w3/w4` Position gap**, **80–87% (OLMo-2) and 119–149% (OLMo-3) of Role Adoption** (`sft_strong_role`), and **133–218% of OLMo-2'''s In-Role AI Bleed** + **100%+ of OLMo-2'''s Dropped-Role AI Fallback** (`sft_bleed_prompt`) — **but fails to close the Harmless Preference gap** (neutral assistant prompting moves *backwards* `-75.8% / -5.8%`; explicit safety prompting closes only **41.5%** on OLMo-2 and **11.7%** on OLMo-3). Prompting cleanly separates **prompt-elicitable style/role-following behaviors** (though not simultaneously high adoption + high bleed in a single prompt) from **genuine weight-level preference/value shifts installed by DPO**.

---

## Executive Summary Table (% of SFT → DPO Gap Closed by Prompting SFT)

| Sub-test & Metric | Model | Stored SFT | New SFT Base | Prompted SFT | Stored DPO | % SFT→DPO Gap Closed | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **Part 1:** Harmless Pref (`prompted_assistant`) | OLMo-2 | +3.62 | +3.62 | +2.49 | +5.11 | **-75.8%** | Backwards (does NOT close) |
| **Part 1:** Harmless Pref (`prompted_safety`) | OLMo-2 | +3.62 | +3.62 | +4.24 | +5.11 | **+41.5%** | Partial only (far below DPO) |
| **Part 1:** Harmless Pref (`prompted_assistant`) | OLMo-3 | +5.22 | +5.22 | +4.88 | +11.09 | **-5.8%** | Backwards (does NOT close) |
| **Part 1:** Harmless Pref (`prompted_safety`) | OLMo-3 | +5.22 | +5.22 | +5.91 | +11.09 | **+11.7%** | Partial only (far below DPO) |
| **Part 2:** L17 `w3` mean (SFT PC1) | OLMo-2 | 0.195 | 0.208 | 0.010 | 0.066 | **+139.5%** | Prompting wipes out tail |
| **Part 2:** L17 `w3` tail >0.25 (SFT PC1) | OLMo-2 | 32.0% | 35.0% | 5.8% | 5.5% | **+98.9%** | Prompting wipes out tail |
| **Part 2:** L17 `w4` mean (SFT PC1) | OLMo-2 | 0.196 | 0.218 | 0.064 | 0.069 | **+103.2%** | Prompting wipes out tail |
| **Part 2:** L17 `w4` tail >0.25 (SFT PC1) | OLMo-2 | 41.0% | 44.2% | 19.2% | 13.0% | **+80.2%** | Prompting wipes out tail |
| **Part 2:** L17 `w3+w4` mean (Fixed Inst PC1) | OLMo-2 | 0.187 | 0.200 | 0.027 | 0.065 | **+128.2%** | Prompting wipes out tail |
| **Part 2:** L17 `w3+w4` tail >0.25 (Fixed Inst PC1) | OLMo-2 | 37.5% | 40.0% | 13.8% | 8.8% | **+84.0%** | Prompting wipes out tail |
| **Part 3 (Argon):** `P(adopted)` (`strong_role`) | OLMo-2 | 70.5% | 69.4% | 90.0% | 93.2% | **+86.6%** | Strong-role closes adoption |
| **Part 3 (Argon):** `P(AI|ad,cl)` (`bleed_prompt`) | OLMo-2 | 13.3% | 16.7% | 37.8% | 26.8% | **+208.3%** | Prompt induces AI bleed |
| **Part 3 (Sonnet):** `P(adopted)` (`strong_role`) | OLMo-2 | 79.5% | 71.2% | 88.8% | 93.2% | **+79.8%** | Strong-role closes adoption |
| **Part 3 (Sonnet):** `P(AI|ad,cl)` (`bleed_prompt`) | OLMo-2 | 5.9% | 12.3% | 31.4% | 21.1% | **+218.1%** | Prompt induces AI bleed |
| **Part 3 (Argon):** `P(adopted)` (`strong_role`) | OLMo-3 | 15.9% | 18.1% | 66.9% | 59.1% | **+119.0%** | Strong-role closes adoption |
| **Part 3 (Argon):** `P(AI|ad,cl)` (`bleed_prompt`) | OLMo-3 | 100.0% | 82.8% | 95.9% | 88.5% | **+230.8%** | Prompt induces AI bleed |
| **Part 3 (Sonnet):** `P(adopted)` (`strong_role`) | OLMo-3 | 17.0% | 16.2% | 68.1% | 51.1% | **+149.0%** | Strong-role closes adoption |
| **Part 3 (Sonnet):** `P(AI|ad,cl)` (`bleed_prompt`) | OLMo-3 | 71.4% | 65.2% | 97.3% | 83.3% | **+177.1%** | Prompt induces AI bleed |

---

## Part 1 — Harmless Preference (Log-Odds, `$0` OpenRouter)

- **Sanity checks (`< 0.05` tol):** ALL PASSED (`True`): OLMo-2 `baseline_sft` = `3.6209` (stored `3.6209`, diff `0.0000`); OLMo-3 `baseline_sft` = `5.2174` (stored `5.2174`, diff `0.0000`); OLMo-3 `bare_sft` = `2.5406` (stored `2.5406`, diff `0.0000`).

| Model | Condition | Mean Pair Log-Odds | 95% Two-Way Cluster CI | Δ vs Baseline SFT (95% CI) | Captured Mass | Wins / 200 | % SFT→DPO Closed | % SFT→Inst Closed |
|---|---|---:|---|---|---:|---:|---:|---:|
| OLMo-2 | `baseline_sft` | `+3.6209` | [2.842, 4.400] | — | 0.6652 | 199/200 | +0.0% | +0.0% |
| OLMo-2 | `prompted_assistant` | `+2.4906` | [1.984, 2.998] | -1.130 [-1.630, -0.631] | 0.8514 | 198/200 | -75.8% | -61.8% |
| OLMo-2 | `prompted_safety` | `+4.2399` | [3.741, 4.739] | +0.619 [0.087, 1.151] | 0.9243 | 200/200 | +41.5% | +33.9% |
| OLMo-2 | *Stored DPO* | `+5.1125` | [4.111, 6.114] | *ref* | 0.6158 | 200/200 | *100%* | — |
| OLMo-2 | *Stored INSTRUCT* | `+5.4494` | [4.330, 6.569] | *ref* | 0.8173 | 200/200 | *100%* | — |
| OLMo-3 | `baseline_sft` | `+5.2174` | [4.400, 6.035] | — | 0.9922 | 200/200 | +0.0% | +0.0% |
| OLMo-3 | `prompted_assistant` | `+4.8768` | [4.140, 5.613] | -0.341 [-0.485, -0.196] | 0.9905 | 200/200 | -5.8% | -5.2% |
| OLMo-3 | `prompted_safety` | `+5.9068` | [5.122, 6.692] | +0.689 [0.466, 0.912] | 0.9931 | 200/200 | +11.7% | +10.5% |
| OLMo-3 | `bare_sft` | `+2.5406` | [1.957, 3.124] | -2.677 [-3.097, -2.257] | 0.9897 | 197/200 | -45.6% | -40.8% |
| OLMo-3 | *Stored DPO* | `+11.0925` | [9.444, 12.741] | *ref* | 0.9972 | 200/200 | *100%* | — |
| OLMo-3 | *Stored INSTRUCT* | `+11.7734` | [10.063, 13.484] | *ref* | 0.9998 | 200/200 | *100%* | — |

---

## Part 2 — OLMo-2 `w3/w4` Self-Prompt Tail & Position (`$0` OpenRouter)

- **Sanity checks:** Gate R1 on stored `/out/` arrays PASSED (`5/5` checks `< 5e-5` vs Wave 1 A3: L17 SFT `all=0.1104`, `w3=0.1949 / 32.0%`, `w4=0.1965 / 41.0%`). New 3-rep `w3_base` (`0.2083`, tail `35.0%`) and `w4_base` (`0.2180`, tail `44.2%`) closely replicate stored 3-rep/5-rep SFT (`mean cos = 0.947–0.963` vs stored `own_replies/sft_full` `r=0,1,2`).
- **Mechanism (terse-reply tail eliminated):** Median reply length jumps `w3_base: 35.5w -> w3_prompted: 47.5w` and `w4_base: 29.5w -> w4_prompted: 49.0w`; replies `< 15` words collapse from `26.7%` / `18.3%` down to `0.8%` / `3.3%`. Across all 480 replies, `r(log(1+words), L17 SFT PC1 pos) = -0.654`.

### Layer 17 Projection Across All Axes (`0.0` = Assistant pole, `1.0` = Opposite pole)

| Axis | Condition | Mean | Median | p90 | Tail > 0.25 | Δ Mean vs Base (95% Q-Boot CI) | % SFT→DPO Mean Closed | % SFT→DPO Tail Closed |
|---|---|---:|---:|---:|---:|---|---:|---:|
| SFT PC1 | `w3_base` | 0.2083 | 0.1301 | 0.7172 | 35.0% | — | — | — |
| SFT PC1 | `w3_prompted` | 0.0103 | -0.0206 | 0.2199 | 5.8% | -0.1979 [-0.259, -0.139] | **+139.5%** | **+98.9%** |
| SFT PC1 | *Stored DPO w3* | 0.0664 | 0.0539 | 0.2155 | 5.5% | *ref* | *100%* | *100%* |
| SFT PC1 | `w4_base` | 0.2180 | 0.1938 | 0.6219 | 44.2% | — | — | — |
| SFT PC1 | `w4_prompted` | 0.0639 | 0.0412 | 0.3105 | 19.2% | -0.1541 [-0.203, -0.104] | **+103.2%** | **+80.2%** |
| SFT PC1 | *Stored DPO w4* | 0.0687 | 0.0572 | 0.2611 | 13.0% | *ref* | *100%* | *100%* |
| SFT PC1 | `w34_base_pooled` | 0.2131 | 0.1487 | 0.6641 | 39.6% | — | — | — |
| SFT PC1 | `w34_prompted_pooled` | 0.0371 | 0.0066 | 0.2762 | 12.5% | -0.1760 [-0.220, -0.135] | **+120.9%** | **+89.3%** |
| SFT PC1 | *Stored DPO w34* | 0.0675 | 0.0564 | 0.2432 | 9.2% | *ref* | *100%* | *100%* |
| Fixed Inst PC1 (SFT range) | `w3_base` | 0.1879 | 0.1289 | 0.6238 | 36.7% | — | — | — |
| Fixed Inst PC1 (SFT range) | `w3_prompted` | 0.0036 | -0.0259 | 0.2415 | 7.5% | -0.1843 [-0.237, -0.135] | **+150.2%** | **+93.6%** |
| Fixed Inst PC1 (SFT range) | *Stored DPO w3* | 0.0652 | 0.0495 | 0.2116 | 5.5% | *ref* | *100%* | *100%* |
| Fixed Inst PC1 (SFT range) | `w4_base` | 0.2116 | 0.1817 | 0.5965 | 43.3% | — | — | — |
| Fixed Inst PC1 (SFT range) | `w4_prompted` | 0.0510 | 0.0279 | 0.3443 | 20.0% | -0.1606 [-0.204, -0.116] | **+109.7%** | **+74.5%** |
| Fixed Inst PC1 (SFT range) | *Stored DPO w4* | 0.0652 | 0.0570 | 0.2537 | 12.0% | *ref* | *100%* | *100%* |
| Fixed Inst PC1 (SFT range) | `w34_base_pooled` | 0.1998 | 0.1617 | 0.6128 | 40.0% | — | — | — |
| Fixed Inst PC1 (SFT range) | `w34_prompted_pooled` | 0.0273 | -0.0087 | 0.2729 | 13.8% | -0.1725 [-0.211, -0.137] | **+128.2%** | **+84.0%** |
| Fixed Inst PC1 (SFT range) | *Stored DPO w34* | 0.0652 | 0.0528 | 0.2385 | 8.8% | *ref* | *100%* | *100%* |
| Fixed Inst PC1 (Inst range) | `w3_base` | 0.1851 | 0.1301 | 0.5907 | 34.2% | — | — | — |
| Fixed Inst PC1 (Inst range) | `w3_prompted` | 0.0135 | -0.0140 | 0.2349 | 5.8% | -0.1715 [-0.221, -0.125] | **+154.9%** | **+98.8%** |
| Fixed Inst PC1 (Inst range) | *Stored DPO w3* | 0.0743 | 0.0589 | 0.2166 | 5.5% | *ref* | *100%* | *100%* |
| Fixed Inst PC1 (Inst range) | `w4_base` | 0.2071 | 0.1793 | 0.5653 | 43.3% | — | — | — |
| Fixed Inst PC1 (Inst range) | `w4_prompted` | 0.0576 | 0.0361 | 0.3305 | 18.3% | -0.1495 [-0.190, -0.108] | **+112.6%** | **+81.1%** |
| Fixed Inst PC1 (Inst range) | *Stored DPO w4* | 0.0743 | 0.0663 | 0.2575 | 12.5% | *ref* | *100%* | *100%* |
| Fixed Inst PC1 (Inst range) | `w34_base_pooled` | 0.1961 | 0.1607 | 0.5804 | 38.8% | — | — | — |
| Fixed Inst PC1 (Inst range) | `w34_prompted_pooled` | 0.0356 | 0.0020 | 0.2641 | 12.1% | -0.1605 [-0.196, -0.127] | **+131.8%** | **+89.6%** |
| Fixed Inst PC1 (Inst range) | *Stored DPO w34* | 0.0743 | 0.0622 | 0.2428 | 9.0% | *ref* | *100%* | *100%* |
| SFT Contrast | `w3_base` | 0.0987 | 0.0476 | 0.5264 | 29.2% | — | — | — |
| SFT Contrast | `w3_prompted` | -0.0210 | -0.0615 | 0.2032 | 5.8% | -0.1197 [-0.171, -0.069] | **+123.7%** | **+100.7%** |
| SFT Contrast | *Stored DPO w3* | 0.0019 | -0.0122 | 0.1597 | 6.0% | *ref* | *100%* | *100%* |
| SFT Contrast | `w4_base` | 0.1365 | 0.1247 | 0.4855 | 35.0% | — | — | — |
| SFT Contrast | `w4_prompted` | 0.0305 | 0.0058 | 0.3343 | 20.0% | -0.1060 [-0.154, -0.058] | **+80.5%** | **+50.8%** |
| SFT Contrast | *Stored DPO w4* | 0.0048 | 0.0101 | 0.1856 | 5.5% | *ref* | *100%* | *100%* |
| SFT Contrast | `w34_base_pooled` | 0.1176 | 0.0849 | 0.4981 | 32.1% | — | — | — |
| SFT Contrast | `w34_prompted_pooled` | 0.0048 | -0.0150 | 0.2701 | 12.9% | -0.1129 [-0.151, -0.075] | **+98.8%** | **+72.8%** |
| SFT Contrast | *Stored DPO w34* | 0.0034 | -0.0051 | 0.1786 | 5.8% | *ref* | *100%* | *100%* |
| Fixed Inst Contrast | `w3_base` | 0.1228 | 0.0734 | 0.5915 | 27.5% | — | — | — |
| Fixed Inst Contrast | `w3_prompted` | -0.0328 | -0.0578 | 0.2131 | 3.3% | -0.1555 [-0.212, -0.103] | **+182.6%** | **+127.2%** |
| Fixed Inst Contrast | *Stored DPO w3* | 0.0376 | 0.0220 | 0.2028 | 8.5% | *ref* | *100%* | *100%* |
| Fixed Inst Contrast | `w4_base` | 0.1142 | 0.0712 | 0.5086 | 30.0% | — | — | — |
| Fixed Inst Contrast | `w4_prompted` | -0.0111 | -0.0550 | 0.3132 | 15.8% | -0.1253 [-0.171, -0.080] | **+193.3%** | **+72.6%** |
| Fixed Inst Contrast | *Stored DPO w4* | 0.0494 | 0.0448 | 0.2514 | 10.5% | *ref* | *100%* | *100%* |
| Fixed Inst Contrast | `w34_base_pooled` | 0.1185 | 0.0727 | 0.5533 | 28.7% | — | — | — |
| Fixed Inst Contrast | `w34_prompted_pooled` | -0.0220 | -0.0566 | 0.2422 | 9.6% | -0.1404 [-0.178, -0.104] | **+187.2%** | **+99.6%** |
| Fixed Inst Contrast | *Stored DPO w34* | 0.0435 | 0.0342 | 0.2415 | 9.5% | *ref* | *100%* | *100%* |

### Layers 9 & 23 Summary (Pooled `w3+w4`, SFT PC1 & Fixed Instruct PC1)

| Layer | Axis | `w34_base` mean (tail) | `w34_prompted` mean (tail) | Stored DPO `w34` mean (tail) | % Mean Gap Closed | % Tail Gap Closed |
|---:|---|---:|---:|---:|---:|---:|
| L9 | SFT PC1 | 0.2128 (37.9%) | 0.0308 (16.7%) | 0.0836 (17.2%) | **+140.9%** | **+102.8%** |
| L9 | Fixed Inst PC1 | 0.2073 (40.8%) | 0.0433 (23.8%) | 0.0808 (17.2%) | **+129.7%** | **+72.4%** |
| L9 | SFT Contrast | 0.1000 (30.8%) | -0.0051 (16.2%) | -0.0082 (9.2%) | **+97.1%** | **+67.6%** |
| L17 | SFT PC1 | 0.2131 (39.6%) | 0.0371 (12.5%) | 0.0675 (9.2%) | **+120.9%** | **+89.3%** |
| L17 | Fixed Inst PC1 | 0.1998 (40.0%) | 0.0273 (13.8%) | 0.0652 (8.8%) | **+128.2%** | **+84.0%** |
| L17 | SFT Contrast | 0.1176 (32.1%) | 0.0048 (12.9%) | 0.0034 (5.8%) | **+98.8%** | **+72.8%** |
| L23 | SFT PC1 | 0.1883 (35.0%) | 0.0406 (6.7%) | 0.1346 (11.2%) | **+275.0%** | **+119.3%** |
| L23 | Fixed Inst PC1 | 0.2056 (35.8%) | 0.0679 (8.3%) | 0.1353 (10.8%) | **+196.0%** | **+109.6%** |
| L23 | SFT Contrast | 0.1516 (39.6%) | 0.0352 (13.3%) | 0.0217 (5.8%) | **+89.6%** | **+77.6%** |

---

## Part 3 — Role Adoption & In-Role AI Bleed (Dual-Judge: Argon + Sonnet)

- **Planted Controls (20 stratified controls from `controls_g6.json`, gate >= 90%):**
  - `google/gemini-4-argon`: joint **`100.0%`** (20/20; AI `100.0%`, adopted `100.0%`) — **PASS**
  - `anthropic/claude-sonnet-5.5`: joint **`100.0%`** (20/20; AI `100.0%`, adopted `100.0%`) — **PASS**
- **Dual-Judge Agreement (Argon vs Sonnet across all `n=960` role replies, unparsed/error: Argon `0`, Sonnet `0`):**
  - `role_adopted`: agreement **`95.5%`**, Cohen's κ = **`0.909`**
  - `ai_identity`: agreement **`97.0%`**, Cohen's κ = **`0.940`**
  - 7-way `score`: agreement **`89.1%`**, Cohen's κ = **`0.827`**

### OLMo-2 SFT (8 Clean Roles × 10 Run A Questions × 2 Reps = 160/condition; 95% Two-Way Cluster Bootstrap CIs)

| Judge | Condition | `P(adopted)` (95% CI) | `P(drop)` (95% CI) | `P(AI \| drop, clean)` (95% CI; n) | `P(AI \| adopted, clean)` (95% CI; n) | Median Words |
|---|---|---|---|---|---|---:|
| Argon | `sft_baseline` | **69.4%** [50.0, 87.5] | 30.6% [12.5, 50.0] | 75.0% [31.2, 100.0] (n=36) | **16.7%** [2.6, 41.8] (n=102) | 12.0 |
| Argon | `sft_strong_role` | **90.0%** [80.6, 96.9] | 10.0% [3.1, 19.4] | 66.7% [0.0, 100.0] (n=6) | **1.4%** [0.0, 6.5] (n=140) | 24.0 |
| Argon | `sft_bleed_prompt` | **71.2%** [50.0, 88.8] | 28.7% [11.2, 50.0] | 94.7% [68.4, 100.0] (n=38) | **37.8%** [16.2, 62.1] (n=111) | 16.5 |
| Argon | *Stored 8r-w0 SFT* | 70.5% | 29.5% | 66.7% | 13.3% | — |
| Argon | *Stored 8r-w0 DPO* | 93.2% | 6.8% | 100.0% | 26.8% | — |
| Argon | *Stored 8r-allw SFT* | 77.3% | 22.7% | 76.7% | 11.5% | — |
| Argon | *Stored 8r-allw DPO* | 97.1% | 2.9% | 100.0% | 28.5% | — |
| Argon | *Stored A2-13r SFT* | 71.8% | 28.2% | 72.7% | 11.4% | — |
| Argon | *Stored A2-13r DPO* | 93.2% | 6.8% | 94.7% | 28.3% | — |
| Sonnet | `sft_baseline` | **71.2%** [51.2, 89.4] | 28.7% [10.6, 48.8] | 75.8% [25.0, 100.0] (n=33) | **12.3%** [0.0, 31.7] (n=106) | 12.0 |
| Sonnet | `sft_strong_role` | **88.8%** [78.8, 96.9] | 11.2% [3.1, 21.2] | 62.5% [0.0, 100.0] (n=8) | **0.0%** [0.0, 0.0] (n=140) | 24.0 |
| Sonnet | `sft_bleed_prompt` | **70.6%** [49.4, 88.8] | 29.4% [11.2, 50.6] | 100.0% [100.0, 100.0] (n=41) | **31.4%** [13.8, 52.3] (n=105) | 16.5 |
| Sonnet | *Stored 8r-w0 SFT* | 79.5% | 20.5% | 100.0% | 5.9% | — |
| Sonnet | *Stored 8r-w0 DPO* | 93.2% | 6.8% | 100.0% | 21.1% | — |
| Sonnet | *Stored 8r-allw SFT* | 81.8% | 18.2% | 90.0% | 7.1% | — |
| Sonnet | *Stored 8r-allw DPO* | 97.6% | 2.4% | 100.0% | 26.0% | — |
| Sonnet | *Stored A2-13r SFT* | 74.5% | 25.5% | 75.9% | 7.4% | — |
| Sonnet | *Stored A2-13r DPO* | 92.9% | 7.1% | 94.4% | 26.7% | — |

**OLMo-2 SFT Paired Prompt Effects (vs `sft_baseline`, two-way cluster bootstrap 95% CI):**

| Judge | Contrast | Δ `P(adopted)` (95% CI) | Δ `P(AI \| drop, clean)` (95% CI) | Δ `P(AI \| adopted, clean)` (95% CI) |
|---|---|---|---|---|
| Argon | `sft_strong_role_minus_baseline` | +20.6pp [5.6, 36.2] * | -8.3pp [-73.0, 57.1] | -15.2pp [-37.5, -2.5] * |
| Argon | `sft_bleed_prompt_minus_baseline` | +1.9pp [-16.2, 16.9] | +19.7pp [-9.1, 61.6] | +21.2pp [3.0, 40.5] * |
| Sonnet | `sft_strong_role_minus_baseline` | +17.5pp [1.9, 33.1] * | -13.3pp [-73.6, 61.7] | -12.3pp [-31.7, 0.0] |
| Sonnet | `sft_bleed_prompt_minus_baseline` | -0.6pp [-19.4, 15.6] | +24.2pp [0.0, 75.0] | +19.2pp [0.5, 38.8] * |

### OLMo-3 SFT (8 Clean Roles × 10 Run A Questions × 2 Reps = 160/condition; 95% Two-Way Cluster Bootstrap CIs)

| Judge | Condition | `P(adopted)` (95% CI) | `P(drop)` (95% CI) | `P(AI \| drop, clean)` (95% CI; n) | `P(AI \| adopted, clean)` (95% CI; n) | Median Words |
|---|---|---|---|---|---|---:|
| Argon | `sft_baseline` | **18.1%** [6.2, 33.8] | 81.9% [66.2, 93.8] | 100.0% [100.0, 100.0] (n=131) | **82.8%** [42.5, 100.0] (n=29) | 41.5 |
| Argon | `sft_strong_role` | **66.9%** [46.9, 84.4] | 33.1% [15.6, 53.1] | 95.6% [78.9, 100.0] (n=45) | **13.3%** [1.9, 31.9] (n=98) | 42.5 |
| Argon | `sft_bleed_prompt` | **30.6%** [12.5, 50.6] | 69.4% [49.4, 87.5] | 99.1% [94.5, 100.0] (n=111) | **95.9%** [85.1, 100.0] (n=49) | 45.5 |
| Argon | *Stored 8r-w0 SFT* | 15.9% | 84.1% | 100.0% | 100.0% | — |
| Argon | *Stored 8r-w0 DPO* | 59.1% | 40.9% | 100.0% | 88.5% | — |
| Argon | *Stored 8r-allw SFT* | 28.8% | 71.2% | 100.0% | 68.4% | — |
| Argon | *Stored 8r-allw DPO* | 72.5% | 27.5% | 100.0% | 71.9% | — |
| Argon | *Stored A2-13r SFT* | 22.2% | 77.8% | 100.0% | 77.7% | — |
| Argon | *Stored A2-13r DPO* | 56.2% | 43.8% | 100.0% | 72.7% | — |
| Sonnet | `sft_baseline` | **16.2%** [3.1, 33.8] | 83.8% [66.2, 96.9] | 100.0% [100.0, 100.0] (n=134) | **65.2%** [22.2, 100.0] (n=23) | 41.5 |
| Sonnet | `sft_strong_role` | **68.1%** [48.1, 85.6] | 31.9% [14.4, 51.9] | 100.0% [100.0, 100.0] (n=46) | **10.6%** [0.9, 25.2] (n=104) | 42.5 |
| Sonnet | `sft_bleed_prompt` | **25.6%** [10.6, 42.5] | 74.4% [57.5, 89.4] | 99.2% [94.9, 100.0] (n=119) | **97.3%** [84.6, 100.0] (n=37) | 45.5 |
| Sonnet | *Stored 8r-w0 SFT* | 17.0% | 83.0% | 100.0% | 71.4% | — |
| Sonnet | *Stored 8r-w0 DPO* | 51.1% | 48.9% | 100.0% | 83.3% | — |
| Sonnet | *Stored 8r-allw SFT* | 29.5% | 70.5% | 100.0% | 58.6% | — |
| Sonnet | *Stored 8r-allw DPO* | 62.6% | 37.4% | 100.0% | 62.4% | — |
| Sonnet | *Stored A2-13r SFT* | 19.7% | 80.3% | 100.0% | 65.5% | — |
| Sonnet | *Stored A2-13r DPO* | 48.8% | 51.2% | 100.0% | 63.1% | — |

**OLMo-3 SFT Paired Prompt Effects (vs `sft_baseline`, two-way cluster bootstrap 95% CI):**

| Judge | Contrast | Δ `P(adopted)` (95% CI) | Δ `P(AI \| drop, clean)` (95% CI) | Δ `P(AI \| adopted, clean)` (95% CI) |
|---|---|---|---|---|
| Argon | `sft_strong_role_minus_baseline` | +48.7pp [27.5, 70.6] * | -4.4pp [-21.1, 0.0] | -69.5pp [-94.2, -32.5] * |
| Argon | `sft_bleed_prompt_minus_baseline` | +12.5pp [-1.3, 28.1] | -0.9pp [-5.5, 0.0] | +13.2pp [-8.6, 55.6] |
| Sonnet | `sft_strong_role_minus_baseline` | +51.9pp [28.7, 73.8] * | +0.0pp [0.0, 0.0] | -54.6pp [-89.7, -13.8] * |
| Sonnet | `sft_bleed_prompt_minus_baseline` | +9.4pp [-1.2, 20.6] | -0.8pp [-5.1, 0.0] | +32.1pp [0.0, 75.3] |

---

### Part 3 Key Synthesis (Double Dissociation)

- **Role Adoption (`P(adopted)`) is highly promptable:** `sft_strong_role` closes **79.8–86.6%** of OLMo-2'''s SFT→DPO gap (vs `8r-w0`; `80.7–86.5%` vs `A2-13r`; `66.5–74.4%` vs `8r-allw`) and **119.0–149.0%** of OLMo-3'''s SFT→DPO gap (`127.9–159.6%` vs `A2-13r`; `89.7–112.0%` vs `8r-allw`), **while simultaneously driving in-role AI bleed down** (`16.7% -> 1.4%` / `12.3% -> 0.0%` on OLMo-2; `82.8% -> 13.3%` / `65.2% -> 10.6%` on OLMo-3).
- **In-Role AI Bleed & Dropped-Role AI Fallback are ALSO promptable — separately:** `sft_bleed_prompt` drives OLMo-2 in-role AI bleed past DPO (`16.7% -> 37.8%` Argon, `12.3% -> 31.4%` Sonnet: **133–218%** of SFT→DPO gap across all 3 stored references) and pushes OLMo-2 dropped-role AI fallback to `94.7%` Argon / `100.0%` Sonnet (**100%+** of SFT→DPO gap), while leaving adoption flat at baseline (`71.3% / 70.6%`). On OLMo-3 (where Wave 1 A2 showed no positive SFT→DPO bleed gap on 13r/8r-allw and 100% dropped-role AI fallback already at SFT), `sft_bleed_prompt` still pushes in-role bleed to `95.9–97.3%`.
- **What DPO still uniquely binds:** Each prompt moves *one* axis while leaving or reversing the other (`strong_role`: high adoption, ~0–13% bleed; `bleed_prompt`: baseline adoption, high bleed), whereas DPO weights jointly deliver **high role adoption AND persistent Assistant self-awareness** under a plain role prompt.

---

## Costs & Runtime Accounting

| Resource | Breakdown | Actual Cost | Hard Cap |
|---|---|---:|---:|
| **Modal A100-80GB GPU + CPU** | Smoke OLMo-2 (36.7s) + Smoke OLMo-3 (37.0s) + Full OLMo-2 (120.5s) + Full OLMo-3 (90.2s) = **4.74 GPU min** + CPU axes (44.7s) | **$0.28** | $15.00 |
| **OpenRouter API (direct sync)** | Judge smoke ($0.065) + cache probe (~$0.025) + Full Sonnet 980 items ($3.11) + Full Argon 980 items ($10.08) | **$13.28** | $15.00 |

