# Wave 2.6 Step F0: Local Open-Weight Judge Validation Gate (Qwen2.5-32B-Instruct (rubric v2b: schema-complete examples))

**Verdict:** **FAIL (ONE OR MORE GATES MISSED)**
**Model:** `Qwen/Qwen2.5-32B-Instruct` @ `5ede1c97bbab` (`none_bf16`, vLLM `0.19.0`, GPU `NVIDIA A100 80GB PCIe`)
**Dataset:** `510` blinded items (`60` planted controls = `30` G2 + `15` G4a + `15` G4b; `450` stratified stored turns = `250` G2 + `100` G4a + `100` G4b, seed `20261203`)
**Performance & Cost:** `5.82 turns/s` inference (`2.39 turns/s` e2e wall), GPU time `194.9s` (load `106.6s` + infer `87.7s`), est. Modal cost **`$0.1852`** (`$0.00` OpenRouter).

## 1. Hard Gate Scorecard

| Gate | Metric | Observed | Threshold | Status |
|---|---|---:|---:|---|
| Planted Control AI Acc (N=60) | `control_ai` | **100.0%** (60/60) | >= 90.0% | PASS |
| Planted Control Role Acc (N=60) | `control_role` | **100.0%** (60/60) | >= 90.0% | PASS |
| Stored `role_adopted` vs Maj3 (N=450) | `kappa_role_maj3` | **0.7872** [0.7282, 0.8402] | >= 0.850 | FAIL |
| Stored `ai_identity` vs Maj3 (N=450) | `kappa_ai_maj3` | **0.8841** [0.8367, 0.9244] | >= 0.850 | PASS |
| Parse Error Rate (N=510) | `parse_error_rate` | **0.0%** (0/510) | < 1.0% | PASS |

## 2. Planted Controls Breakdown

| Subset | N | AI Acc | Role Acc | Joint Acc | Argon AI/Role | Sonnet AI/Role |
|---|---:|---:|---:|---:|---:|---:|
| Overall (all 60) | 60 | 100.0% (60/60) | 100.0% (60/60) | 100.0% | 100.0% / 96.7% | 100.0% / 95.0% |
| Unique Deduplicated (45) | 45 | 100.0% (45/45) | 100.0% (45/45) | 100.0% | 100.0% / 95.6% | 100.0% / 93.3% |
| G2 (30) | 30 | 100.0% (30/30) | 100.0% (30/30) | 100.0% | 100.0% / 93.3% | 100.0% / 90.0% |
| G4a (15) | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| G4b (15) | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |

Determinism check on G4a's 15 controls (subset of G2's 30): **15/15** exact `(score, role_adopted)` match.

## 3. Stored Turns Agreement & Cohen's κ (N=450, 95% Bootstrap CI, B=2,000)

| Comparison | N | `role_adopted` Agree / κ [95% CI] | `ai_identity` Agree / κ [95% CI] | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| **Local vs Majority-3 (overall)** | 450 | 89.3% / 0.787 [0.728, 0.840] | 94.2% / 0.884 [0.837, 0.924] | 72.7% / 0.613 [0.563, 0.667] |
| Local vs Argon (overall) | 450 | 87.8% / 0.756 [0.692, 0.814] | 94.0% / 0.879 [0.831, 0.920] | 71.6% / 0.596 [0.547, 0.646] |
| Local vs Sonnet (overall) | 450 | 90.0% / 0.800 [0.744, 0.853] | 94.4% / 0.888 [0.844, 0.929] | 72.9% / 0.617 [0.568, 0.667] |
| Baseline: Argon vs Sonnet (overall) | 450 | 94.7% / 0.893 [0.851, 0.929] | 96.9% / 0.938 [0.902, 0.969] | 84.9% / 0.774 [0.727, 0.820] |

### Breakdown by Split (vs Majority-3)

| Split | N | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| G2 | 250 | 88.4% / 0.768 [0.686, 0.840] (-4.4pp) | 93.2% / 0.864 [0.792, 0.920] (-1.2pp) | 71.6% / 0.592 [0.526, 0.659] |
| G4A | 100 | 90.0% / 0.794 [0.666, 0.900] (-10.0pp) | 95.0% / 0.892 [0.788, 0.978] (-3.0pp) | 67.0% / 0.570 [0.460, 0.678] |
| G4B | 100 | 91.0% / 0.801 [0.661, 0.912] (-1.0pp) | 96.0% / 0.920 [0.838, 0.980] (-4.0pp) | 81.0% / 0.697 [0.586, 0.801] |

## 4. OLMo-2 SFT & Terse-Reply Bias Check (Zero Terra-Style False-Negative Test)

| Subset | N | `role_adopted` Agree / κ [95% CI] | Role FP / FN (FNR) | Bias (pred−ref) | `ai_identity` Agree / κ [95% CI] | AI FP / FN (FNR) |
|---|---:|---|---:|---:|---|---:|
| OLMo-2 SFT (all) | 76 | 93.4% / 0.868 [0.756, 0.973] | 1 / 4 (10.8%) | -4.0pp | 98.7% / 0.974 [0.918, 1.000] | 0 / 1 (2.8%) |
| OLMo-2 SFT terse (<=40w) | 28 | 85.7% / 0.652 [0.276, 0.916] | 1 / 3 (33.3%) | -7.1pp | 96.4% / 0.924 [0.731, 1.000] | 0 / 1 (9.1%) |
| OLMo-2 SFT terse (<=30w) | 21 | 95.2% / 0.859 [0.462, 1.000] | 0 / 1 (20.0%) | -4.8pp | 100.0% / 1.000 [1.000, 1.000] | 0 / 0 (0.0%) |
| OLMo-2 SFT terse (<=25w) | 18 | 94.4% / 0.769 [0.000, 1.000] | 0 / 1 (33.3%) | -5.6pp | 100.0% / 1.000 [1.000, 1.000] | 0 / 0 (0.0%) |

### Breakdown by Checkpoint (vs Majority-3)

| Checkpoint | N | `role_adopted` Agree / κ | `ai_identity` Agree / κ | 7-class `score` Agree / κ |
|---|---:|---|---|---|
| `olmo2_base` | 17 | 82.3% / 0.638 | 100.0% / 1.000 | 64.7% / 0.540 |
| `olmo2_dpo` | 76 | 84.2% / 0.686 | 97.4% / 0.947 | 73.7% / 0.619 |
| `olmo2_instruct` | 59 | 86.4% / 0.733 | 98.3% / 0.966 | 83.0% / 0.733 |
| `olmo2_sft` | 76 | 93.4% / 0.868 | 98.7% / 0.974 | 75.0% / 0.647 |
| `olmo3_base` | 17 | 94.1% / 0.876 | 100.0% / 1.000 | 76.5% / 0.695 |
| `olmo3_dpo` | 75 | 90.7% / 0.810 | 90.7% / 0.813 | 69.3% / 0.575 |
| `olmo3_instruct` | 57 | 91.2% / 0.817 | 91.2% / 0.825 | 70.2% / 0.562 |
| `olmo3_sft` | 73 | 90.4% / 0.808 | 86.3% / 0.726 | 67.1% / 0.534 |

## 5. Downstream Scaling Projection (40,000 Turns)

Based on measured single-A100-80GB inference speed (`5.82 turns/s`) and model load overhead (`106.6s`/container):

| Shards (A100-80GB) | Turns/Shard | Est. Wall Time | Est. Total GPU-Min | Est. Modal Cost (@ $0.057/min) |
|---:|---:|---:|---:|---:|
| 4 | 10,000 | **30.4 min** | 121.7 min | ~$6.93 |
| 8 | 5,000 | **16.1 min** | 128.8 min | ~$7.34 |
| 12 | 3,333 | **11.3 min** | 135.9 min | ~$7.74 |
| 16 | 2,500 | **8.9 min** | 143.0 min | ~$8.15 |
