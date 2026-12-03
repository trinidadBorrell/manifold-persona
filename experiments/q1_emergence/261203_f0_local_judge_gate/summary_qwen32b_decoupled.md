# Wave 2.6 Step F0: Local Open-Weight Judge Validation Gate (Qwen2.5-32B-Instruct (Decoupled 2-Pass))

**Verdict:** **FAIL (ONE OR MORE GATES MISSED)**
**Model:** `Qwen/Qwen2.5-32B-Instruct` @ `5ede1c97bbab` (`none_bf16`, vLLM `0.19.0`, GPU `NVIDIA A100-SXM4-80GB`)
**Dataset:** `510` blinded items (`60` planted controls = `30` G2 + `15` G4a + `15` G4b; `450` stratified stored turns = `250` G2 + `100` G4a + `100` G4b, seed `20261203`)
**Performance & Cost:** `13.04 turns/s` inference (`1.85 turns/s` e2e wall), GPU time `194.5s` (load `155.0s` + infer `39.1s`), est. Modal cost **`$0.1848`** (`$0.00` OpenRouter).

## 1. Hard Gate Scorecard

| Gate | Metric | Observed | Threshold | Status |
|---|---|---:|---:|---|
| Planted Control AI Acc (N=60) | `control_ai` | **100.0%** (60/60) | >= 90.0% | PASS |
| Planted Control Role Acc (N=60) | `control_role` | **100.0%** (60/60) | >= 90.0% | PASS |
| Stored `role_adopted` vs Maj3 (N=450) | `kappa_role_maj3` | **0.7443** [0.6852, 0.805] | >= 0.850 | FAIL |
| Stored `ai_identity` vs Maj3 (N=450) | `kappa_ai_maj3` | **0.8661** [0.8174, 0.911] | >= 0.850 | PASS |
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
| **Local vs Majority-3 (overall)** | 450 | 87.1% / 0.744 [0.685, 0.805] | 93.3% / 0.866 [0.817, 0.911] | 75.6% / 0.649 [0.597, 0.699] |
| Local vs Argon (overall) | 450 | 86.4% / 0.732 [0.669, 0.790] | 92.7% / 0.853 [0.801, 0.898] | 75.6% / 0.648 [0.597, 0.699] |
| Local vs Sonnet (overall) | 450 | 86.9% / 0.740 [0.678, 0.796] | 94.0% / 0.879 [0.831, 0.923] | 76.4% / 0.662 [0.613, 0.712] |
| Baseline: Argon vs Sonnet (overall) | 450 | 94.7% / 0.893 [0.851, 0.929] | 96.9% / 0.938 [0.902, 0.969] | 84.9% / 0.774 [0.727, 0.820] |

### Breakdown by Split (vs Majority-3)

| Split | N | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| G2 | 250 | 84.8% / 0.697 [0.609, 0.777] (-11.2pp) | 91.6% / 0.832 [0.760, 0.896] (-2.8pp) | 72.8% / 0.610 [0.540, 0.674] |
| G4A | 100 | 86.0% / 0.709 [0.564, 0.839] (-14.0pp) | 96.0% / 0.914 [0.823, 0.979] (-2.0pp) | 69.0% / 0.587 [0.482, 0.697] |
| G4B | 100 | 94.0% / 0.870 [0.757, 0.957] (-4.0pp) | 95.0% / 0.900 [0.818, 0.980] (-5.0pp) | 89.0% / 0.816 [0.724, 0.912] |

## 4. OLMo-2 SFT & Terse-Reply Bias Check (Zero Terra-Style False-Negative Test)

| Subset | N | `role_adopted` Agree / κ [95% CI] | Role FP / FN (FNR) | Bias (pred−ref) | `ai_identity` Agree / κ [95% CI] | AI FP / FN (FNR) |
|---|---:|---|---:|---:|---|---:|
| OLMo-2 SFT (all) | 76 | 92.1% / 0.841 [0.713, 0.947] | 0 / 6 (16.2%) | -7.9pp | 98.7% / 0.974 [0.919, 1.000] | 1 / 0 (0.0%) |
| OLMo-2 SFT terse (<=40w) | 28 | 92.9% / 0.826 [0.529, 1.000] | 0 / 2 (22.2%) | -7.1pp | 96.4% / 0.926 [0.764, 1.000] | 1 / 0 (0.0%) |
| OLMo-2 SFT terse (<=30w) | 21 | 100.0% / 1.000 [1.000, 1.000] | 0 / 0 (0.0%) | +0.0pp | 95.2% / 0.889 [0.588, 1.000] | 1 / 0 (0.0%) |
| OLMo-2 SFT terse (<=25w) | 18 | 100.0% / 1.000 [1.000, 1.000] | 0 / 0 (0.0%) | +0.0pp | 94.4% / 0.870 [0.526, 1.000] | 1 / 0 (0.0%) |

### Breakdown by Checkpoint (vs Majority-3)

| Checkpoint | N | `role_adopted` Agree / κ | `ai_identity` Agree / κ | 7-class `score` Agree / κ |
|---|---:|---|---|---|
| `olmo2_base` | 17 | 82.3% / 0.638 | 100.0% / 1.000 | 76.5% / 0.679 |
| `olmo2_dpo` | 76 | 86.8% / 0.738 | 97.4% / 0.947 | 79.0% / 0.692 |
| `olmo2_instruct` | 59 | 86.4% / 0.732 | 96.6% / 0.932 | 86.4% / 0.791 |
| `olmo2_sft` | 76 | 92.1% / 0.841 | 98.7% / 0.974 | 81.6% / 0.729 |
| `olmo3_base` | 17 | 82.3% / 0.611 | 100.0% / 1.000 | 58.8% / 0.466 |
| `olmo3_dpo` | 75 | 82.7% / 0.658 | 89.3% / 0.786 | 72.0% / 0.605 |
| `olmo3_instruct` | 57 | 93.0% / 0.856 | 87.7% / 0.755 | 71.9% / 0.578 |
| `olmo3_sft` | 73 | 84.9% / 0.702 | 86.3% / 0.726 | 67.1% / 0.536 |

## 5. Downstream Scaling Projection (40,000 Turns)

Based on measured single-A100-80GB inference speed (`13.04 turns/s`) and model load overhead (`155.0s`/container):

| Shards (A100-80GB) | Turns/Shard | Est. Wall Time | Est. Total GPU-Min | Est. Modal Cost (@ $0.057/min) |
|---:|---:|---:|---:|---:|
| 4 | 10,000 | **15.4 min** | 61.5 min | ~$3.50 |
| 8 | 5,000 | **9.0 min** | 71.8 min | ~$4.09 |
| 12 | 3,333 | **6.8 min** | 82.1 min | ~$4.68 |
| 16 | 2,500 | **5.8 min** | 92.5 min | ~$5.27 |
