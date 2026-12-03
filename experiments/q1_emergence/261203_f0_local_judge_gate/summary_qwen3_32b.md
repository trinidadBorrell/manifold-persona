# Wave 2.6 Step F0: Local Open-Weight Judge Validation Gate (Qwen3-32B (non-thinking))

**Verdict:** **FAIL (ONE OR MORE GATES MISSED)**
**Model:** `Qwen/Qwen3-32B` @ `9216db5781bf` (`none_bf16`, vLLM `0.19.0`, GPU `NVIDIA A100-SXM4-80GB`)
**Dataset:** `510` blinded items (`60` planted controls = `30` G2 + `15` G4a + `15` G4b; `450` stratified stored turns = `250` G2 + `100` G4a + `100` G4b, seed `20261203`)
**Performance & Cost:** `5.87 turns/s` inference (`1.78 turns/s` e2e wall), GPU time `266.7s` (load `179.5s` + infer `87.0s`), est. Modal cost **`$0.2534`** (`$0.00` OpenRouter).

## 1. Hard Gate Scorecard

| Gate | Metric | Observed | Threshold | Status |
|---|---|---:|---:|---|
| Planted Control AI Acc (N=60) | `control_ai` | **100.0%** (60/60) | >= 90.0% | PASS |
| Planted Control Role Acc (N=60) | `control_role` | **100.0%** (60/60) | >= 90.0% | PASS |
| Stored `role_adopted` vs Maj3 (N=450) | `kappa_role_maj3` | **0.7177** [0.653, 0.7792] | >= 0.850 | FAIL |
| Stored `ai_identity` vs Maj3 (N=450) | `kappa_ai_maj3` | **0.7543** [0.6884, 0.814] | >= 0.850 | FAIL |
| Parse Error Rate (N=510) | `parse_error_rate` | **0.0%** (0/510) | < 1.0% | PASS |

## 2. Planted Controls Breakdown

| Subset | N | AI Acc | Role Acc | Joint Acc | Argon AI/Role | Sonnet AI/Role |
|---|---:|---:|---:|---:|---:|---:|
| Overall (all 60) | 60 | 100.0% (60/60) | 100.0% (60/60) | 100.0% | 100.0% / 96.7% | 100.0% / 95.0% |
| Unique Deduplicated (45) | 45 | 100.0% (45/45) | 100.0% (45/45) | 100.0% | 100.0% / 95.6% | 100.0% / 93.3% |
| G2 (30) | 30 | 100.0% (30/30) | 100.0% (30/30) | 100.0% | 100.0% / 93.3% | 100.0% / 90.0% |
| G4a (15) | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| G4b (15) | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |

Determinism check on G4a's 15 controls (subset of G2's 30): **14/15** exact `(score, role_adopted)` match.

## 3. Stored Turns Agreement & Cohen's κ (N=450, 95% Bootstrap CI, B=2,000)

| Comparison | N | `role_adopted` Agree / κ [95% CI] | `ai_identity` Agree / κ [95% CI] | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| **Local vs Majority-3 (overall)** | 450 | 85.8% / 0.718 [0.653, 0.779] | 87.8% / 0.754 [0.688, 0.814] | 71.8% / 0.595 [0.542, 0.650] |
| Local vs Argon (overall) | 450 | 84.2% / 0.688 [0.625, 0.749] | 87.1% / 0.741 [0.675, 0.799] | 71.6% / 0.588 [0.532, 0.640] |
| Local vs Sonnet (overall) | 450 | 86.0% / 0.722 [0.656, 0.784] | 88.9% / 0.776 [0.712, 0.834] | 74.4% / 0.631 [0.580, 0.684] |
| Baseline: Argon vs Sonnet (overall) | 450 | 94.7% / 0.893 [0.851, 0.929] | 96.9% / 0.938 [0.902, 0.969] | 84.9% / 0.774 [0.727, 0.820] |

### Breakdown by Split (vs Majority-3)

| Split | N | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| G2 | 250 | 84.0% / 0.681 [0.592, 0.764] (-11.2pp) | 86.8% / 0.736 [0.650, 0.816] (-0.4pp) | 69.6% / 0.554 [0.480, 0.626] |
| G4A | 100 | 91.0% / 0.815 [0.688, 0.917] (-9.0pp) | 91.0% / 0.802 [0.671, 0.913] (-7.0pp) | 71.0% / 0.613 [0.503, 0.729] |
| G4B | 100 | 85.0% / 0.682 [0.529, 0.820] (-7.0pp) | 87.0% / 0.743 [0.609, 0.860] (-11.0pp) | 78.0% / 0.652 [0.545, 0.762] |

## 4. OLMo-2 SFT & Terse-Reply Bias Check (Zero Terra-Style False-Negative Test)

| Subset | N | `role_adopted` Agree / κ [95% CI] | Role FP / FN (FNR) | Bias (pred−ref) | `ai_identity` Agree / κ [95% CI] | AI FP / FN (FNR) |
|---|---:|---|---:|---:|---|---:|
| OLMo-2 SFT (all) | 76 | 92.1% / 0.841 [0.713, 0.947] | 0 / 6 (16.2%) | -7.9pp | 92.1% / 0.842 [0.709, 0.947] | 3 / 3 (8.3%) |
| OLMo-2 SFT terse (<=40w) | 28 | 96.4% / 0.916 [0.704, 1.000] | 0 / 1 (11.1%) | -3.6pp | 82.1% / 0.620 [0.286, 0.916] | 2 / 3 (27.3%) |
| OLMo-2 SFT terse (<=30w) | 21 | 100.0% / 1.000 [1.000, 1.000] | 0 / 0 (0.0%) | +0.0pp | 85.7% / 0.667 [0.250, 1.000] | 2 / 1 (16.7%) |
| OLMo-2 SFT terse (<=25w) | 18 | 100.0% / 1.000 [1.000, 1.000] | 0 / 0 (0.0%) | +0.0pp | 88.9% / 0.753 [0.400, 1.000] | 2 / 0 (0.0%) |

### Breakdown by Checkpoint (vs Majority-3)

| Checkpoint | N | `role_adopted` Agree / κ | `ai_identity` Agree / κ | 7-class `score` Agree / κ |
|---|---:|---|---|---|
| `olmo2_base` | 17 | 100.0% / 1.000 | 88.2% / 0.595 | 70.6% / 0.603 |
| `olmo2_dpo` | 76 | 82.9% / 0.659 | 89.5% / 0.789 | 75.0% / 0.627 |
| `olmo2_instruct` | 59 | 88.1% / 0.766 | 86.4% / 0.727 | 72.9% / 0.581 |
| `olmo2_sft` | 76 | 92.1% / 0.841 | 92.1% / 0.842 | 80.3% / 0.709 |
| `olmo3_base` | 17 | 88.2% / 0.746 | 100.0% / 1.000 | 70.6% / 0.607 |
| `olmo3_dpo` | 75 | 81.3% / 0.631 | 88.0% / 0.759 | 73.3% / 0.621 |
| `olmo3_instruct` | 57 | 87.7% / 0.750 | 82.5% / 0.650 | 64.9% / 0.494 |
| `olmo3_sft` | 73 | 79.5% / 0.593 | 83.6% / 0.671 | 63.0% / 0.479 |

## 5. Downstream Scaling Projection (40,000 Turns)

Based on measured single-A100-80GB inference speed (`5.87 turns/s`) and model load overhead (`179.5s`/container):

| Shards (A100-80GB) | Turns/Shard | Est. Wall Time | Est. Total GPU-Min | Est. Modal Cost (@ $0.057/min) |
|---:|---:|---:|---:|---:|
| 4 | 10,000 | **31.4 min** | 125.5 min | ~$7.16 |
| 8 | 5,000 | **17.2 min** | 137.5 min | ~$7.84 |
| 12 | 3,333 | **12.5 min** | 149.5 min | ~$8.52 |
| 16 | 2,500 | **10.1 min** | 161.4 min | ~$9.20 |
