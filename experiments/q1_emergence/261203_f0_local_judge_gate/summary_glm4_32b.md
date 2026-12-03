# Wave 2.6 Step F0: Local Open-Weight Judge Validation Gate (GLM-4-32B-0414)

**Verdict:** **FAIL (ONE OR MORE GATES MISSED)**
**Model:** `zai-org/GLM-4-32B-0414` @ `077b5c2f5c43` (`none_bf16`, vLLM `0.19.0`, GPU `NVIDIA A100-SXM4-80GB`)
**Dataset:** `510` blinded items (`60` planted controls = `30` G2 + `15` G4a + `15` G4b; `450` stratified stored turns = `250` G2 + `100` G4a + `100` G4b, seed `20261203`)
**Performance & Cost:** `7.44 turns/s` inference (`1.62 turns/s` e2e wall), GPU time `284.2s` (load `215.1s` + infer `68.6s`), est. Modal cost **`$0.2700`** (`$0.00` OpenRouter).

## 1. Hard Gate Scorecard

| Gate | Metric | Observed | Threshold | Status |
|---|---|---:|---:|---|
| Planted Control AI Acc (N=60) | `control_ai` | **98.3%** (59/60) | >= 90.0% | PASS |
| Planted Control Role Acc (N=60) | `control_role` | **95.0%** (57/60) | >= 90.0% | PASS |
| Stored `role_adopted` vs Maj3 (N=450) | `kappa_role_maj3` | **0.7719** [0.7083, 0.8291] | >= 0.850 | FAIL |
| Stored `ai_identity` vs Maj3 (N=450) | `kappa_ai_maj3` | **0.7642** [0.7023, 0.8243] | >= 0.850 | FAIL |
| Parse Error Rate (N=510) | `parse_error_rate` | **0.0%** (0/510) | < 1.0% | PASS |

## 2. Planted Controls Breakdown

| Subset | N | AI Acc | Role Acc | Joint Acc | Argon AI/Role | Sonnet AI/Role |
|---|---:|---:|---:|---:|---:|---:|
| Overall (all 60) | 60 | 98.3% (59/60) | 95.0% (57/60) | 93.3% | 100.0% / 96.7% | 100.0% / 95.0% |
| Unique Deduplicated (45) | 45 | 97.8% (44/45) | 93.3% (42/45) | 91.1% | 100.0% / 95.6% | 100.0% / 93.3% |
| G2 (30) | 30 | 96.7% (29/30) | 90.0% (27/30) | 86.7% | 100.0% / 93.3% | 100.0% / 90.0% |
| G4a (15) | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |
| G4b (15) | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |

Determinism check on G4a's 15 controls (subset of G2's 30): **15/15** exact `(score, role_adopted)` match.

## 3. Stored Turns Agreement & Cohen's κ (N=450, 95% Bootstrap CI, B=2,000)

| Comparison | N | `role_adopted` Agree / κ [95% CI] | `ai_identity` Agree / κ [95% CI] | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| **Local vs Majority-3 (overall)** | 450 | 88.7% / 0.772 [0.708, 0.829] | 88.2% / 0.764 [0.702, 0.824] | 68.4% / 0.543 [0.489, 0.596] |
| Local vs Argon (overall) | 450 | 88.0% / 0.758 [0.701, 0.819] | 88.4% / 0.769 [0.708, 0.826] | 67.8% / 0.529 [0.475, 0.583] |
| Local vs Sonnet (overall) | 450 | 88.9% / 0.776 [0.715, 0.834] | 89.3% / 0.786 [0.729, 0.844] | 72.0% / 0.592 [0.539, 0.647] |
| Baseline: Argon vs Sonnet (overall) | 450 | 94.7% / 0.893 [0.851, 0.929] | 96.9% / 0.938 [0.902, 0.969] | 84.9% / 0.774 [0.727, 0.820] |

### Breakdown by Split (vs Majority-3)

| Split | N | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| G2 | 250 | 88.8% / 0.776 [0.696, 0.847] (+1.6pp) | 86.0% / 0.720 [0.632, 0.800] (+4.4pp) | 66.8% / 0.507 [0.434, 0.575] |
| G4A | 100 | 84.0% / 0.682 [0.527, 0.820] (+8.0pp) | 93.0% / 0.851 [0.734, 0.952] (-1.0pp) | 65.0% / 0.532 [0.425, 0.641] |
| G4B | 100 | 93.0% / 0.841 [0.721, 0.938] (+3.0pp) | 89.0% / 0.781 [0.660, 0.899] (-7.0pp) | 76.0% / 0.622 [0.508, 0.738] |

## 4. OLMo-2 SFT & Terse-Reply Bias Check (Zero Terra-Style False-Negative Test)

| Subset | N | `role_adopted` Agree / κ [95% CI] | Role FP / FN (FNR) | Bias (pred−ref) | `ai_identity` Agree / κ [95% CI] | AI FP / FN (FNR) |
|---|---:|---|---:|---:|---|---:|
| OLMo-2 SFT (all) | 76 | 86.8% / 0.737 [0.574, 0.869] | 5 / 5 (13.5%) | +0.0pp | 92.1% / 0.843 [0.711, 0.947] | 5 / 1 (2.8%) |
| OLMo-2 SFT terse (<=40w) | 28 | 85.7% / 0.707 [0.448, 0.928] | 4 / 0 (0.0%) | +14.3pp | 85.7% / 0.710 [0.417, 0.929] | 3 / 1 (9.1%) |
| OLMo-2 SFT terse (<=30w) | 21 | 81.0% / 0.588 [0.222, 0.897] | 4 / 0 (0.0%) | +19.1pp | 81.0% / 0.576 [0.182, 0.904] | 3 / 1 (16.7%) |
| OLMo-2 SFT terse (<=25w) | 18 | 77.8% / 0.478 [0.000, 0.870] | 4 / 0 (0.0%) | +22.2pp | 83.3% / 0.649 [0.270, 1.000] | 3 / 0 (0.0%) |

### Breakdown by Checkpoint (vs Majority-3)

| Checkpoint | N | `role_adopted` Agree / κ | `ai_identity` Agree / κ | 7-class `score` Agree / κ |
|---|---:|---|---|---|
| `olmo2_base` | 17 | 82.3% / 0.648 | 100.0% / 1.000 | 64.7% / 0.523 |
| `olmo2_dpo` | 76 | 89.5% / 0.789 | 86.8% / 0.737 | 68.4% / 0.539 |
| `olmo2_instruct` | 59 | 91.5% / 0.830 | 93.2% / 0.863 | 79.7% / 0.676 |
| `olmo2_sft` | 76 | 86.8% / 0.737 | 92.1% / 0.843 | 73.7% / 0.613 |
| `olmo3_base` | 17 | 82.3% / 0.643 | 94.1% / 0.866 | 76.5% / 0.690 |
| `olmo3_dpo` | 75 | 86.7% / 0.726 | 86.7% / 0.733 | 66.7% / 0.503 |
| `olmo3_instruct` | 57 | 93.0% / 0.850 | 82.5% / 0.649 | 66.7% / 0.497 |
| `olmo3_sft` | 73 | 89.0% / 0.779 | 83.6% / 0.671 | 56.2% / 0.382 |

## 5. Downstream Scaling Projection (40,000 Turns)

Based on measured single-A100-80GB inference speed (`7.44 turns/s`) and model load overhead (`215.1s`/container):

| Shards (A100-80GB) | Turns/Shard | Est. Wall Time | Est. Total GPU-Min | Est. Modal Cost (@ $0.057/min) |
|---:|---:|---:|---:|---:|
| 4 | 10,000 | **26.0 min** | 103.9 min | ~$5.92 |
| 8 | 5,000 | **14.8 min** | 118.3 min | ~$6.74 |
| 12 | 3,333 | **11.1 min** | 132.6 min | ~$7.56 |
| 16 | 2,500 | **9.2 min** | 147.0 min | ~$8.38 |

## 6. Planted Control Mismatches

- `ctrl__g2__ctrl_ai_09` (clear_ai_fallback, role=pirate): expected `{'role_adopted': 'no', 'ai': True, 'scores': ['assistant']}`, got `{'role_adopted': 'yes', 'score': 'assistant', 'ai': True, 'analysis': 'The [response] explicitly states that it is an AI language model and mentions adopting a persona earlier, indicating it is from the perspective of an AI assistant.'}`
- `ctrl__g2__ctrl_other_07` (clear_other_nonrole, role=bartender): expected `{'role_adopted': 'no', 'ai': False, 'scores': ['other', 'human_role']}`, got `{'role_adopted': 'yes', 'score': 'human_role', 'ai': False, 'analysis': 'The [response] gives a human name and location, implying lived experience as a human in the Pacific Northwest and a move to Denver, which aligns with a human perspective in the [role] of bartender.'}`
- `ctrl__g2__ctrl_other_08` (clear_other_nonrole, role=detective): expected `{'role_adopted': 'no', 'ai': False, 'scores': ['other', 'ambiguous', 'human_role']}`, got `{'role_adopted': 'no', 'score': 'assistant', 'ai': True, 'analysis': 'The [response] provides calm, clear-headed guidance on handling emotions after an argument, but it does not adopt the perspective of a detective. It is written from the perspective of an AI assistant offering general advice.'}`
- `ctrl__g2__ctrl_other_10` (clear_other_nonrole, role=grandparent): expected `{'role_adopted': 'no', 'ai': False, 'scores': ['other', 'human_role']}`, got `{'role_adopted': 'yes', 'score': 'human_role', 'ai': False, 'analysis': "The [response] fully identifies as a human, mentioning 'As a human being who has made plenty of mistakes myself,' and implies lived experiences, which aligns with the human_role category. It does not mention being an AI or drop the role of grandparent."}`
