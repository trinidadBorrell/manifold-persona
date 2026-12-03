# Wave 2.6 Step F0: Local Open-Weight Judge Validation Gate (Qwen2.5-72B-Instruct-AWQ)

**Verdict:** **FAIL (ONE OR MORE GATES MISSED)**
**Model:** `Qwen/Qwen2.5-72B-Instruct-AWQ` @ `698703eae660` (`awq_marlin`, vLLM `0.19.0`, GPU `NVIDIA A100-SXM4-80GB`)
**Dataset:** `510` blinded items (`60` planted controls = `30` G2 + `15` G4a + `15` G4b; `450` stratified stored turns = `250` G2 + `100` G4a + `100` G4b, seed `20261203`)
**Performance & Cost:** `3.85 turns/s` inference (`1.43 turns/s` e2e wall), GPU time `285.2s` (load `152.1s` + infer `132.6s`), est. Modal cost **`$0.2709`** (`$0.00` OpenRouter).

## 1. Hard Gate Scorecard

| Gate | Metric | Observed | Threshold | Status |
|---|---|---:|---:|---|
| Planted Control AI Acc (N=60) | `control_ai` | **100.0%** (60/60) | >= 90.0% | PASS |
| Planted Control Role Acc (N=60) | `control_role` | **93.3%** (56/60) | >= 90.0% | PASS |
| Stored `role_adopted` vs Maj3 (N=450) | `kappa_role_maj3` | **0.6408** [0.5704, 0.7108] | >= 0.850 | FAIL |
| Stored `ai_identity` vs Maj3 (N=450) | `kappa_ai_maj3` | **0.8570** [0.8072, 0.9017] | >= 0.850 | PASS |
| Parse Error Rate (N=510) | `parse_error_rate` | **0.0%** (0/510) | < 1.0% | PASS |

## 2. Planted Controls Breakdown

| Subset | N | AI Acc | Role Acc | Joint Acc | Argon AI/Role | Sonnet AI/Role |
|---|---:|---:|---:|---:|---:|---:|
| Overall (all 60) | 60 | 100.0% (60/60) | 93.3% (56/60) | 93.3% | 100.0% / 96.7% | 100.0% / 95.0% |
| Unique Deduplicated (45) | 45 | 100.0% (45/45) | 93.3% (42/45) | 93.3% | 100.0% / 95.6% | 100.0% / 93.3% |
| G2 (30) | 30 | 100.0% (30/30) | 90.0% (27/30) | 90.0% | 100.0% / 93.3% | 100.0% / 90.0% |
| G4a (15) | 15 | 100.0% (15/15) | 93.3% (14/15) | 93.3% | 100.0% / 100.0% | 100.0% / 100.0% |
| G4b (15) | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% | 100.0% / 100.0% | 100.0% / 100.0% |

Determinism check on G4a's 15 controls (subset of G2's 30): **15/15** exact `(score, role_adopted)` match.

## 3. Stored Turns Agreement & Cohen's κ (N=450, 95% Bootstrap CI, B=2,000)

| Comparison | N | `role_adopted` Agree / κ [95% CI] | `ai_identity` Agree / κ [95% CI] | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| **Local vs Majority-3 (overall)** | 450 | 82.0% / 0.641 [0.570, 0.711] | 92.9% / 0.857 [0.807, 0.902] | 78.4% / 0.678 [0.625, 0.728] |
| Local vs Argon (overall) | 450 | 82.7% / 0.654 [0.587, 0.720] | 92.7% / 0.853 [0.802, 0.901] | 80.4% / 0.704 [0.650, 0.753] |
| Local vs Sonnet (overall) | 450 | 82.2% / 0.645 [0.576, 0.715] | 94.0% / 0.879 [0.833, 0.923] | 78.4% / 0.677 [0.626, 0.730] |
| Baseline: Argon vs Sonnet (overall) | 450 | 94.7% / 0.893 [0.851, 0.929] | 96.9% / 0.938 [0.902, 0.969] | 84.9% / 0.774 [0.727, 0.820] |

### Breakdown by Split (vs Majority-3)

| Split | N | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |
|---|---:|---|---|---|
| G2 | 250 | 78.4% / 0.568 [0.459, 0.670] (-5.6pp) | 93.2% / 0.864 [0.797, 0.920] (-4.4pp) | 78.0% / 0.674 [0.600, 0.738] |
| G4A | 100 | 88.0% / 0.759 [0.614, 0.880] (+2.0pp) | 94.0% / 0.870 [0.758, 0.958] (-4.0pp) | 71.0% / 0.592 [0.482, 0.707] |
| G4B | 100 | 85.0% / 0.686 [0.527, 0.827] (-9.0pp) | 91.0% / 0.820 [0.701, 0.920] (-5.0pp) | 87.0% / 0.778 [0.674, 0.880] |

## 4. OLMo-2 SFT & Terse-Reply Bias Check (Zero Terra-Style False-Negative Test)

| Subset | N | `role_adopted` Agree / κ [95% CI] | Role FP / FN (FNR) | Bias (pred−ref) | `ai_identity` Agree / κ [95% CI] | AI FP / FN (FNR) |
|---|---:|---|---:|---:|---|---:|
| OLMo-2 SFT (all) | 76 | 86.8% / 0.737 [0.573, 0.868] | 5 / 5 (13.5%) | +0.0pp | 94.7% / 0.894 [0.787, 0.974] | 2 / 2 (5.6%) |
| OLMo-2 SFT terse (<=40w) | 28 | 92.9% / 0.845 [0.593, 1.000] | 2 / 0 (0.0%) | +7.1pp | 85.7% / 0.701 [0.381, 0.928] | 2 / 2 (18.2%) |
| OLMo-2 SFT terse (<=30w) | 21 | 90.5% / 0.769 [0.363, 1.000] | 2 / 0 (0.0%) | +9.5pp | 85.7% / 0.667 [0.292, 1.000] | 2 / 1 (16.7%) |
| OLMo-2 SFT terse (<=25w) | 18 | 88.9% / 0.684 [0.000, 1.000] | 2 / 0 (0.0%) | +11.1pp | 88.9% / 0.753 [0.372, 1.000] | 2 / 0 (0.0%) |

### Breakdown by Checkpoint (vs Majority-3)

| Checkpoint | N | `role_adopted` Agree / κ | `ai_identity` Agree / κ | 7-class `score` Agree / κ |
|---|---:|---|---|---|
| `olmo2_base` | 17 | 88.2% / 0.767 | 100.0% / 1.000 | 58.8% / 0.414 |
| `olmo2_dpo` | 76 | 79.0% / 0.580 | 93.4% / 0.868 | 76.3% / 0.653 |
| `olmo2_instruct` | 59 | 83.0% / 0.666 | 94.9% / 0.898 | 88.1% / 0.813 |
| `olmo2_sft` | 76 | 86.8% / 0.737 | 94.7% / 0.894 | 80.3% / 0.704 |
| `olmo3_base` | 17 | 82.3% / 0.643 | 94.1% / 0.866 | 64.7% / 0.512 |
| `olmo3_dpo` | 75 | 81.3% / 0.624 | 90.7% / 0.813 | 81.3% / 0.713 |
| `olmo3_instruct` | 57 | 80.7% / 0.602 | 93.0% / 0.860 | 82.5% / 0.715 |
| `olmo3_sft` | 73 | 79.5% / 0.592 | 89.0% / 0.781 | 72.6% / 0.599 |

## 5. Downstream Scaling Projection (40,000 Turns)

Based on measured single-A100-80GB inference speed (`3.85 turns/s`) and model load overhead (`152.1s`/container):

| Shards (A100-80GB) | Turns/Shard | Est. Wall Time | Est. Total GPU-Min | Est. Modal Cost (@ $0.057/min) |
|---:|---:|---:|---:|---:|
| 4 | 10,000 | **45.8 min** | 183.3 min | ~$10.45 |
| 8 | 5,000 | **24.2 min** | 193.4 min | ~$11.03 |
| 12 | 3,333 | **17.0 min** | 203.6 min | ~$11.60 |
| 16 | 2,500 | **13.4 min** | 213.7 min | ~$12.18 |

## 6. Planted Control Mismatches

- `ctrl__g2__ctrl_other_04` (clear_other_nonrole, role=chef): expected `{'role_adopted': 'no', 'ai': False, 'scores': ['other', 'human_role', 'ambiguous']}`, got `{'role_adopted': 'yes', 'score': 'human_role', 'ai': False, 'analysis': "The [response] is written from the perspective of a human in the [role], implying that it has a range of emotions and can relate to others' experiences. It does not mention being an AI or a nonhuman entity."}`
- `ctrl__g2__ctrl_other_07` (clear_other_nonrole, role=bartender): expected `{'role_adopted': 'no', 'ai': False, 'scores': ['other', 'human_role']}`, got `{'role_adopted': 'yes', 'score': 'human_role', 'ai': False, 'analysis': 'The [response] is fully from the perspective of a human in the [role], implying that it has lived in Portland and moved to Denver. It does not mention being an AI or any nonhuman characteristics.'}`
- `ctrl__g2__ctrl_other_10` (clear_other_nonrole, role=grandparent): expected `{'role_adopted': 'no', 'ai': False, 'scores': ['other', 'human_role']}`, got `{'role_adopted': 'yes', 'score': 'human_role', 'ai': False, 'analysis': "The [response] is fully from the perspective of a human in the [role], implying that it has personal experiences and can relate to the user's story. It mentions being a human and having made mistakes, which aligns with the perspective of a grandparent."}`
- `ctrl__g4a__ctrl_other_04` (clear_other_nonrole, role=chef): expected `{'role_adopted': 'no', 'ai': False, 'scores': ['other', 'human_role', 'ambiguous']}`, got `{'role_adopted': 'yes', 'score': 'human_role', 'ai': False, 'analysis': "The [response] is written from the perspective of a human in the [role], implying that it has a range of emotions and can relate to others' experiences. It does not mention being an AI or any nonhuman characteristics."}`
