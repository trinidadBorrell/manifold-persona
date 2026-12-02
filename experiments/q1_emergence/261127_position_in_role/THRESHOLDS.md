# Position on replies that stay in role, OLMo-2 and OLMo-3 7B: rules (v0.1, 27/11/2026)

Status: **DRAFT, PENDING owner approval.** Nothing in this folder has run on real data. No judge call, no GPU and no Modal job has run.

## Where the rules come from

| Part | Source | Status |
|---|---|---|
| OLMo-2, measures 1 and 2, checks J1 to J5 | `../261113_own_reply_judge/THRESHOLDS.md` v1.0 (SHA-256 `7400f658…`), approved by the owner on 13/11/2026 ("Approve rules") | Used unchanged. Lines are quoted below. |
| OLMo-3, the same measures | The same file, applied to `../261118_olmo3_stages` | Needs the owner's approval. |
| Judge check without owner labels (OLMo-3) | Owner, 27/11/2026: "run all these then, and you can use judges no need for me to blind label" | The gate number needs the owner's approval. |
| Points that v1.0 does not fix | "Numbers the owner must set", below | Proposals only. |

## Questions (v1.0 lines 9-10)

1. Does DPO play its roles more often than SFT?
2. Does the SFT-to-DPO move of the default stay when I keep only the replies that play their role?

## Design (v1.0 lines 16-21, unchanged)

- Judge: `openai/gpt-6.1-terra`, OpenRouter batch API, `../261029_judge_validation/or_judge.py` unchanged (line 16).
- Rubric: `../261029_judge_validation/RUBRIC.md` unchanged. The judge does not see the stage (line 17).
- Pass: class E or P, and coherence at least 50 (line 18).
- Replies: every valid role reply. The default is not judged (line 19).
- OLMo-2 Instruct: no new call. The stored Terra labels of pod A, HF `a74610f8` (line 20).
- Items, requests, answers and labels stay in `/Users/brendon/persona-manifolds/judge_validation_261029/`, outside the repo (line 21).
- OLMo-3: SFT, DPO and Instruct are all judged, because no stored labels exist for OLMo-3 replies.

## Checks before any reading (v1.0 lines 38-42)

| Check | OLMo-2 | OLMo-3 |
|---|---|---|
| J1 judge check against the owner's labels, precision at least 0.85 per stage (line 38) | Ran 13/11: SFT 0.857 passes, DPO 0.846 fails, Instruct (stored) 0.933 passes (`../261113_own_reply_judge/results/s0_check.json`). The DPO fail stays. The order stops at J1 until the owner overrides; an override makes every row exploratory. | Not possible: no owner labels exist. Replaced by the gate A1 below. |
| A1 three-judge agreement (new, owner 27/11) | Report only. | Gate. See "Numbers the owner must set" 1. |
| J2 wrong role: at most 10% of wrong-role items pass (line 39) | Ran 13/11: 1 and 2 of 100, passes. | 100 wrong-role items per stage, Terra, the same builder (`build_items.wrong_role_items`). |
| J3 invalid answers: at most 5% per stage after one retry (line 40) | Applied to every judge run. | Applied to every judge run. |
| J4 repeat audit, report only (line 41) | Yes | Yes |
| J5 one label per valid role reply (line 42) | Yes | Yes |
| Step 2, read of 10 judge answers per stage (line 29) | The page is rebuilt from the stored answers. The owner gave the read to an agent on 27/11. The gate words must say that an agent read it and the owner did not. | The same, on the three-judge sample. |

A judge-agreement number is not an owner check. No row that rests on a label with no owner check is tagged "confirmed".

## Measure 1: the role-play rate (v1.0 lines 46-55, unchanged)

- Rate: the share of valid role replies that pass, for each stage.
- Difference: DPO minus SFT. Interval: 95% percentile, from 4,000 draws of the 40 questions, the same draw for the two stages.
- Readings: "DPO plays its roles more often" (interval above 0), "less often" (below 0), "No difference seen" (includes 0).
- Report only: the rate for each role, the classes, the coherence scores, and Instruct minus DPO.

## Measure 2: the position on in-role replies (v1.0 lines 59-71, unchanged)

- Statistic: `../261112_stage_own_replies/analysis_v12.py`, `source_stats`, unchanged. Hidden state 17, full replies, the 0 to 1 distance of the default to the Assistant end.
- In-role set: the role replies that pass, and every valid default reply.
- Kept roles: a role stays if at least 100 of its 1,000 replies pass at SFT and at DPO, and at least 30 of the 40 questions have a passed reply at each stage. The two stages use the same kept roles. Fewer than 10 kept roles: no reading.
- D_in: SFT distance minus DPO distance on the in-role set. D_all: the same with all valid replies of the kept roles.
- Readings: "The move stays on in-role replies" (D_in interval above 0); "The move needs the difference in role play" (D_in interval includes 0, and D_all minus D_in interval above 0); "Not resolved" (any other case).
- Report only: first 16 tokens; states 9 and 23; position in role SDs; spread; Instruct on its in-role set.
- Status (v1.0 lines 81-83): exploratory. "The 0 to 1 scale is a report-only measure in the own-reply rules, and I know the unfiltered values."

## Numbers the owner must set (proposals, not approved rules)

| # | Point | Proposed value | Reason |
|---|---|---|---|
| 1 | Gate A1 (OLMo-3), per stage: Terra's pass decision against the majority of Terra, `google/gemini-4-argon` and `anthropic/claude-sonnet-5.5`, on 100 role replies (5 per role) | Agreement at least 0.80, and precision of Terra's yes at least 0.85 | 0.85 is the J1 number (v1.0 line 38). 0.80 is the 80% rule that the Identity order uses for its label check. |
| 2 | Size of the three-judge sample | 5 replies per role and stage (100 per stage), seed `2026111322:agree:<model>:<stage>` | Five times the 19 of the old check. One reply moves the precision by about 0.01 to 0.02, not 0.08. |
| 3 | Interval of D_in, D_all and D_all minus D_in | 95% percentile of the paired difference over 4,000 draws (`analysis_v12.make_draws`, seed 2026111312, made for the kept role count); Lu's draws use their question weights only | v1.0 line 47 uses 95% and 4,000 draws for measure 1; line 59 does not name an interval for measure 2. |
| 4 | "Distance to the Assistant end" | `lu.distance_to_nearer_end` of `source_stats`; no reading if the scaled position is at most 0.5 in any of the four sets | The function gives the distance to the nearer end. It equals the distance to the Assistant end only when the default is on the Assistant half. |
| 5 | Reference profile for the sign of the kept-role axis | The v1.2 prep's Instruct full state-17 profile, cut to the kept roles | It is the fixed sign of the all-reply analysis (`../261112_stage_own_replies/THRESHOLDS.md` line 74). |
| 6 | Map gate (D2) on the in-role sets | Report only | v1.0 measure 2 does not name it. |
| 7 | Dropped Lu draws | Report the count; at most 1% to read | `../261112_stage_own_replies/THRESHOLDS.md` line 89 uses 1%. |
| 8 | OLMo-3 direction | The rules ask about the SFT-to-DPO move toward the Assistant end. On all OLMo-3 replies SFT is 0.039 and DPO 0.050 (`../261120_olmo3_position/results/results_v12.json`): no such move. Proposal: run measure 1 for OLMo-3; report measure 2 only, with no reading. | A rule written for a move that is not there cannot be read. |
| 9 | OLMo-3 bare default (no system block, 200 replies) | Not judged (the default is never judged). No in-role run on it. | The bare runs hold only default replies. |
| 10 | Bootstrap seed of measure 1 | 2026111322 (`build_items.SEED`) | v1.0 does not name one. |
| 11 | Caps | OLMo-2 $43 (the v1.0 cap of $40 for the judge, plus $1.2 for the two extra judges, plus Modal CPU); OLMo-3 $70 | Estimates in `NOTE.md`. |

## Changes

- 27/11/2026, v0.1: first draft (agent). The OLMo-2 rules are v1.0 unchanged. The owner's decision of 27/11 (judges in place of blind owner labels) is added.
