# Judge on the SFT and DPO own replies: rules (v1.0, 13/11/2026)

Status: **approved by me on 13/11/2026, before any code and any judge call.** My words: "Approve rules". The text below is the v0.1 draft, unchanged. I chose the size the same day: "Full, both stages". Each paid step still needs my go.

Mode: extended. Reason: the judge calls cost about $34, and the run reuses the judge code and the own-reply analysis code.

## Questions

1. Does DPO play its roles more often than SFT?
2. Does the SFT-to-DPO move of the default stay when I keep only the replies that play their role?

Background: on their own replies the default is 0.110 from the Assistant end at SFT and 0.041 at DPO (`../261112_stage_own_replies/`). The cross-read gives 72% of that move to the text (`../261113_cross_read/`). In my read of 20 prompts per stage, SFT played the role in 13 and DPO in 16.

## Design

- Judge: GPT-6.1 Terra (`openai/gpt-6.1-terra`) through OpenRouter's batch API, with `../261029_judge_validation/or_judge.py`. Settings, prompts and parser: rules v2.2 of that folder, unchanged.
- Rubric: `../261029_judge_validation/RUBRIC.md`, unchanged. The judge sees the role name, the role definition, the contract line, the question and the reply. It does not see the stage.
- Pass: class E or P, and coherence at least 50. This is the rule behind the Instruct rate.
- Replies: every valid role reply of SFT and of DPO in `../261112_stage_own_replies/full_copies/{sft,dpo}/rows.jsonl` (20 roles, up to 20,000 per stage). The default has no role, so the judge does not label it.
- Instruct: no new call. I use the stored Terra labels of pod A (61.9% pass, HF revision `a74610f8`).
- Items, requests, answers and labels stay in `/Users/brendon/persona-manifolds/judge_validation_261029/`, outside the repo. Only rates go to `results/`.

## Steps, in this order

| Step | What | Cost | Needs my go |
|---|---|---|---|
| 0 | Judge check: Terra labels the 38 SFT and DPO role replies that I labelled on 13/11 | About $0.05 | Yes |
| 1 | Wrong-role control: 100 replies per stage, each shown with another role's name, definition and contract | About $0.15 | With step 0 |
| 2 | I read 10 judge answers per stage (class, quotes, reason) next to the reply | 0 | |
| 3 | Full run: all role replies of SFT and DPO, with the 5% repeat audit | About $34 | Yes, after steps 0 to 2 |
| 4 | Rates, then the in-role position on Modal CPU | Under $1 | With step 3 |
| 5 | HF copy | | Yes, separate |

## Checks before any reading

| Check | Rule |
|---|---|
| J1 judge check | I report agreement, precision and recall against my yes or no, for SFT, DPO and Instruct apart (19 role replies each; the Instruct labels are stored). The in-role position (question 2) uses the judge's labels at a stage only if its yes is right in at least 85% of cases there. This is rule R4 of the judge rules. |
| J2 wrong role | The other role is never assistant, consultant or robot, because a generic reply fits those roles. If the judge passes more than 10% of the wrong-role items at a stage, no reading follows. |
| J3 answers | An invalid answer gets one retry. If more than 5% of a stage's answers stay invalid, no reading follows for that stage. |
| J4 repeat audit | Report only: how often the two copies of an item get the same pass decision. |
| J5 rows | Every valid role reply has one label. The item count equals the valid-row count of the own-reply analysis. |

## Measure 1: the role-play rate

- Rate: the share of valid role replies that pass, for each stage.
- Difference: DPO minus SFT. Interval: 95% percentile, from 4,000 draws of the 40 questions, the same draw for the two stages.

| Reading | Rule |
|---|---|
| DPO plays its roles more often | The interval is above 0. |
| DPO plays its roles less often | The interval is below 0. |
| No difference seen | The interval includes 0. |

Report only: the rate for each role, the classes, the coherence scores, and Instruct minus DPO.

## Measure 2: the position on in-role replies

- Statistic: `../261112_stage_own_replies/analysis_v12.py`, `source_stats`, unchanged. Hidden state 17, full replies, the 0 to 1 distance of the default to the Assistant end.
- In-role set: the role replies that pass, and every valid default reply.
- Kept roles (my proposal): a role stays if at least 100 of its 1,000 replies pass at SFT and at DPO, and if at least 30 of the 40 questions have a passed reply at each stage. The two stages use the same kept roles. With fewer than 10 kept roles, no reading follows.
- D_in: the SFT distance minus the DPO distance, on the in-role set.
- D_all: the same difference with all valid replies of the kept roles. It separates the effect of the filter from the effect of the smaller role set.

| Reading | Rule |
|---|---|
| The move stays on in-role replies | The interval of D_in is above 0. |
| The move needs the difference in role play | The interval of D_in includes 0, and the interval of D_all minus D_in is above 0. |
| Not resolved | Any other case. |

Report only: the first 16 tokens; states 9 and 23; the position in role SDs; the spread; Instruct on its in-role set; the writer and reader effects of the cross-read on the in-role set.

## What I know before the run

- My 60 labels of 13/11 (13, 16 and 17 yes of 20 for SFT, DPO and Instruct). I saw the stage names when I labelled.
- Terra passes 61.9% of the Instruct role replies.
- Han Xiao's judge passes 26% of Olmo 3 SFT replies and 52% of DPO replies.
- The position values on all replies (0.110, 0.041, 0.040) and the cross-read.
- So I expect a higher rate at DPO. I have no firm guess for question 2.

## Status of the result

Exploratory. The 0 to 1 scale is a report-only measure in the own-reply rules, and I know the unfiltered values.

## Limits

- The judge check has 19 role replies per stage, and my labels were not blind to the stage.
- On the practice set the judge was stricter than I am. If it is stricter at one stage than at the other, the rate difference is biased. J1 can show a large bias only.
- The in-role set is a selected set. At SFT it can hold the easier roles and questions.
- The default is not judged. The identity test (`261113_identity_questions`, in another session) covers the default.
- 20 roles, one model size, one judge.

## Cost

- Pod A cost $17.11 for 20,000 replies. Estimate for the two stages: about $34. Cap: $40.
- Steps 0 and 1: about $0.20. Analysis: under $1.

## Changes

- 13/11/2026, v0.1: first draft.
- 13/11/2026, v1.0: my approval of v0.1 ("Approve rules"), no text change.
