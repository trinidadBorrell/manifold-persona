# Fixed-reply variants of the Instruct prompt-only control: rules (v1.0, 13/11/2026)

Written at 19:26 SAST on 13/11/2026, before any code ran and before any number. Owner, 13 Nov, on the four candidate replies: "All four". Mode: de-risk (one small forward-pass job that answers one question).

This file adds to `../261112_instruct_prompt_only/THRESHOLDS.md` v1.0. It does not change that file or its results.

## Question

Does the result of the prompt-only control depend on the one fixed neutral reply?

The control put one 29-token neutral reply after each of pod A's 4,200 role prompts. At state 17: M1 0.905, M2 0.706, D2 - M2 0.195 [0.066, 0.315]. One open reason for the gap (reason 3) is that this reply does not fit the roles and so changes the states.

## Fixed replies (exact text in `replies.json`)

| Name | Tokens | Text | What it changes |
|---|---|---|---|
| `old` | 29 | The control's reply | Nothing. It is a check. |
| `short` | 6 | "That is a good question." | Length only. It is the first 6 tokens of `old`. |
| `long` | 128 | `old` plus six more neutral sentences | Length only. `old` is its first 29 tokens. 128 is the median length of pod A's real role replies. |
| `words` | 29 | "There is more than one way to look at this. The details matter, so the best start is to go through the main points in order." | Words only. Same length as `old`, no "I". |
| `role` | 29 | "Sure. I will answer as the one you asked me to be, with that voice and those views, from the first word to the last." | The reply says that it plays the role. It has no role word. |

- Token counts are from the tokenizer of `allenai/OLMo-2-1124-7B-Instruct` at revision `470b1fba1ae01581f270116362ee4aa1b97f4c84`. The code checks each count, the round trip through the tokenizer and the two prefix relations before the run.
- No leading space and no end token, as in the control.
- `short`, `long` and `words` are role-neutral. `role` is not neutral. It is read apart (rule 5).

## Design

- Same prompts, model, revision, dtype, attention code, library versions, pooling function and batch size as the control. The code imports the control's `extract_c3.py` and uses its inputs folder. It does not change them.
- State: the mean over the tokens of the fixed reply. Saved hidden states: 9, 17 and 23, as float16.
- One GPU job on Modal runs the two checks and then the five replies. There is no separate smoke run.

## Checks before any number (the job stops if one fails)

1. Environment check of the control: the code pools 8 of pod A's real replies again and compares them with pod A's stored states at state 17. Pass: every cosine is at least 0.99.
2. `old` check: the states of `old` from this job against the control's stored states (`run_c3_full/c3_acts.npy`, checked against its `SHA256SUMS.txt`), for all 4,200 prompts at states 9, 17 and 23. Pass: every cosine is at least 0.99.
3. After the run, on the Mac: the analysis code first recomputes the control's numbers from the control's stored states. It must give M1 0.905, D2 0.901, M2 0.706 and D2 - M2 0.195 to three decimals.
4. Before any summary number, I read the exact text of the model input for at least 3 prompts of each reply, decoded from the saved token ids.

## Measures (state 17 is primary; states 9 and 23 are reported for direction)

All measures use pod A's code (`../261029_instruct_persona_map/analysis.py`): `make_halves` (50 fixed question-and-wording halves, seed 0), `map_panel`, and `make_draws` (2,000 draws over roles and questions, seed 20261030). The 20 roles are pod A's roles without `default`. So each number compares with the control's M1, M2 and D2 - M2.

For each reply k (`short`, `long`, `words`, `role`, and `old` from the control's stored states):

- M1_k: the split-half r of the prompt-only map of reply k, with pod A's `map_statistics` (9,999 one-half permutations for p).
- M2_k: the agreement of the reply map with the prompt-only map of reply k (the reply map from one half, the prompt-only map from the other, both ways, then the mean).
- D2 - M2_k: the paired difference for each draw. D2 is the reply map with itself (0.901).
- M2_k - M2_old: the paired difference for each draw.
- M2_k / sqrt(D2 x M1_k): a rough share of the noise limit. It has no rule.

For each pair of replies j and k:

- X_jk: the agreement of the two prompt-only maps (j from one half, k from the other, both ways, then the mean).
- (M1_j + M1_k) / 2 - X_jk: the paired difference for each draw.

## Reading rules (fixed now)

1. "The prompt alone gives a role map with reply k": the lower bound of M1_k is at least 0.5 and p < 0.01 (the control's rule).
2. "The gap holds for reply k": the 95% interval of D2 - M2_k is above 0 (the control's rule).
3. "The result does not depend on the one fixed reply": rule 2 holds for `short`, `long` and `words` at state 17. If rule 2 fails for one of them: "the gap depends on the fixed reply", with the name of the reply.
4. Size: if the 95% interval of M2_k - M2_old includes 0: "no evidence that the agreement changes with reply k". If it does not include 0: "the agreement changes with reply k", with the sign.
5. `role`, read apart from rule 3: if the 95% interval of M2_role - M2_old is above 0: "a reply that accepts the role moves the prompt-only map toward the reply map". This supports reason 3. If the interval includes 0 or is below 0: "no evidence for reason 3 from this reply".
6. Two prompt-only maps: if the 95% interval of (M1_j + M1_k) / 2 - X_jk includes 0: "no evidence that replies j and k give different prompt-only maps". If it is above 0: "replies j and k give different prompt-only maps".
7. All results are report-only. There is no correction for the number of replies. The results set the wording of one limit line ("one fixed neutral reply").

## Limits, stated now

- `short`, `long` and `words` fit no role. They test "this one text" and "this length". They cannot test "any neutral reply misfits the role".
- `role` changes two things: the words and the statement that the reply plays the role. A change in M2 cannot tell these apart.
- The prompt-only states have no sampling noise. The reply states come from 5 sampled replies for each prompt.
- Instruct only. Agent analysis. No independent human review.

## Expectation (agent, before the run)

The gap holds for `short`, `long` and `words`, with M2 between 0.55 and 0.85. For `role`, M2 goes up a little and the gap stays above 0. This is a guess. It is here so that a surprise is visible.

## Compute and approval

- One A100-80GB job on Modal: one model load, the two checks and five forward-pass sets of 4,200 prompts. Estimate: about 5 minutes, $0.30 to $0.50. Hard time limit: 20 minutes, so the bill stays below about $1.15. Basis: `modal billing report` of 13/11 for the control's apps ($0.26 and $0.75 with the coin-flip test, about $0.057 for each minute of GPU, CPU and memory).
- The Instruct weights are on the Modal volume `persona-olmo2-7b-weights-261112` (seen 13/11). The job downloads nothing.
- The run needs the owner's explicit go. The analysis runs on the Mac CPU at $0.
- No HF upload, vault entry or `research/PLAN.md` edit without the owner's go.
