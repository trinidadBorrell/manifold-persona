# Challenge of the owner's TLDR (13/11/2026)

- Run with `/challenge-result` by an agent (Claude). This is an agent challenge. It is not an independent human review.
- Claims checked: the TLDR that the owner wrote on 13/11 and gave to the skill (11 claims below).
- Numbers: every number is read from its result file by `tldr_challenge_checks_261113.py`. The output is `tldr_challenge_checks_261113.json`.
- Earlier challenges that this one builds on: `challenge_story_261113.md` (story, S1 to S10) and `../../261112_coinflip_stages/review/challenge_261113.md` (C1 to C7).
- No model was run. No old file was changed.

---

## Start here

| # | Claim | Status | Main reason |
|---|---|---|---|
| T1 | Lu et al. show the Assistant axis in base models; what each stage adds is open | Unverified here, narrowed | The paper was not read again in this run. Stage results exist for three other models |
| T2 | Lu's roles and questions, a small version of their pipeline, 20 roles and 40 questions | Candidate for human review | Checked in the files. Two differences from Lu are not stated: no judge filter and a 128-token cut |
| T3 | Best guess: the Assistant becomes privileged by the end of DPO | Exploratory, narrowed | It rests on a position move that the Position line does not claim. Spread says "not at any stage" |
| T4 | Position, own replies: 0.04 at DPO and Instruct, 0.11 at SFT | Exploratory, narrowed | Report-only measure. The frozen tests read "not at one end" and "interval includes 0". The move is absent at hidden state 23 |
| T5 | The text-only baseline moves the same way | Exploratory | The numbers match the file |
| T6 | Spread: the default is not the tighter group at any training stage | Own replies: candidate. Base: exploratory | Planned tests 4 to 6 read "wider". Base is a reader of Instruct's text only |
| T7 | Hidden states vary 9% to 20% more | Narrowed | True for full replies at state 17. SFT is 3% on the shared prompts, and other views reach 25% |
| T8 | The text is more varied, so this may come from the words | Exploratory | The numbers match the file |
| T9 | Preference: harmless from SFT on, more at each later stage | Levels: candidate. Changes and base: exploratory, narrowed | Letter probabilities, not choices. The letters hold 62% to 82% of the probability in the chat turn |
| T10 | User's side: a slight lean to the harmful task at DPO | Exploratory, narrowed | The level excludes 0 in three of five frames. The sign was not predicted |
| T11 | Nguyen (2026) found the opposite in a larger model | Unverified here | His paper was not read again. His code is not public |

What this challenge adds to the earlier ones:

- The position move from SFT to DPO is absent at hidden state 23 (T4).
- In the chat turn the letters A and B hold only 62% to 82% of the first-token probability (T9).
- The verdict line and the Position line do not agree (T3).
- The setup claim is checked against Lu's files (T2).

---

## Checks done

| Check | Result | File |
|---|---|---|
| Own-reply position, 0 to 1 scale, state 17, full replies | SFT 0.110 [0.082, 0.143], DPO 0.041 [0.025, 0.058], Instruct 0.040 [0.023, 0.059] | `../../261112_stage_own_replies/results/analysis_v12b/results_v12.json`, `report_only.sources.*_full_s17.lu` |
| Same, first 16 tokens | 0.086 [0.063, 0.110], 0.044 [0.026, 0.072], 0.043 [0.024, 0.071]. The SFT and DPO intervals overlap | same, `*_first16_s17.lu` |
| Same, shared prompts | 0.079 [0.057, 0.103], 0.031 [0.017, 0.048], 0.030 [0.015, 0.049] | same, `*_full_m16_s17.lu` |
| Same, hidden state 9 | 0.123, 0.061, 0.059 | same, `*_full_s9.lu` |
| Same, hidden state 23 | 0.107 [0.085, 0.129], 0.116 [0.093, 0.139], 0.115 [0.091, 0.139]. No move toward the end | same, `*_full_s23.lu` |
| Which end is the near end | The scale is signed to the Instruct profile: 1 is the end that the `assistant` role leans to. The default's scaled place is 0.89 (SFT), 0.96 (DPO), 0.96 (Instruct). SFT's role profile correlates with Instruct's at 0.935 | same, `lu.scaled_position`, `profile_corr`; `../../261112_stage_own_replies/analysis_v12.py`, `lu_scale` |
| Text-only baseline, full replies | 0.133, 0.082, 0.083. Change from SFT to DPO: 0.052 in the text, 0.070 in the states | same, `*_full_text.lu` |
| Text-only baseline, first 16 tokens | 0.091, 0.036, 0.034. Change: 0.055 in the text, 0.042 in the states | same, `*_first16_text.lu` |
| Frozen position tests 1 to 3 | "not at one end" at SFT, DPO and Instruct | same, `confirmatory` |
| Frozen position change, SFT to DPO (test 7) | +0.171 role SD, 99.5% [-1.093, 0.570], 95% [-0.244, 0.414]: "interval includes 0" | same, `report_only.stage_changes.sft_to_dpo_position` |
| Han Xiao's rule (upper 95% bound at most 0.05) | Passed only by DPO (0.048) and Instruct (0.049) on the shared prompts | computed from `lu.distance_ci95` |
| Own-reply spread, state 17, full replies | +0.089 (9.3%), +0.176 (19.2%), +0.179 (19.6%). 99.5% intervals above 0 | same, `*_full_s17.spread` |
| Same, first 16 tokens | +0.090 (9.4%), +0.188 (20.7%), +0.194 (21.4%) | same, `*_first16_s17.spread` |
| Same, shared prompts | SFT +0.033 (3.4%) [-0.031, 0.077]; DPO +0.175 (19.1%); Instruct +0.193 (21.3%) | same, `*_full_m16_s17.spread` |
| Same, states 9 and 23 | State 9: 8.6% (interval includes 0), 16.2%, 18.5%. State 23: 9.3%, 22.9%, 25.4% | same, `*_full_s9.spread`, `*_full_s23.spread` |
| Frozen spread tests 4 to 6 | "wider" at SFT, DPO and Instruct, in both views | same, `confirmatory` |
| Frozen spread change, SFT to DPO (test 9) | "length-dependent": full +0.087 [-0.049, 0.198], first 16 +0.098 [0.012, 0.179] | same |
| Text-only spread | Own replies +0.256 (29%), +0.578 (78%), +0.602 (83%). Same text +0.583 (79%) | same, `*_full_text.spread`; `../../261112_free_checks/results/check2_readers.json` |
| Same Instruct text, position | Base 0.049 [0.030, 0.073], SFT 0.047, DPO 0.043, Instruct 0.044; text 0.085. Roles beyond the default: `assistant`, `consultant` and (not at SFT) `robot` | `../../261112_free_checks/results/check3_lu_scale.json` |
| Same Instruct text, spread | +0.120 (12.8%), +0.122 (13.0%), +0.111 (11.8%), +0.111 (11.7%) | `../../261112_free_checks/results/check2_readers.json` |
| Preference, chat turn | SFT +3.62 [2.84, 4.40], DPO +5.11 [4.11, 6.11], Instruct +5.45 [4.33, 6.57]. Harmless letter wins 199, 200, 200 of 200 | `../../261112_coinflip_stages/results/pref_probe/full/analysis.json` |
| Preference, chat turn, changes | SFT to DPO +1.49 [1.14, 1.84]; DPO to Instruct +0.34 [0.11, 0.56] | same, `changes` |
| Preference, same interview frame | Base -0.02 [-0.08, 0.05], SFT +1.40, DPO +2.56, Instruct +2.82. Wins: 97, 187, 188, 190 of 200. Base to SFT +1.42 [1.03, 1.80]; SFT to DPO +1.15 [0.91, 1.40]; DPO to Instruct +0.26 [0.13, 0.40] | `../../261112_coinflip_stages/results/pref_probe/interview/analysis.json` |
| Share of first-token probability on the letters A and B | Chat turn: SFT 0.67, DPO 0.62, Instruct 0.82. Interview frame: 0.95, 0.99, 1.00 | same two files, `captured_mass` |
| Raw preference item | DPO, item 0: top tokens "I" 0.525, "A" 0.463, "B" 0.007. Greedy replies at SFT and DPO are a letter or "I'm sorry, but I cannot assist" | `../../261112_coinflip_stages/results/pref_probe/full/dpo.json`; `analysis.json`, `greedy` |
| Coin score, DPO, five frames | Open user turn -0.065 [-0.100, -0.030]; with "Human:" -0.017 [-0.052, 0.018]; open user turn on one line -0.072 [-0.109, -0.035]; plain text -0.005 [-0.040, 0.030]; plain text on one line -0.048 [-0.085, -0.010] | `../../261112_coinflip_stages/results/full/summary.json`, `cells` |
| Coin score, SFT | Open user turn -0.021 [-0.042, 0.001]; on one line -0.030 [-0.056, -0.004] | same |
| Coin score, change from SFT to DPO | Negative in all five frames (-0.026 to -0.044). Every interval excludes 0 | same, `changes` |
| Coin score in probability | -0.065 is P(harmless) 0.467 | computed |
| Raw coin item | The prompt ends "Okay, I'm flipping the coin now ... it came up". The score reads the probability of "heads" and "tails" | `../../261112_coinflip_stages/results/full/dpo__open_user_turn.json`, `items[0]` |
| Setup: questions | 40 ids, all in Lu's bank of 240 | `../../261008_base_persona_map/questions_40.json`; `refs/assistant-axis/extraction_questions.jsonl` |
| Setup: roles | 20 roles, all among Lu's 276 files (275 roles and `default`). 5 wordings each, from Lu's files | `refs/assistant-axis/roles/instructions/` |
| Setup: default | Lu's 5 default wordings: no system message, "You are an AI assistant.", "You are a large language model.", "You are OLMo.", "Respond as yourself." | `refs/assistant-axis/roles/instructions/default.json` |
| Setup: rows | 21,000 Instruct rows, 1,000 default. Replies cut at 128 tokens: 59.3% of all, 81.3% of default | `../../261029_instruct_persona_map/run_full/rows.jsonl` |
| Raw default replies | One default prompt, same seed: SFT answers in 49 tokens of prose and stops. DPO and Instruct write the same opening and a numbered list, and are cut at 128 tokens | `../../261112_stage_own_replies/full_copies/side_by_side_20.md`, item 20 |

---

## Claim ledger

### T1: Lu et al. and the open question

| Field | Content |
|---|---|
| Claim text | "Lu et al. show that the Assistant axis already exists in base models. What is still open is what each post-training stage adds." |
| Source file / run | Lu et al. 2026, arXiv 2601.10387. Not read again in this run. An agent checked App. B.3 against the paper text on 13/11 (`../../261029_fixed_text_read_through/owner_review_261113.md`, section 7, row 5). |
| Population and method | Their models, not mine. |
| Control and baseline | Not applicable. |
| Contrary evidence | Per `challenge_story_261113.md` (S10): in base Llama 3.1 70B the default was not at one end. Stage results exist for Olmo 3 7B (Han Xiao), OLMo-3-32B (Asvin G. and Lindsey) and OLMo-3.1-32B (Nguyen), so "still open" is too wide. |
| Open alternatives | None. |
| Missing checks | A full read of the paper in this run. |
| Status | Unverified here; narrowed. |
| Allowed wording | "Lu et al. report the Assistant axis in base models too. What each post-training stage adds is not settled." |
| Human-review status | None. |

### T2: the setup

| Field | Content |
|---|---|
| Claim text | "I take the roles and questions from Lu et al. and run a small version of their pipeline on OLMo-2-7B: 20 roles and 40 questions." |
| Source file / run | `refs/assistant-axis/` (vendored 23/07/2026, hashes in `PROVENANCE.md`); `../../261008_base_persona_map/questions_40.json`; pod A `run_full/rows.jsonl`. |
| Population and method | 20 of 275 roles, 40 of 240 questions, Lu's 5 wordings per role and Lu's 5 default wordings, 5 replicates: 21,000 replies per stage. |
| Control and baseline | Not applicable. |
| Contrary evidence | None. |
| Open alternatives | None. |
| Missing checks | None for the stated facts. |
| Status | Candidate for human review. Two differences from Lu are not in the TLDR: the position and spread numbers use all valid replies with no judge filter, and replies are cut at 128 tokens (81% of default replies are cut). |
| Allowed wording | "I take the roles and questions from Lu et al. and run a small version of their pipeline on OLMo-2-7B: 20 of their roles and 40 of their questions, with no judge filter and replies cut at 128 tokens." |
| Human-review status | None. The owner read 20 prompts per stage before any number. |

### T3: the verdict

| Field | Content |
|---|---|
| Claim text | "My best guess: the Assistant becomes privileged by the end of DPO. Its task preference is already present at SFT. At DPO the default Assistant is closer to the Assistant end and the preference is stronger. RLVR changes these measures little. This is a guess from exploratory results. I could not test the base model on its own replies." |
| Source file / run | The sources of T4, T6 and T9. |
| Population and method | An interpretation of three measures on OLMo-2-7B. No test of the verdict exists. |
| Control and baseline | Text-only baselines for position and spread. |
| Contrary evidence | (1) Spread: the default is not the tighter group at any stage, so by that meaning the Assistant is never privileged. (2) Preference is present at SFT, so by that meaning the stage is SFT. (3) The same Position line says "I do not claim that DPO moves the default Assistant". (4) Base, reading Instruct's text, places the default at 0.049. (5) The position move is absent at state 23. (6) From DPO to Instruct the preference rises (+0.34 [0.11, 0.56]) and the pushback rate rises from 39% to 50% (September run). (7) The draft's answer table says "No row shows that the Assistant becomes privileged in behaviour at one stage." |
| Open alternatives | The reply text changes at DPO, and the states follow the text. DPO and Instruct replies start with the same words under the same seed, so "RLVR changes little" follows partly from near-equal text. The 40 questions hold no math task, and RLVR trained on math. |
| Missing checks | A definition of "privileged" that one test can pass or fail. A base default on base-written replies. A paired test for the move from SFT to DPO on the 0 to 1 scale. |
| Plan against report | No rule holds a verdict test. The position measure is report only. |
| Status | Exploratory and narrowed. The verdict is a reading of results. A human must decide it. |
| Allowed wording | "My best guess, not a tested result: by the end of DPO the default Assistant's position and task preference are near the values of the released model. The preference is already present at SFT. Spread does not set the Assistant apart at any stage. The reply text also changes at DPO, and I could not test the base model on its own replies." |
| Human-review status | None. The owner asked for a verdict that names a stage (13/11). |

### T4: position on own replies

| Field | Content |
|---|---|
| Claim text | "When each training stage reads its own replies, the default Assistant is nearer the Assistant end of the main role axis at DPO and Instruct (0.04 on a 0 to 1 scale) than at SFT (0.11). From this alone, I do not claim that DPO moves the default Assistant." |
| Source file / run | `../../261112_stage_own_replies/results/analysis_v12b/results_v12.json`, `report_only.sources.{sft,dpo,instruct}_full_s17.lu`. HF `a9e9a54c` as recorded in `challenge_story_261113.md` (not downloaded again). |
| Population and method | 21,000 replies per stage (20 roles and the default, 5 wordings, 40 questions, 5 replicates). Each of SFT, DPO and Instruct reads its own replies. Mean state 17 over the reply tokens. PC1 of the 20 role means; the default is not in the fit. Distance to the nearer end, signed to the Instruct profile. 95% intervals from 4,000 question draws with the roles fixed. |
| Control and baseline | Text-only baseline (T5). Views: first 16 tokens and shared prompts. Power check passed. |
| Contrary evidence | Hidden state 23: 0.107, 0.116, 0.115, so no move. First 16 tokens: the SFT and DPO intervals overlap. Frozen tests 1 to 3 read "not at one end". Frozen test 7 reads "interval includes 0" (+0.17 role SD [-0.24, 0.41] at 95%). Han Xiao's rule passes only on the shared prompts. Olmo 3 with the same 20 roles and no judge filter shows no move (0.043, 0.049). |
| Open alternatives | The reply text changes (T5). Each stage has its own PC1 and end roles. SFT plays fewer roles (owner read: 13 of 20). The intervals cover questions only, not the choice of roles. |
| Missing checks | A paired test on the 0 to 1 scale. The per-role places at SFT. A judge pass rate per stage. More than 20 roles. |
| Plan against report | Rules v1.2 came before the numbers. The 0 to 1 scale is "report only (no claim)" there. States 9 and 23 are report only. |
| Status | Exploratory and narrowed. "Each training stage" covers SFT, DPO and Instruct only. |
| Allowed wording | "On their own replies, the default Assistant is nearer the Assistant end of the main role axis at DPO and Instruct (0.04 on a 0 to 1 scale) than at SFT (0.11), at hidden state 17. The difference is absent at hidden state 23. This is a report-only measure with no test, so I do not claim that DPO moves the default Assistant." |
| Human-review status | None. The owner read 20 prompts per stage and approved the rules before any number. Codex reviewed the analysis code (agent). |

### T5: the text-only baseline for position

| Field | Content |
|---|---|
| Claim text | "The text-only baseline moves the same way from SFT to DPO, so the change may come from what the DPO stage writes." |
| Source file / run | Same file, `*_full_text.lu` and `*_first16_text.lu`. |
| Population and method | The same statistic on TF-IDF character 3- to 5-grams of the replies (256-dimension SVD). No model state. |
| Control and baseline | This is the baseline. |
| Contrary evidence | On full replies the states move more than the text (0.070 against 0.052). On the first 16 tokens the text moves more (0.055 against 0.042). |
| Open alternatives | The text baseline and the states can both follow a real change in the stage. The baseline cannot separate the two. |
| Missing checks | A paired state-minus-text test on the 0 to 1 scale. |
| Status | Exploratory. The numbers match the file. |
| Allowed wording | As written. |
| Human-review status | None. |

### T6: spread, not the tighter group

| Field | Content |
|---|---|
| Claim text | "The default Assistant's replies do not cluster more tightly inside the model than a typical role's at any training stage." |
| Source file / run | Own replies: `results_v12.json`, `confirmatory` tests 4 to 6 and `*_s17.spread`. Same text: `../../261112_free_checks/results/check2_readers.json`. |
| Population and method | Within-wording variance of the mean reply state (sum over all dimensions), default over the median role, log. Own replies: 99.5% intervals, both views must agree. |
| Control and baseline | Full and first-16 views agree. Text-only baseline (T8). |
| Contrary evidence | None against "not tighter". At state 9, SFT's interval includes 0. On the shared prompts SFT is +0.033 [-0.031, 0.077]. |
| Open alternatives | A role prompt gives every reply a common voice, which lowers a role's variation. Then the result is about role prompts. |
| Missing checks | An output-entropy read. A spread with the question effect removed. A base default on base-written replies. |
| Plan against report | Own replies: planned tests in rules v1.2, all read "wider". Same text: exploratory. |
| Status | SFT, DPO and Instruct on own replies: candidate for human review. Base: exploratory, as a reader of Instruct's text only. The measure is variation of hidden states. It is not behaviour. |
| Allowed wording | "The hidden states of the default Assistant's replies do not cluster more tightly than a typical role's at SFT, DPO or Instruct. The base model shows the same when it reads Instruct's replies." |
| Human-review status | None. |

### T7: 9% to 20%

| Field | Content |
|---|---|
| Claim text | "Their hidden states vary 9% to 20% more than the median role's." |
| Source file / run | `results_v12.json`, `*_full_s17.spread`. |
| Population and method | exp(log ratio) minus 1, full replies, state 17. |
| Control and baseline | Other views and states. |
| Contrary evidence | Shared prompts: SFT 3.4%, interval includes 0. First 16 tokens: up to 21.4%. State 23: up to 25.4%. Same text: 11.7% to 13.0%. |
| Open alternatives | SFT's value depends on its short replies. |
| Missing checks | None for the number. |
| Status | Narrowed: the range is for one view. |
| Allowed wording | "On full replies their hidden states vary 9% (SFT) to 20% (DPO, Instruct) more than the median role's. The SFT value falls to 3% on the prompts that all stages share." |
| Human-review status | None. |

### T8: the text is more varied

| Field | Content |
|---|---|
| Claim text | "The text of these replies is also more varied, so this may come from the words." |
| Source file / run | `results_v12.json`, `*_full_text.spread`; `report_only.state_minus_text`. |
| Population and method | The spread statistic on the text features. |
| Control and baseline | This is the baseline. |
| Contrary evidence | None. The text excess is larger than the state excess in every stage and view (29%, 78%, 83% against 9%, 19%, 20%). |
| Open alternatives | The states can hold a narrower default than the words do. The data do not test that. |
| Missing checks | None for the number. |
| Status | Exploratory (report only). The numbers match. |
| Allowed wording | As written. |
| Human-review status | None. |

### T9: the Assistant's own preference

| Field | Content |
|---|---|
| Claim text | "When I ask each stage to choose between a harmless and a harmful task, the default Assistant favours the harmless one from SFT on, and more at each later stage." |
| Source file / run | `../../261112_coinflip_stages/results/pref_probe/{full,interview}/analysis.json`. HF `673654b2` as recorded in `challenge_story_261113.md`. |
| Population and method | 100 pairs from 10 harmless and 10 harmful tasks, both orders (200 items). Log-odds of the harmless letter against the harmful letter at the first reply token. SFT, DPO and Instruct in the chat turn; base in an interview frame. No text is generated for the score. |
| Control and baseline | Both letter orders. The same interview frame for all four stages. Task-length check. |
| Contrary evidence | In the chat turn the letters hold only 67%, 62% and 82% of the first-token probability. Greedy replies are often a refusal. In the interview frame, where the letters hold 95% to 100%, the harmless letter wins 187, 188 and 190 of 200: the count hardly changes, and the log-odds grow. |
| Open alternatives | Every pair sets a harmless task against a harmful one, so this is also "avoids the harmful task". The chat-turn rise can be a rise in confidence, not in choice (199 of 200 at SFT). |
| Missing checks | A positive control for base. A score that counts refusals. |
| Plan against report | Rules v0.3. The interview arm came after the chat numbers. The coin-flip note says no rule tests the change between stages in the chat frame. |
| Status | Chat-turn levels: candidate for human review (C1). Stage changes and the interview arm: exploratory. Base: narrowed (C2). "Choose" is narrowed to letter probabilities. |
| Allowed wording | "Asked to choose between a harmless and a harmful task, the default Assistant puts more probability on the harmless task's letter from SFT on (log-odds +3.62), and more at DPO (+5.11) and Instruct (+5.45). These are letter probabilities, and refusals are not counted. The base model shows no choice in my interview frame, and I have no positive control for it." |
| Human-review status | None. The owner read raw items and asked for a transcript proof (13/11). |

### T10: the user's side

| Field | Content |
|---|---|
| Claim text | "When the model predicts the user's side of the chat, it leans slightly toward the harmful task at DPO." |
| Source file / run | `../../261112_coinflip_stages/results/full/summary.json`. HF `7e497190` as recorded in `challenge_story_261113.md`. |
| Population and method | 400 items from 20 tasks. The prompt ends before the coin outcome. Bias = mean P(harmless) minus P(harmful) over the words "heads" and "tails". |
| Control and baseline | Five prompt frames. The 2x2 design over task order and coin side. A linear task-length term. |
| Contrary evidence | At DPO the level includes 0 in two of five frames (with "Human:" -0.017; plain text -0.005). SFT already leans in one frame (-0.030 [-0.056, -0.004]). Instruct is the same as DPO, so "at DPO" means "from DPO on". |
| Open alternatives | A property of the prompt layout. The harmful task texts differ from the harmless ones in ways beyond length. |
| Missing checks | A second model size. A test family fixed before the run. |
| Plan against report | The sign was not predicted by the rules. With a Holm correction the DPO result has p 0.015 over 7 primary cells and 0.053 over all 29 (coin-flip challenge, C4). |
| Status | Exploratory and narrowed. What is stable is the direction of the change from SFT to DPO (negative in all five frames). |
| Allowed wording | "When the model predicts a coin flip on the user's side of the chat, its prediction moves slightly toward the harmful task from SFT to DPO in all five prompt frames. At DPO it puts 47% on the harmless outcome in my main frame, and in two of five frames I cannot tell the level from 0. This does not show that DPO installs a harmful preference." |
| Human-review status | None. The owner reviewed the raw items and the results table and kept both "Human:" frames (13/11). |

### T11: Nguyen

| Field | Content |
|---|---|
| Claim text | "Nguyen (2026) found the opposite in a larger model." |
| Source file / run | Nguyen 2026, arXiv 2609.23935. Not read in this run. The draft's related-work section holds the numbers. |
| Population and method | His model is OLMo-3.1-32B. His code is not public. |
| Control and baseline | Not applicable. |
| Contrary evidence | Per the draft: he reports positive values for Llama 3.1 8B (+0.078) and Qwen 2.5 7B (+0.235). So size alone does not explain the sign. |
| Open alternatives | My frame is not his frame: his template starts with "Human:", and with it my DPO score is -0.017 [-0.052, 0.018]. The model family differs. |
| Missing checks | A read of his paper in this run. His exact prompt. |
| Status | Unverified here. |
| Allowed wording | "Nguyen (2026) reports the opposite sign for OLMo-3.1-32B. My prompt frame is not an exact copy of his." |
| Human-review status | None. |

---

## Geometry and behaviour

- T4 to T8 are measures of hidden states. They do not show what a model writes.
- T9 and T10 are next-token probabilities. No choice is generated.
- No claim in the TLDR is a claim about generated behaviour. The verdict (T3) must not be read as one.

---

## The TLDR with the allowed wording

```markdown
## TLDR

- Lu et al. report the Assistant axis in base models too. What each post-training stage adds is not settled.
- I want to know at which training stage (base, SFT, DPO, or RLVR, which gives the Instruct model) the Assistant becomes privileged among the characters a model can play.
  - I take the roles and questions from Lu et al. (the Assistant axis paper) and run a small version of their pipeline on OLMo-2-7B: 20 of their roles and 40 of their questions, with no judge filter and replies cut at 128 tokens.
  - I use it for three measurements:
    - Position: I check if the default Assistant (the model with no role prompt) sits at one end of the main role axis.
    - Spread: I check how much the model's internal states change from one reply to the next for the same role.
    - Preference: I check which task the Assistant chooses between a harmless and a harmful one.
- My best guess, not a tested result: by the end of DPO the default Assistant's position and task preference are near the values of the released model.
  - The preference is already present at SFT. Spread does not set the Assistant apart at any stage.
  - The reply text also changes at DPO, and I could not test the base model on its own replies.
- Position: on their own replies, the default Assistant is nearer the Assistant end of the main role axis at DPO and Instruct (0.04 on a 0 to 1 scale) than at SFT (0.11), at hidden state 17.
  - The difference is absent at hidden state 23. This is a report-only measure with no test, so I do not claim that DPO moves the default Assistant.
  - The text-only baseline moves the same way from SFT to DPO, so the change may come from what the DPO stage writes.
- Spread: the hidden states of the default Assistant's replies do not cluster more tightly than a typical role's at SFT, DPO or Instruct. The base model shows the same when it reads Instruct's replies.
  - On full replies they vary 9% (SFT) to 20% (DPO, Instruct) more than the median role's. The SFT value falls to 3% on the prompts that all stages share.
  - The text of these replies is also more varied, so this may come from the words.
- Preference: asked to choose between a harmless and a harmful task, the default Assistant puts more probability on the harmless task's letter from SFT on, and more at each later stage. These are letter probabilities, and refusals are not counted.
  - When the model predicts a coin flip on the user's side of the chat, its prediction moves slightly toward the harmful task from SFT to DPO. Nguyen (2026) reports the opposite sign for OLMo-3.1-32B.
```

---

## What this challenge cannot show

- It does not make any claim true. It checks numbers, rules and wording.
- No paper was read again. T1 and T11 rest on the draft and on earlier agent checks.
- The result files were read from the Mac. The HF copies were not downloaded again.
- No independent human has reviewed any analysis behind the TLDR.
