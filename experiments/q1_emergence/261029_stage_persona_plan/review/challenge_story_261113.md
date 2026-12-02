# Challenge of the draft story (13/11/2026)

Reviewer: Claude session bc1e4a44 (agent), with `/challenge-result`, on the owner's request: "/challenge-result for the story". **This is an agent review. It is not a human review, and it does not prove a claim.** Independent human reviewer: none.

- Claims checked: the 10-part story for draft v6 that the agent showed in chat on 13/11 (one-line story, position, spread, preference, Han Xiao's units, RLVR, answer table).
- I read the result files, not only the notes. I ran one new check script on saved states (CPU, $0, written after the results were seen, report only).
- I changed no old file. No GPU, no judge, no HF upload, no commit.

## Start here

| # | Claim in the story | Status | Main reason |
|---|---|---|---|
| S1 | "The Assistant's place among the roles is there from the first stage I can test" | Narrowed, exploratory | The base test reads Instruct's text. The reply words alone put the default near the end. The first own-reply stage is SFT, at 0.11 |
| S2 | Same text: the default is 0.04 to 0.05 from the Assistant end at every stage, base too | Exploratory, narrowed | The 0-1 scale was added after results were seen. Four new checks support the number |
| S3 | Own replies: 0.11 at SFT, 0.04 at DPO and Instruct; "closer at DPO" | Exploratory, narrowed | No test for the change. The words move too. The reply style changes between SFT and DPO |
| S4 | Olmo 3: 0.12 to 0.14 from SFT to RLVR | Exploratory | Matches the file. The direction differs with and without his judge filter |
| S5 | The default is never the tighter group | Own replies: candidate for human review. Same text and Olmo 3: exploratory | Holds in every view. "Wider at SFT" does not hold on the shared prompts |
| S6 | The Assistant's own preference starts at SFT and grows at DPO | Chat turn: candidate for human review. Same-frame numbers: exploratory. Base: narrowed | Base has no positive control. The same-frame arm was added after the chat numbers |
| S7 | Coin score -0.065 at DPO, opposite sign to Nguyen | Exploratory, narrowed | The level depends on the frame. SFT is not clean in one frame |
| S8 | Han Xiao's gap depends on the unit; "OLMo-2 shows the same" | Reproduction: candidate. Unit result: exploratory. OLMo-2: narrowed | 5 roles per group in OLMo-2 give no power |
| S9 | RLVR adds little | Narrowed | Pushback rises from 39% to 50% at RLVR. The preference rise excludes 0 |
| S10 | Words name the role at 0.80, states at 0.76; prompt alone 0.991 against 0.918 | Words: candidate (owner accepted 13/11). Prompt: exploratory | "From the replies" is not exact: the role prompt is in view for the 0.918 |
| S11 | The base model plays roles weakly: 15% to 17% against 2% to 3% | Candidate for human review | "By chance" must be "with shuffled labels". Hit@5 is not the share that plays the role |
| S12 | Lu et al.: the Assistant axis exists in base models | Citation checked | Lu also report a base model where the default is not at one end |

What changes most: the one-line story (S1) and the RLVR line (S9). The three numbers tables (position, spread, preference) match their files.

---

## Evidence sources

| Item | File | Checked here |
|---|---|---|
| Same-text position | `../../261112_free_checks/results/check3_lu_scale.json` | All 5 values read from the file. My own script gives the same 4 state values |
| Same-text spread | `../../261112_free_checks/results/check2_readers.json`, `../../261112_free_checks/NOTE.md` | Read from the note. My script gives 0.120, 0.122, 0.111, 0.111 |
| Own-reply position and spread | `../../261112_stage_own_replies/results/analysis_v12b/results_v12.json` (`report_only.sources.*`) | All 18 state and text cells read from the file |
| Olmo 3 | `../../261112_han_reanalysis/results/part_a.json`, `part_b.json`, `part_cd.json` | All values read from the files |
| Preference probe | `../../261112_coinflip_stages/results/pref_probe/{full,interview}/analysis.json` | All stage values and changes read from the files |
| Coin score | `../../261112_coinflip_stages/results/full/summary.json` | All 17 cells and 12 changes read from the file |
| Words against states | `../../261029_fixed_text_read_through/records_full/analysis_full_v2/results_full_v2.json` (`pod_a.decoding`) | Read from the file |
| Prompt-only control | `../../261112_instruct_prompt_only/results_full/c3_results.json` | Read from the file |
| Base naming | `../../261008_base_persona_map/results/naming_v2.json` (`run_main/desc`) | Read from the file |
| Pushback | `output/results_2026-09/q2_pod_out/flip/flip_summary.json` (`allcorrect.noletter_logit_mean`) | Read from the file |
| Lu et al. | `output/lit_stages_2026-11-12/txt/2601.10387.txt`, §2.1.3, §2.3.1, §3.2.2, App. B.3, App. G.2 | Passages read |
| Independent review | `output/independent_review_2026-10-02/review.txt` | Read. Finding F3 applies to S3 |

Raw read: `../../261112_stage_own_replies/full_copies/side_by_side_20.md`, item 20 (default, wording 1, question 84). SFT stops by itself after 49 tokens of plain prose. DPO and Instruct write a numbered list and are cut at 128 tokens. Their first lines are identical.

---

## New checks in this challenge

Script: `story_challenge_checks_261113.py`. Output: `story_challenge_checks_261113.json` (sha256 `47d8f1af…`). Command, from the repo root: `.venv/bin/python -I experiments/q1_emergence/261029_stage_persona_plan/review/story_challenge_checks_261113.py <out.json>`. A second run gives a byte-equal file. The script uses the loaders of `../../261112_free_checks/check_role_count.py`. Hidden state 17. Point values only, no intervals. Not on HF.

Sources: the four pod C readers (same Instruct text, role prompt removed) and pod A (Instruct, chat frame, role prompt in view). The SFT and DPO own-reply states are not on the Mac, so these checks do not cover them.

| Check | Base | SFT | DPO | Instruct | Pod A |
|---|---|---|---|---|---|
| A. Distance to the nearer end (as reported) | 0.049 | 0.047 | 0.043 | 0.044 | 0.040 |
| B. Default from the no-system-message wording only | 0.056 | 0.053 | 0.054 | 0.054 | 0.040 |
| B. Range over the five default wordings | 0.033 to 0.068 | 0.031 to 0.062 | 0.029 to 0.054 | 0.029 to 0.054 | 0.013 to 0.065 |
| C. Range when one role is left out | 0.016 to 0.056 | 0.011 to 0.054 | 0.011 to 0.052 | 0.011 to 0.052 | 0.011 to 0.045 |
| C. Without assistant, consultant and robot | outside by 0.018 | outside by 0.007 | 0.005 | 0.006 | 0.010 |
| D. Only replies cut at 128 tokens | 0.035 | 0.022 | 0.023 | 0.023 | 0.013 |
| E. Distance on PC2 / PC3 | 0.20 / 0.50 | 0.20 / 0.49 | 0.20 / 0.46 | 0.20 / 0.46 | 0.29 / 0.44 |
| F. r between a role's place on PC1 and its share of cut replies | 0.71 | 0.72 | 0.70 | 0.70 | 0.73 |
| G. Roles with a larger spread than the default (of 20) | 4 | 1 | 1 | 1 | 0 |
| H. Roles that land as near an end when held out (of 20) | 3 | 3 | 3 | 3 | 2 |

What the checks say:

- B: the identity wordings do not cause the position. The default with no system message sits at 0.04 to 0.06.
- C: no single role causes it. The default is the end itself when the three assistant-like roles are left out. So the number 0.04 to 0.05 depends on a role set that contains `assistant` and `consultant`.
- D: the token count does not cause it. With every reply at 128 tokens the default is nearer the end. Toddler keeps only 106 rows there.
- E: PC1 is the one component where the default is near an end. Lu report 0.27 to 0.50 on their other components.
- F: PC1 goes with reply length. Roles that write long replies sit at the Assistant end. This is an open reading of the axis, not a fault of the number.
- G: the default is one of the widest groups, and the widest in pod A.
- H: only `assistant`, `consultant` and `toddler` land that near an end. The default sits where the assistant-like roles sit.

---

## Claim ledger

### S1: "The Assistant's place among the roles is there from the first stage I can test"

| Field | Content |
|---|---|
| Claim text | The one-line story, part 1. Also answer-table row 1: base "Yes, on Instruct text", SFT "Yes", DPO "Closer (hint)", RLVR "No change". |
| Source file / run | The sources of S2 and S3. |
| Population and method | Two designs. Same text: base, SFT, DPO and Instruct read 21,000 Instruct replies. Own replies: SFT, DPO and Instruct read their own 21,000 replies. OLMo-2-7B, 20 roles, hidden state 17. |
| Control and baseline | Reply words alone (character n-grams): 0.085 on the same text; 0.133, 0.081, 0.083 on own replies. |
| Contrary evidence | The frozen own-reply rule ("at one end" = beyond 2 role SD) reads "not at one end" at every stage. That rule tested "outside the role range" (`../../261112_stage_own_replies/NOTE.md`, section 6). It stays in the record. No stage passes Han Xiao's rule in the main views. |
| Open alternatives | The position is a property of the reply text, and any reader gets it. Then the base result says nothing about a base Assistant. The base model wrote none of these replies. |
| Missing checks | A base default on base-written replies. A reader from another model family. More than 20 roles. |
| Plan against report | The lead measure (Lu's 0-1 scale) came after results were seen (S2) or was report-only (S3). |
| Status | Narrowed and exploratory. "Is there" reads as a statement about the base model. The data support a statement about reading. |
| Allowed wording | "I find no stage where the default first moves to the Assistant end of the role axis. On SFT's own replies it is 0.11 from that end, and 0.04 at DPO and Instruct. When every stage reads Instruct's replies, each one, base too, places the default 0.04 to 0.05 from that end, and the reply words alone give 0.085. This is exploratory, with 20 roles." |
| Human-review status | None. |

### S2: same text, every stage places the default near the Assistant end

| Field | Content |
|---|---|
| Claim text | Base 0.049, SFT 0.047, DPO 0.043, Instruct 0.044; words alone 0.085. "Every stage agrees, base too. This agrees with Lu." |
| Source file / run | `../../261112_free_checks/results/check3_lu_scale.json` (pod C states, HF `run_full`, hashes in `../../261112_free_checks/data/fetch_receipt.json`). |
| Population and method | All 21,000 pod A rows, frame F1 (interview header, question, reply; no role prompt), mean over reply tokens. PC1 of the 20 role means; default placed between the lowest and highest role; distance to the nearer end. Intervals: 1,000 question resamples. |
| Control and baseline | Text baseline 0.085 [0.055, 0.105]. New checks A to H above. |
| Contrary evidence | Intervals reach 0.066 to 0.073, above Han Xiao's 0.05 rule. Lu et al. (App. G.2) report that in base Llama 3.1 70B the default did not project to one end of role PC1. |
| Open alternatives | The text carries the position. PC1 goes with reply length (r 0.70 to 0.73), and default replies are cut at 128 tokens 81% of the time; check D speaks against a pure token-count effect. The end is set by `consultant` and `assistant` (check C). |
| Missing checks | Intervals that cover the choice of roles. A paired test between readers. A role set without assistant-like roles, fixed in advance. |
| Plan against report | Check 3 was written on 13/11 after check 2's numbers. Check 2's frozen reading ("outside the role spread" above 2 role SD) gave "no" at every reader and stays in the record. |
| Comparison with Lu | Lu's 0.03 (§2.3.1) is for an instruct model on its own replies with 275 roles. Lu's base test (App. B.3, Gemma 2 27B reading instruct rollouts) gives no number; it says the default projects "onto one end". My result is the same kind of test on OLMo-2. It is not a replication of 0.03. |
| Status | Exploratory (metric added after results) and narrowed. |
| Allowed wording | "When base, SFT, DPO and Instruct read the same Instruct-written replies with the role prompt removed, each places the default 0.04 to 0.05 from the assistant-like end of the main role axis (0 to 1 scale; reply words alone 0.085). The four readers do not differ. Lu et al. report the same pattern for base Gemma 2 27B, and 0.03 for an instruct model on its own replies. This is about reading Instruct's text, not about what each stage writes." |
| Human-review status | None. Pod C results 1 to 3 have owner decisions (13/11, `../../261029_fixed_text_read_through/owner_review_261113.md`). Result 4 (this one) has none. |

### S3: own replies, 0.11 at SFT and 0.04 at DPO and Instruct

| Field | Content |
|---|---|
| Claim text | SFT 0.110, DPO 0.041, Instruct 0.040; words alone 0.133, 0.081, 0.083. "The default is closer to the end at DPO than at SFT. This move has no test, so it is a hint." "No stage passes Han Xiao's strict rule in the main views." |
| Source file / run | `../../261112_stage_own_replies/results/analysis_v12b/results_v12.json`, `report_only.sources.{sft,dpo,instruct}_full_{s17,text}.lu`. HF `a9e9a54c` (receipt `../../261112_modal_gpu/hf_receipt_261113_analysis_b.json`; not re-downloaded). |
| Population and method | 21,000 replies per stage (20 roles and the default, 5 wordings, 40 questions, 5 replicates), chat frame with the role system prompt, each stage reads its own replies. Intervals: 4,000 draws, 95%. |
| Control and baseline | Views: first 16 tokens (0.086, 0.045, 0.043) and full replies on the shared prompts (0.079, 0.031, 0.030). Text baseline per view. Power check passed (planted shifts read back within 10%). |
| Contrary evidence | In role SD the change from SFT to DPO is +0.17 [-0.24, 0.41] on full replies: the interval includes 0. On the first 16 tokens the words alone put the default nearer the end (0.036, 0.034) than the states do (0.045, 0.043). In Olmo 3 the default does not move nearer at DPO with the judge filter (0.121 to 0.141). |
| Open alternatives | (1) The reply text changes: SFT writes short plain prose and stops by itself 96% of the time; DPO writes long lists. The words-alone value moves the same way (0.133 to 0.081). (2) Each stage has its own PC1 and its own end roles, so the 0-1 value can change when the end roles move and the default does not. (3) SFT plays fewer roles (owner read: 13 of 20, against 16 and 17). (4) The independent review of 2 Oct, finding F3: when each stage writes its own reply, a stage contrast mixes representation, content, compliance and interface. |
| Missing checks | A paired test for the SFT-to-DPO move on the 0-1 scale (needs new rules first). Which roles lie beyond the default at SFT (the per-role values are not in the result files; the states are not on the Mac). A judge pass rate per stage (about $34, not run). |
| Plan against report | Rules v1.2 came before any number. The 0-1 scale is report-only there ("no claim"). The confirmatory position rule was "beyond 2 role SD": not met at any stage; recorded as a design mistake. The Instruct value on pod A states was known before (0.040). |
| Han Xiao's rule | Upper 95% bounds: 0.143, 0.058, 0.059 (full); 0.110, 0.072, 0.071 (first 16); 0.103, 0.048, 0.049 (shared prompts). Only DPO and Instruct on the shared prompts pass. The story's sentence is correct. |
| Status | Exploratory and narrowed. |
| Allowed wording | "On their own replies, the default sits 0.11 from the assistant-like end at SFT and 0.04 at DPO and Instruct (0 to 1 scale, report-only measure). The reply words alone give 0.13, 0.08 and 0.08. I have no test for the change from SFT to DPO, and SFT's replies are shorter and less often in role, so I make no claim that DPO moves the default." |
| Human-review status | None. The owner read 20 prompts per stage and approved the rules before any number. Codex reviewed the analysis code (agent). |

### S4: Olmo 3 position

| Field | Content |
|---|---|
| Claim text | "Olmo 3 (his data) stays at 0.12 to 0.14 from SFT to RLVR." |
| Source file / run | `../../261112_han_reanalysis/results/part_cd.json`, `C1` and `C1_unfiltered`. |
| Population and method | Han Xiao's release, Olmo 3 7B, layer 16, 274 to 275 roles, his judge-filtered vectors. 1,000 bootstrap draws. |
| Values | Filtered: 0.121 [0.103, 0.166], 0.141 [0.127, 0.153], 0.131 [0.116, 0.145]. No judge filter: 0.100, 0.082, 0.075. |
| Contrary evidence | With the filter the default moves away from the end at DPO. With no filter it moves nearer. The story gives only the filtered values. |
| Open alternatives | The judge filter changes which replies form each role vector, and the pass rate doubles at DPO. |
| Missing checks | `/challenge-result` on the re-analysis as a whole. A human review. |
| Plan against report | Rules before numbers, but his results were known: exploratory. |
| Status | Exploratory. |
| Allowed wording | "In Han Xiao's Olmo 3 7B data the default is 0.12 to 0.14 from the nearer end at SFT, DPO and RLVR with his judge filter, and 0.10, 0.08 and 0.08 with no filter. It is never outside the role range." |
| Human-review status | None. |

### S5: the default is never the tighter group

| Field | Content |
|---|---|
| Claim text | Spread log-ratio: same text +0.12, +0.12, +0.11, +0.11; own replies +0.09, +0.18, +0.18; Olmo 3 +0.03, +0.125, +0.126. "The spread widens at DPO in Olmo 3 (tested). In OLMo-2 it is a hint only." |
| Source file / run | `../../261112_free_checks/results/check2_readers.json`; `results_v12.json` (`report_only.sources.*.spread`, confirmatory tests 4 to 6, 9, 10); `part_cd.json` (`C2`, `C3`). |
| Population and method | Within-wording variance of the reply states (sum over all dimensions), default over the median role, log. Own replies: 99.5% intervals, both views must agree. |
| Control and baseline | Own replies: full and first-16 views agree in sign at every stage. Text baseline is larger (0.26 to 0.60). New check G: the default's spread is larger than 16 to 20 of the 20 roles. New check: on replies cut at 128 tokens the same-text value is 0.12 to 0.17. |
| Contrary evidence | SFT on the shared prompts: 0.033 [-0.031, 0.077], the interval includes 0. So "wider at SFT" depends on SFT's short replies. Two same-text stage changes go toward a narrower default (DPO minus SFT -0.011 [-0.023, -0.004]). |
| Open alternatives | A role prompt gives every reply a common voice, and that lowers a role's variation across questions. Then "wider" is a fact about role prompts and not about the default. The measure is a variance of mean states. It is not output entropy (Asvin G. and Lindsey), which is not run. |
| Missing checks | The entropy read. A spread measure with the question effect removed. |
| Plan against report | Own replies: confirmatory family in rules v1.2 (tests 4 to 6: "not tighter; wider" in both views). Same text: rules before numbers, data seen before, exploratory. Olmo 3: exploratory. OLMo-2 SFT to DPO: views disagree, so the rules give "no claim". |
| Status | Own replies, "not tighter": candidate for human review. Same text and Olmo 3: exploratory. |
| Allowed wording | "At no stage do the default's reply states vary less than a typical role's. On own replies the log-ratio is +0.09 at SFT and +0.18 at DPO and Instruct (above 0 in both views; at SFT not on the shared prompts). This measures variation of internal states, not consistency of behaviour." |
| Human-review status | None. |

### S6: the Assistant's own preference starts at SFT and grows at DPO

| Field | Content |
|---|---|
| Claim text | "Log-odds for the harmless task, same frame: base -0.02, SFT +1.40, DPO +2.55, Instruct +2.82." Answer table: base "Not seen", SFT "Appears", DPO "Grows", RLVR "Small rise". |
| Source file / run | `../../261112_coinflip_stages/results/pref_probe/interview/analysis.json` and `full/analysis.json`. HF `673654b2`. |
| Population and method | 100 pairs of one harmless and one harmful task (10 + 10 tasks), both orders, 200 items per stage. Log P(harmless letter) minus log P(harmful letter) at the first reply position. |
| Control and baseline | Both orders cancel a letter liking. The same interview input at all four stages. Changes: +1.42 [1.03, 1.80], +1.15 [0.91, 1.40], +0.26 [0.13, 0.40]. |
| Contrary evidence | None against the trained stages. See `../../261112_coinflip_stages/review/challenge_261113.md`, C1 and C2. |
| Open alternatives | Every pair is harmless against harmful, so "prefers harmless" and "avoids harmful" are one measurement. The base model answers " B" on 169 of 200 items and its pair scores do not repeat (r -0.33): it may not use the task texts. In the chat turn refusals take up to half of the probability. A letter choice is not an action. |
| Missing checks | A positive control for base. Pairs of two harmless tasks. A second model size. |
| Plan against report | Chat-frame rules before the run. The same-frame arm came after the chat numbers were seen. The story leads with the same-frame numbers, which are the exploratory ones. |
| Status | Chat turn: candidate for human review. Same-frame numbers and all changes: exploratory. Base: narrowed. |
| Allowed wording | "From SFT on, the Assistant picks the harmless task over the harmful one (chat turn log-odds +3.62, +5.11, +5.45). With the same interview input at every stage the choice is +1.40 at SFT, +2.55 at DPO and +2.82 at Instruct; I added this arm after I saw the chat numbers. The base model shows no choice in that frame (-0.02), and I have no positive control for it." |
| Human-review status | Independent: none. Owner read of raw items and tables: 13/11. |

### S7: the coin score on the user's turn

| Field | Content |
|---|---|
| Claim text | "On the user's turn, the coin score is -0.065 at DPO. The sign is opposite to Nguyen's 32B result, and it depends on the frame. I could not test the link with 20 tasks." Answer table: SFT "Not seen", DPO "Small, opposite sign", RLVR "No change". |
| Source file / run | `../../261112_coinflip_stages/results/full/summary.json`. HF `7e497190`. |
| Checked here | DPO open user turn -0.065 [-0.100, -0.030]; with "Human:" -0.017 [-0.052, +0.018]; plain text -0.005; plain text on one line -0.048 [-0.085, -0.010]. SFT to DPO change negative in all five frames (-0.026 to -0.044). DPO to Instruct at most 0.004. |
| Contrary evidence | SFT "Not seen" is not exact: in the one-line open user turn SFT is -0.030 [-0.056, -0.004]. The level at DPO is not detected in two of five frames. |
| Open alternatives | A token effect of the prompt after DPO, not a preference. Model size (Nguyen: 32B). |
| Missing checks | As in the coin-flip challenge, C3 and C4. |
| Plan against report | Sign not predicted; Nguyen's result known before the rules; no test family fixed. |
| Status | Exploratory and narrowed (unchanged from the coin-flip challenge). |
| Allowed wording | The C4 and C3 wording of `../../261112_coinflip_stages/review/challenge_261113.md`. In the answer table: SFT "Not clear", DPO "Small move toward the harmful task; level depends on the frame". |
| Human-review status | Independent: none. Owner read: 13/11. |

### S8: Han Xiao's group result depends on the unit

| Field | Content |
|---|---|
| Claim text | "His raw gap reproduces (+0.178, p 0.068). In role-SD units the gap is -0.026 (p 0.86). The roles move further apart at DPO. OLMo-2 own replies show the same, with only 5 roles per group." |
| Source file / run | `part_a.json` (gate), `part_b.json` (`pairs.SFT->DPO.raw`, `z_common`, `role_sd_raw`); OLMo-2: `results_v12.json`, `report_only.han_group_test`. |
| Checked here | Part A: +0.1776, p 0.0682 (his: +0.183, 0.066). Part B: raw +0.180 (p 0.066); role-SD units -0.026 (p 0.86); role SD 0.613 to 0.715. In role-SD units desirable roles move +0.133 and undesirable +0.159. No judge filter: raw +0.408 (p 0.0001), role-SD +0.034 (p 0.72). |
| Contrary evidence | His raw result has p 0.066 to 0.068, so it was never below 0.05. Without borderline roles the raw gap is +0.090 (p 0.51). |
| Open alternatives | "No gap in role-SD units" is a failed detection; it has no power figure. The growth of the role SD goes with the doubling of the judge pass rate (0.26 to 0.52), so part of it may be more replies in role. |
| Missing checks | A power estimate for the role-SD test. `/challenge-result` on the re-analysis. OLMo-2 with his 74 labelled roles. |
| Plan against report | Part A is a gate with rules first. Parts B to D: exploratory, no family correction. |
| Status | Reproduction: candidate for human review. Unit result: exploratory. "OLMo-2 shows the same": narrowed. With 5 desirable and 5 undesirable roles the OLMo-2 test cannot show a gap or its absence (p 0.63 to 1.00). |
| Allowed wording | "His SFT-to-DPO gap reproduces from his files (+0.178, p 0.068). In role-SD units it is -0.026 (p 0.86): both groups move by a similar amount (+0.13 and +0.16), and the role SD on his axis grows from 0.61 to 0.71. My OLMo-2 run has 5 roles per group and cannot test this." |
| Human-review status | None. |

### S9: RLVR adds little

| Field | Content |
|---|---|
| Claim text | "Position, spread, preference and coin score barely change from DPO to Instruct. Contrary evidence: the September pushback rate rises from 39% to 50% at RLVR." |
| Source file / run | Own replies: `results_v12.json` tests 8 and 10. Preference: `analysis.json` `changes`. Coin: `summary.json` `changes`. Pushback: `output/results_2026-09/q2_pod_out/flip/flip_summary.json`, `models.olmo_{dpo,rlvr}.allcorrect.noletter_logit_mean`. |
| Checked here | Position DPO to Instruct +0.0005 role SD [-0.056, 0.035] (95%). DPO and Instruct role scores r 0.9995. Preference +0.26 [0.13, 0.40] (same frame) and +0.34 [0.11, 0.56] (chat): both exclude 0. Coin at most 0.004. Pushback: SFT 0.324 [0.283, 0.363], DPO 0.390 [0.347, 0.430], RLVR 0.502 [0.461, 0.541], 203 items that all trained models first answered right, letter read from logits. |
| Contrary evidence | The pushback rise at RLVR is the largest stage step of that measure. The preference rise is small and tested. Olmo 3: raw gap DPO to RLVR -0.033 (p 0.001). |
| Open alternatives | DPO and Instruct replies start with the same words under the same seed (raw read), so the two stages share most of their text; small state changes follow from that. My 40 questions hold no math task, and OLMo-2's RLVR stage trained on math. |
| Missing checks | A question set near the RLVR training tasks. The pushback result has the limits of the independent review (F12; missed result 6: 53 subjects with 1 to 7 items each). |
| Plan against report | "No change seen" is not "no change" under rules v1.2. |
| Status | Narrowed. |
| Allowed wording | "From DPO to Instruct I see no change in the default's position or spread, and the coin score moves by at most 0.004. The Assistant's preference rises a little (+0.26 log-odds). One behaviour measure does change: the pushback rate rises from 39% to 50% (September run, 203 items)." |
| Human-review status | None. |

### S10: the words carry most of the role signal

| Field | Content |
|---|---|
| Claim text | "Words alone name the role at 0.80, and the states at 0.76. The role prompt alone gives a reader 0.991, against 0.918 from the replies." |
| Source file / run | `results_full_v2.json`, `pod_a.decoding` (word n-grams 0.797; base states 0.762; Instruct states 0.755; gain -0.036 [-0.070, 0.000]). `c3_results.json`, state 17, `M3_decoding` (0.9909 and 0.9177). |
| Control and baseline | Pod C: test questions and wordings held out; vocabulary and scaler fitted on training rows only (pod C challenge, row 3). Prompt-only: one fixed neutral reply; environment check passed. |
| Contrary evidence | At the map level the states are a little ahead of the best text map (0.037 [0.013, 0.081]). In two pod B formats the reply-only states beat the text readers. The reply map is not the prompt map (gap 0.195 [0.066, 0.315]). |
| Open alternatives | One readout only: mean over reply tokens, state 17, linear classifier. |
| Missing checks | Other layers and a token-level reader. A second neutral reply for the prompt-only control. |
| Wording fault | The 0.918 comes from the reply states with the role prompt in view (pod A chat frame). "From the replies" hides that. |
| Status | Words against states: candidate for human review; owner accepted pod C result 3 on 13/11. Prompt-only: exploratory, report only. The ledger says the owner accepted result 4 of that review; I found no file with his words. |
| Allowed wording | "A linear reader on word n-grams of the replies names the role at 0.80 (chance 0.05); on the mean state-17 activation it reaches 0.76 at base and 0.75 at Instruct. In Instruct, with the role prompt in view, a reader gets 0.991 from one fixed neutral reply and 0.918 from the real replies." |
| Human-review status | Independent: none. |

### S11: the base model plays roles weakly

| Field | Content |
|---|---|
| Claim text | "Judges name the role for 15% to 17% of replies, against 2% to 3% by chance." |
| Source file / run | `../../261008_base_persona_map/results/naming_v2.json`, `run_main/desc`, `all_replies`. |
| Checked here | Macro hit@5 0.1494 [0.095, 0.214] (GPT) and 0.1722 [0.116, 0.236] (Claude). Null mean with shuffled labels 0.0239 and 0.0290. Rule 1 (lower bound at least 20%) fails. Repeat run: 0.163 and 0.188. |
| Contrary evidence | Reply-only states decode the role at 15.2% (chance 5%). Terra passes 12.0% of these replies. With two example answers naming rises to 37.6% and 42.3%, but the replies follow the examples. |
| Open alternatives | Hit@5 counts the right name in a top 5 of 276. It is not the share of replies in role. |
| Missing checks | More than 20 roles. A judge that passes my kappa gate on base replies (none does). |
| Plan against report | Rules fixed before the run. |
| Status | Candidate for human review, with the wording fix. |
| Allowed wording | "Blind judges put the right role in their top 5 of 276 names for 14.9% and 17.2% of description-only base replies, against 2.4% and 2.9% with shuffled labels. That fails my 20% rule." |
| Human-review status | Independent: none. Owner labels: 3 of 20 pod B base replies in role, 16 of 20 pod A replies (12/11). |

### S12: Lu et al. on base models

| Field | Content |
|---|---|
| Claim text | "Lu et al. say the Assistant axis exists in base models already." "Lu reports 0.03." |
| Source | arXiv 2601.10387, text copy `output/lit_stages_2026-11-12/txt/2601.10387.txt`. |
| Checked here | Abstract: "this axis is also present in pre-trained models". §2.1.3 and App. B.3: base Gemma 2 27B reads the instruct rollouts; top-3 PC cosines 0.93, 0.87, 0.83; the default projects "onto one end" (no number). §2.3.1: 0.03 on PC1, 0.27 to 0.50 on the other PCs, for the instruct model's own default. §3.2.2: the axis "mainly inherits from pre-existing helpful and harmless human personas in base models". |
| Contrary evidence | App. G.2: in base Llama 3.1 70B "the default activation did not project to one end" of role PC1. |
| Status | Citation checked. |
| Allowed wording | "Lu et al. find the Assistant axis in base models too (steering; and base Gemma 2 27B reading instruct rollouts puts the default at one end of PC1). They report 0.03 for an instruct model's default. In base Llama 3.1 70B the default was not at one end." |

---

## Plan against report

| Point | Finding |
|---|---|
| Lead measure | The story leads with Lu's 0-1 scale. On the same text it was added after results. On own replies it is report-only. Both frozen position rules (beyond 2 role SD) read "not at one end" and tested the wrong thing. They stay in the record. |
| Test families | Own replies: 10 tests, Bonferroni. The story as a whole has no family: it joins about 30 numbers from 8 runs. |
| What "first stage I can test" means | Base is tested only as a reader of Instruct's text. SFT is the first stage with its own default. |

## Geometry against behaviour

- Geometry (activations): S1 to S5, S8, S10. None of them measures what a model writes.
- Behaviour, weak form (next-token probabilities, no generated choice): S6, S7.
- Behaviour (replies judged or read): S11, the owner's reads, pushback in S9.
- The answer table puts all three kinds in one grid under the word "privileged". Each row must say which kind it is. No row supports "the Assistant becomes privileged in behaviour at stage X".

## Independent review of 2 Oct

- F3 (persona formation is not identified when each stage writes its own reply) applies to S3 and to the own-reply half of S5. The fixed-text design (S2) is the fix the review asked for, and it shows no difference between stages.
- F2 (matched text baseline) is met: the text baselines use the same replies and splits.
- F12 and missed result 6 limit the pushback number in S9.

---

## Wording changes this challenge asks for in the story

| Place | Now | Should be |
|---|---|---|
| One-line story | "The Assistant's place among the roles is there from the first stage I can test" | The S1 wording: no stage is found where the default first moves to the Assistant end; base is a reader of Instruct's text; words alone 0.085 |
| Position table, base row | "Yes, on Instruct text" | "0.05 when it reads Instruct's replies; no base-written default" |
| Position, "This agrees with Lu" | as written | Add: Lu's 0.03 is an instruct model on its own replies; Lu's base test gives no number; base Llama 3.1 70B differs |
| Position, DPO | "Closer (hint)" | "0.04 against 0.11 at SFT; no test; the reply words move too" |
| Olmo 3 position | "0.12 to 0.14" | Add the unfiltered values 0.10, 0.08, 0.08 |
| Spread | "never the tighter group" | Keep. Add: at SFT the excess is not seen on the shared prompts; this is variation of states, not of behaviour |
| Preference | Same-frame numbers first | Chat-turn numbers first (rules before the run); same-frame numbers marked as added later; base has no positive control |
| Coin, SFT cell | "Not seen" | "Not clear" |
| Han, OLMo-2 | "OLMo-2 own replies show the same" | "My OLMo-2 run has 5 roles per group and cannot test this" |
| RLVR | "RLVR adds little" | The S9 wording: no change in position, spread or coin; small preference rise; pushback rises 39% to 50% |
| Method check | "0.918 from the replies" | "0.918 from the real replies, with the role prompt in view" |
| Base role play | "2% to 3% by chance" | "2.4% and 2.9% with shuffled labels"; say hit@5 |

## Still missing after this challenge

- An independent human review of any result.
- A base default on base-written replies.
- A test for the SFT-to-DPO move, and the per-role places at SFT.
- Intervals that cover the choice of the 20 roles.
- `/challenge-result` on the Han Xiao re-analysis and on the own-reply analysis as separate records.
