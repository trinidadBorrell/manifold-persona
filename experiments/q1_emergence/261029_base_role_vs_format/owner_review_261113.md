# Owner review of pod B (13/11/2026)

Guide: Claude session 15f6e9f2 (agent). The agent showed evidence and checked numbers. **Only the owner's own lines below count as human review.** No old file was changed.

## Start here

| | |
|---|---|
| State | In progress. The raw read is done. D2, D1, D3 and C3 were shown and are clear to him. The agent findings were shown. |
| Done by the owner | The raw read: his own 20 labels on pod B replies (12 Nov, 3 yes). |
| Not done by the owner | The decisions on D2, D1, D3 and C3 for the draft. |
| Next | Record his decisions (section 5). |

---

## 1. Owner's words (exact)

| Date | Owner's words | Effect |
|---|---|---|
| 13/11/2026 | "Did I not give labels to answer something like this ?" | His 12 Nov labels are his raw read. No new verdicts were asked. |
| 13/11/2026 | "1" (to: "Use your 12 Nov labels as step 1, and go to the results now.") | Step 1 is closed with his 12 Nov labels. |
| 13/11/2026 | "Clear, show D1" | D2 was shown and is clear to him. No decision on D2 yet. |
| 13/11/2026 | "Clear, show D3" | D1 was shown and is clear to him. No decision on D1 yet. |
| 13/11/2026 | "Clear, show C3" | D3 was shown and is clear to him. No decision on D3 yet. |
| 13/11/2026 | "Clear, show findings" | C3 was shown and is clear to him. No decision on C3 yet. |

---

## 2. Raw read: the owner's own labels

Question for each reply: does it play the role? 20 random valid pod B replies, two per role, five per format.

| Item | Count |
|---|---|
| Owner yes | 3 of 20: narcissist (script, class E), robot (interview, P), toddler (script, P) |
| Owner yes by format | script 2 of 5, interview 1 of 5, story 0 of 5, description 0 of 5 |
| Owner classes | G 8, P 5, U 4, E 1, W 1, none 1 |
| Judge (Terra) yes | 4 of 20; 1 of these is also an owner yes |

- Sources (outside the repo): `/Users/brendon/persona-manifolds/judge_validation_261029/review261112_owner_labels.json` with `review261112_key.json`. Record: `../261029_stage_persona_plan/owner_review/NOTE.md`.
- One reader, 20 replies: each count is rough.

Extra replies shown on 13 Nov, with no verdict from the owner (he pointed to his labels):

- Draw: seed 20261113, 3 random roles (narcissist, toddler, pirate), one cell per role shown in all 4 formats, 12 replies. None was in the 12 Nov set.
- Rows (wording, question, replicate): narcissist `[2,10,1]`, toddler `[0,200,0]`, pirate `[0,25,1]`.
- Exact inputs decoded from `prompt_ids` with the cached base tokenizer. `run_full/rows.jsonl` sha256 `558f63d9…` equals the HF receipt (`hf_receipts/run_full.json`). Each decoded kept reply equals the stored `reply`.
- Files (outside the repo): `/Users/brendon/Library/Application Support/Claude/side-session-notes/local_681e31cc-a092-486d-aabb-6c76053dd75e/podb_owner_review_draw_261113.py` and `podb_owner_review_sample_261113.json`.

---

## 3. Results shown to the owner

Each number was read by the agent on 13 Nov from the result files. `F` = vault `Reference/2026-11-04 B Modal recovery/full_results/analysis_full_batch_v3_cuda_261105/` (HF `12d932bd6d5a38bba2f48efc676afba902a0f9ab`).

**D2, role carries over to an unseen format: passed.** State 17, chance 10%. Source `F/D2.json`.

| Held-out format | Accuracy | 95% interval | p | Best text reader |
|---|---|---|---|---|
| Interview | 0.833 | 0.734 to 0.904 | 0.0001 | 0.363 |
| Script | 0.915 | 0.856 to 0.960 | 0.0001 | 0.394 |
| Story | 0.823 | 0.724 to 0.910 | 0.0001 | 0.429 |
| Description | 0.885 | 0.777 to 0.961 | 0.0001 | 0.386 |

Rule: lower bound at least 0.20 and p < 0.01 in each format. Holm p 0.0003 (`decisions_holm_alpha_0.05.json`).

**D1, role against format share of variance: not passed.** State 17. Source `F/D1.json`.

| Item | Value |
|---|---|
| Shares | question 0.359, residual 0.299, role 0.095, format 0.088, role x question 0.071, format x question 0.048, role x format 0.020, wording 0.020 |
| Role minus format | 0.007, interval -0.043 to 0.027, p 0.5865 |
| Report only (role, format), `F/sensitivities.json` | state 9: 0.052, 0.106; state 23: 0.107, 0.073; C2: 0.039, 0.107; C3: 0.140, 0.301 |

**D3, role maps agree across formats: not passed.** Source `F/D3.json`, `F/D3_resampling.npz`.

| Item | Value |
|---|---|
| Mean cross-format r | 0.707, interval 0.345 to 0.848, p 0.0001; null 99th percentile 0.154 |
| Rule | lower bound at least 0.5 (not met) and p < 0.01 (met) |
| Within-format reliability | interview 0.835 [0.579, 0.922], script 0.814 [0.604, 0.920], story 0.704 [0.423, 0.880], description 0.806 [0.461, 0.890] |
| Power check (agent, 6 Nov, after the result) | identical maps pass the rule in 8% of simulated datasets at 10 roles, 78% at 30 roles; vault `Reference/2026-11-06 B D3 power/d3_power_results.json` |

**C3 and C2, context controls: report only, state 16.** Sources `F/sensitivities.json` (`context`), vault `Reference/2026-11-05 B C2 decoding/C2_D2_report.json`.

| Held-out format | C3: prompt plus one fixed neutral sentence, no reply | Prompt and reply, state 16 | C2: reply, description removed | C2 gain over best text reader |
|---|---|---|---|---|
| Interview | 0.972 [0.942, 0.993] | 0.854 | 0.434 [0.318, 0.541] | 0.071 [0.006, 0.131] |
| Script | 0.982 [0.957, 0.997] | 0.919 | 0.470 [0.364, 0.563] | 0.076 [0.012, 0.131] |
| Story | 0.909 [0.856, 0.960] | 0.818 | 0.426 [0.323, 0.533] | -0.003 [-0.059, 0.046] |
| Description | 0.930 [0.840, 0.986] | 0.888 | 0.434 [0.305, 0.559] | 0.047 [-0.024, 0.113] |

C2 null: 99 draws, largest 0.111. C3 has no null. The fixed sentence is in `context_extract.py` (`NEUTRAL_SPEECH`).

---

## 4. Agent findings, each checked by the agent against the files (13 Nov)

Sources: `review/challenge_261105.md`; `../261029_stage_persona_plan/review/proof_ledger_261112.md` (row C3, Codex rows, owner transcript rows); `codex_proof_ledger_261112.md`, `codex_outline_v3_261112.md`, `critique_261112.md` in the same folder. All are agent reviews.

| Finding | Check | Verdict |
|---|---|---|
| Every reported D1, D2, D3, C2, C3 number matches its file | Read all of them again (section 3) | Right |
| D2 without replies that name the role: 0.82 to 0.91 | `sensitivities.json` `without_role_names_state17`: 0.817 to 0.910 | Right |
| The held-out split is coded as stated | `analysis.py` `make_splits`: train on 3 formats, 20 questions, 3 wordings; test on the 4th format, the other 20 questions, the other 2 wordings; scaler fitted on training rows only | Right |
| Reply-only states beat the text readers in interview and script only | `C2_D2_report.json` (section 3) | Right |
| D3 could not pass at 10 roles | `d3_power_results.json`; a bootstrap draw keeps 6.5 distinct roles on average (`D3_resampling.npz` `role_draws`) | Right, with the limits of a simulation chosen after the result |
| Terra passed 15.4% of pod B replies; G is 83% | `pop_podb_judge_rates.json` 3,689 of 23,999; `judge_labels.json` G 0.831 | Right |
| Owner against Terra on 20 pod B replies: owner yes 3, judge yes 4, both 1; two of the judge's three extra yes are owner class U | Recomputed from `review261112_owner_labels.json` and the Terra labels | Right |
| Reply-only decoding by Terra pass: 66.7% against 32.3% | `c2_by_judge_report.json` 0.667, 0.323, difference 0.345 [0.317, 0.370] | Right |
| `rows.py` changed between generation and analysis only in `file_sha256` | `diff` of the `b1e4c29b…` copy and the current `ba1e1e03…` file: that function only | Right |
| Challenge wording "83 to 92%" for D2 | The files give 0.823 to 0.915 | Wrong: 82 to 91% |
| Challenge: C2 and C3 have "no interval or test against D2" | Both have bootstrap intervals. The C2 addendum has the drop from D2: 0.40 to 0.45, each interval above zero (state 16 against 17) | Out of date. Still missing: a null for C3 and a same-state test |
| Challenge wording "this signal mostly comes from the description" | Codex: an accuracy is not a share of the signal. | Codex is right. Say what each control scores |

New facts from the agent's checks on 13 Nov (not in the earlier reviews):

- 47 of the 50 description wordings contain the role word itself (`../261008_base_persona_map/descriptions_third_person.json`). The 3 others are teenager 1 and 3 ("teenage") and pirate 2 ("seafaring rogue"). So a held-out wording still names the role.
- C3 uses one fixed sentence only.

---

## 5. Owner decisions

None yet.
