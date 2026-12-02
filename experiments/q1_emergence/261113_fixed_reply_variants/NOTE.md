# Fixed-reply variants of the Instruct prompt-only control (13/11/2026)

This is the note for `261113_fixed_reply_variants`. The first part is the short version. The second part ("Run record") holds every step, file and number, for checking.

## Start here

| | |
|---|---|
| Question | Does the result of the Instruct prompt-only control depend on the one fixed neutral reply? The control (`../261112_instruct_prompt_only/`) found that the reply map and the prompt-only map agree at 0.706, with a paired gap of 0.195 [0.066, 0.315]. |
| Result | No. Four other fixed replies give the same result. The agreement is 0.663 to 0.707 (0.706 before), and the gap stays above 0 for each reply at states 17, 9 and 23. A reply that accepts the role does not move the prompt-only map toward the reply map. |
| How much I trust it | The rules were fixed before any code and any number. Both checks passed: the job reproduced pod A's states and the control's states (cosines 1.000). The analysis reproduces the control's numbers exactly. This is agent analysis and report only. I have not reviewed the results myself yet. No independent human has reviewed them. |
| What I do not know | Whether a reply in the role's own voice closes the gap. No fixed text can test that, because a fixed text is the same for every role. The result is for Instruct only. |
| Status (13/11/2026 22:06 SAST) | Done: the rules, the Modal run ($0.20), the checks and the analysis on my Mac. Not done: the HF copy, the vault log, my own review and the limit line in the draft. The HF uploader and the vault text are ready (run record, section 9). |

---

## What I did

1. An agent proposed four other fixed replies with their exact text. I chose: "All four".
2. The rules came next (`THRESHOLDS.md` v1.0, 19:26 SAST), before any code.
3. I gave the go: "Yes, run it". One Modal job put each fixed reply after pod A's 4,200 prompts. It took 208 s.
4. The job first ran two checks, and both passed.
5. The exact model input was read for 4 prompts of each reply before any summary number.
6. The analysis ran on my Mac with pod A's map code: 50 halves, 2,000 draws, 9,999 permutations.

---

## The fixed replies

| Name | Tokens | What it changes |
|---|---|---|
| `old` | 29 | Nothing. It is the control's reply, run again as a check. |
| `short` | 6 | Length only: "That is a good question." It is the start of `old`. |
| `long` | 128 | Length only: `old` plus six more neutral sentences. 128 is the median length of pod A's real replies. |
| `words` | 29 | Words only, with no "I". |
| `role` | 29 | The reply says that it plays the role. It has no role word. |

The exact text is in `replies.json`.

---

## Results

All numbers are in `results_full/fixed_reply_results.json`. The tables use hidden state 17. Intervals are 95%.

### The gap holds for every fixed reply

| Reply | Prompt-only map with itself (M1) | Reply map against prompt-only map (M2) | Gap (D2 - M2) |
|---|---|---|---|
| `old` (the control) | 0.905 [0.829, 0.936] | 0.706 [0.541, 0.825] | 0.195 [0.066, 0.315] |
| `short` | 0.919 [0.849, 0.951] | 0.707 [0.545, 0.823] | 0.194 [0.068, 0.313] |
| `long` | 0.894 [0.806, 0.928] | 0.669 [0.492, 0.805] | 0.232 [0.085, 0.360] |
| `words` | 0.851 [0.755, 0.904] | 0.677 [0.495, 0.807] | 0.224 [0.086, 0.371] |
| `role` | 0.932 [0.867, 0.957] | 0.663 [0.464, 0.808] | 0.238 [0.083, 0.392] |

- The reply map with itself (D2) is 0.901 [0.797, 0.939].
- The gap is above 0 for `short`, `long` and `words`. By my rule 3 that reads: "the result does not depend on the one fixed reply".
- States 9 and 23 agree: the gap is above 0 for each reply (0.358 to 0.422 at state 9, 0.150 to 0.230 at state 23).
- Each reply alone gives a role map (rule 1): each lower bound of M1 is at least 0.5 and each p is 0.0001, at all three states.

### The size of the agreement changes little

| Reply | M2 minus M2 of `old` | Reading by rule 4 |
|---|---|---|
| `short` | 0.001 [-0.036, 0.033] | No evidence of a change |
| `long` | -0.037 [-0.075, -0.005] | The agreement goes down a little |
| `words` | -0.029 [-0.090, 0.023] | No evidence of a change |
| `role` | -0.043 [-0.116, 0.009] | No evidence of a change |

- The long reply lowers the agreement a little. It is larger at state 23 (-0.079 [-0.137, -0.019]) and includes 0 at state 9.
- So a fixed reply with the length of a real reply does not close the gap.

### A reply that accepts the role gives no support for reason 3

- Reason 3 said: the neutral reply does not fit the role, and this causes the gap.
- The `role` reply moved M2 by -0.043 [-0.116, 0.009]. By my rule 5 that reads: "no evidence for reason 3 from this reply".
- The point value went down, not up. The agent's guess before the run was "up a little", and it was wrong.

### The prompt-only maps of two fixed replies are close, but not the same

| | Lowest | Highest |
|---|---|---|
| Agreement between the maps of two replies (10 pairs) | 0.826 (`words` and `role`) | 0.897 (`old` and `short`) |
| Difference to the two maps' own M1 | 0.013 (`old` and `long`) | 0.065 (`words` and `role`) |

- The interval of each difference is above 0, at all three states. By my rule 6 that reads: "the replies give different prompt-only maps", for every pair.
- The differences are small against the gap to the reply map (0.19 to 0.24).
- So the fixed text changes the prompt-only map a little. It does not change how far that map is from the reply map.

---

## How much I trust this

- The rules did not change after 19:26 SAST. The file hash is in the run record.
- Check 1 passed: 8 pod A states were reproduced, all cosines 1.000.
- Check 2 passed: the `old` reply gave the control's 4,200 stored states again. The lowest cosine is 0.99999996 at states 9, 17 and 23.
- Check 3 passed: the analysis gives the control's numbers again (0.905, 0.901, 0.706, 0.195), to all digits.
- Check 4 was done: the 20 saved model inputs are as planned.
- No draw was undefined in any interval.
- There is no correction for the number of replies and pairs. All results are report only.
- This is agent analysis. I approved the replies, the rules and the run. I have not reviewed the results. No independent human has reviewed them.

---

## Open points

- `short`, `long` and `words` fit no role. They test "this one text" and "this length" only.
- `role` changes two things at once: the words and the statement that the reply plays the role.
- A reply in the role's own voice is not tested. That is the same as reason 1 (the reply's own words), which the word-count check of the control supports.
- The files are not on HF, and the run is not in the vault log. I gave the go for both on the session board at 22:00 SAST. The agent's permission check did not accept a go that another session relayed. Both wait for my go in the session itself.
- `research/PLAN.md` is not updated. It needs my go.
- The draft still says that the control used one fixed reply. A new limit line needs my decision and belongs to the session that owns the draft.
- Before an external claim: `/challenge-result` and the `presenting-results` guide.

---

## Words used here

| Word | Meaning |
|---|---|
| Pod A | My run `../261029_instruct_persona_map/`: OLMo-2-7B Instruct replies to role prompts, with their stored states. |
| Control | My run `../261112_instruct_prompt_only/`: one fixed neutral reply after each pod A prompt. |
| Fixed reply | One text that follows every prompt in place of the model's own reply. |
| Role map | The table of distances between the role vectors. |
| Reply map | The role map from the states of the roles' own replies (pod A). |
| Prompt-only map | The role map from the states of one fixed reply after each role prompt. |
| Split-half r | The correlation of a map from one half of the questions and wordings with the map from the other half. |
| D2 | The split-half r of the reply map (0.901). |
| M1 | The split-half r of a prompt-only map. |
| M2 | The agreement between the reply map from one half and a prompt-only map from the other half. |
| Gap | D2 minus M2, paired over the 2,000 draws. |
| State 17 | Hidden state 17, pod A's primary state. |
| Reason 3 | One open reason for the gap: the fixed neutral reply does not fit the role, and this changes the states. |

---

# Run record

Everything below is the detailed record. I only need it to check a step, a file or a number.

Mode: de-risk (one small forward-pass job that answers one question). Rules: `THRESHOLDS.md` v1.0, sha256 `90ebef435573…`, the same before and after the run.

## 1. Steps (13/11/2026, SAST)

| Time | Step | State |
|---|---|---|
| 19:26 | `THRESHOLDS.md` v1.0 and `replies.json` | Written before any code |
| 19:28 | `extract_replies.py`, `modal_fixed_reply.py`, `test_extract_replies.py` | 5 tests pass on the Mac (fake model, cached tokenizer) |
| 19:39 | Full run on Modal, app `ap-3aG88BQS08HmrcInVQEk3q`, one A100-SXM4-80GB, detached | Done 19:42:58. The script took 208.2 s. Log: `full.log`, remote log `run_full_remote.log` |
| 19:43 | States copied to `run_full/` with `modal volume get` | `shasum -c SHA256SUMS.txt`: 7 of 7 OK |
| 19:44 | Model inputs read (`run_full/examples.json`, 20 inputs) | All as planned |
| 19:44 to 19:55 | `analysis_fixed_reply.py` on the Mac (2,000 draws, 9,999 permutations, 50 halves) | Exit 0. `results_full/fixed_reply_results.json`, log `analysis_full.log` |

- `analysis_fixed_reply.py` and `test_analysis_fixed_reply.py` were written during the GPU run, after the rules. 3 tests pass.
- Before the full analysis, two quick runs of the analysis code used the control's stored states only (100 draws). They printed the control's numbers and no new number.
- One change to the analysis code came after its first test and before the full analysis: an interval with an undefined draw now gets the reading "the interval is undefined; no reading". No interval in the results is undefined.

## 2. Model, data and settings

| Item | Value |
|---|---|
| Model | `allenai/OLMo-2-1124-7B-Instruct`, revision `470b1fba1ae01581f270116362ee4aa1b97f4c84`, bfloat16, sdpa |
| Libraries | torch 2.13.0+cu129, transformers 4.47.1, numpy 2.5.2 (pod A's versions) |
| Prompts | Pod A's 4,200 prompts from the control's `inputs/c3_prompts.jsonl` (checked against its `SHA256SUMS.txt`), same order as the control |
| State | Mean over the tokens of the fixed reply, pod A's `pool_spans`, batch size 32. Saved hidden states 9, 17, 23 as float16 |
| Map code | Pod A's `analysis.py`: `make_halves` (seed 0, 50 halves), `map_panel`, `make_draws` (seed 20261030, 2,000 draws), `one_half_null` (seed 20261031, 9,999 permutations) |
| Roles | Pod A's 20 roles, without `default`; 40 questions; 5 wordings |

Commands, from the repo root:

- `.venv/bin/modal run --detach experiments/q1_emergence/261113_fixed_reply_variants/modal_fixed_reply.py --step full`
- `.venv/bin/modal volume get persona-gpu-runs-261112 fixed_reply/full/ experiments/q1_emergence/261113_fixed_reply_variants/run_full/` (the files were then moved up from `run_full/full/`)
- `.venv/bin/python -I experiments/q1_emergence/261113_fixed_reply_variants/analysis_fixed_reply.py --run experiments/q1_emergence/261113_fixed_reply_variants/run_full --out experiments/q1_emergence/261113_fixed_reply_variants/results_full`
- `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest experiments/q1_emergence/261113_fixed_reply_variants/` (8 passed)

## 3. Files and hashes

| File | sha256 (start) | What it holds |
|---|---|---|
| `THRESHOLDS.md` | `90ebef435573` | Rules v1.0 |
| `replies.json` | `43dadf5cda37` | The five reply texts. The same hash is in `run_full/manifest.json`. |
| `extract_replies.py` | `9c358fe6944e` | The GPU job. The same hash is in `run_full/manifest.json`. |
| `analysis_fixed_reply.py` | `3f27a6bbdfb1` | The analysis |
| `results_full/fixed_reply_results.json` | `72fabecc3de4` | All results |
| `run_full/SHA256SUMS.txt` | `07355ebe1c27` | Checksums of the 4 state files, `keys.json`, `examples.json`, `manifest.json` |

- Modal volume `persona-gpu-runs-261112`: `fixed_reply/full/` (the same 8 files) and `fixed_reply/full.log`.
- `run_full/acts_{short,long,words,role}.npy`: 4,200 x 3 states x 4,096, float16, 103 MB each. Git ignores them.
- The `old` states were not saved again. The analysis reads them from the control's `run_c3_full/c3_acts.npy`.

## 4. Checks

| Check | Result | Where |
|---|---|---|
| 1. Environment: 8 pod A replies pooled again, state 17 | Cosines 0.99999997 to 0.99999999; pass (limit 0.99) | `run_full/manifest.json`, `environment_check` |
| 2. `old` against the control's stored states, 4,200 prompts | Lowest cosine 0.99999996 at states 9, 17 and 23; pass (limit 0.99) | `run_full/manifest.json`, `old_check` |
| 3. The analysis reproduces the control | M1, D2, M2, D2 - M2 with their interval ends and p: equal to `../261112_instruct_prompt_only/results_full/c3_results.json` at states 17, 9 and 23 | `results_full/fixed_reply_results.json`, `states.*.reproduction_check` |
| 4. Exact model inputs | 20 inputs (pirate, toddler, counselor, default; 5 replies). Each ends with the assistant opening and the reply text. Each span has the reply's token count. | `run_full/examples.json` |

- Seconds for each reply in the job: `old` 33.5, `short` 25.3, `long` 66.2, `words` 33.5, `role` 33.8.
- The states of two replies differ a lot. The median cosine with the `old` state at state 17 is 0.785 (`short`), 0.827 (`long`), 0.809 (`words`) and 0.622 (`role`). This check is not in the rules. It shows that the four files are not copies of the control.

## 5. Results by state

Source: `results_full/fixed_reply_results.json`, keys `states.<state>.replies.<reply>` and `states.<state>.pairs`. The same lines are in `analysis_full.log`.

State 17 (D2 0.901 [0.797, 0.939]):

| Reply | M1 | M2 | D2 - M2 | M2 - M2_old | M2 / sqrt(D2 x M1) |
|---|---|---|---|---|---|
| `old` | 0.905 [0.829, 0.936] | 0.706 [0.541, 0.825] | 0.195 [0.066, 0.315] | | 0.782 |
| `short` | 0.919 [0.849, 0.951] | 0.707 [0.545, 0.823] | 0.194 [0.068, 0.313] | 0.001 [-0.036, 0.033] | 0.777 |
| `long` | 0.894 [0.806, 0.928] | 0.669 [0.492, 0.805] | 0.232 [0.085, 0.360] | -0.037 [-0.075, -0.005] | 0.746 |
| `words` | 0.851 [0.755, 0.904] | 0.677 [0.495, 0.807] | 0.224 [0.086, 0.371] | -0.029 [-0.090, 0.023] | 0.773 |
| `role` | 0.932 [0.867, 0.957] | 0.663 [0.464, 0.808] | 0.238 [0.083, 0.392] | -0.043 [-0.116, 0.009] | 0.723 |

State 9 (D2 0.890 [0.744, 0.933]):

| Reply | M1 | M2 | D2 - M2 | M2 - M2_old | M2 / sqrt(D2 x M1) |
|---|---|---|---|---|---|
| `old` | 0.827 [0.701, 0.896] | 0.515 [0.321, 0.710] | 0.375 [0.157, 0.552] | | 0.601 |
| `short` | 0.746 [0.555, 0.846] | 0.532 [0.335, 0.716] | 0.358 [0.149, 0.528] | 0.017 [-0.060, 0.091] | 0.653 |
| `long` | 0.870 [0.762, 0.921] | 0.468 [0.261, 0.686] | 0.422 [0.176, 0.610] | -0.047 [-0.102, 0.012] | 0.532 |
| `words` | 0.812 [0.672, 0.892] | 0.489 [0.279, 0.700] | 0.401 [0.163, 0.595] | -0.026 [-0.083, 0.023] | 0.575 |
| `role` | 0.721 [0.541, 0.844] | 0.524 [0.320, 0.705] | 0.366 [0.166, 0.538] | 0.009 [-0.079, 0.079] | 0.654 |

State 23 (D2 0.901 [0.801, 0.939]):

| Reply | M1 | M2 | D2 - M2 | M2 - M2_old | M2 / sqrt(D2 x M1) |
|---|---|---|---|---|---|
| `old` | 0.885 [0.796, 0.930] | 0.750 [0.623, 0.841] | 0.151 [0.053, 0.243] | | 0.840 |
| `short` | 0.920 [0.840, 0.954] | 0.751 [0.627, 0.850] | 0.150 [0.039, 0.246] | 0.001 [-0.053, 0.046] | 0.825 |
| `long` | 0.875 [0.776, 0.922] | 0.671 [0.522, 0.804] | 0.230 [0.091, 0.362] | -0.079 [-0.137, -0.019] | 0.756 |
| `words` | 0.843 [0.734, 0.909] | 0.719 [0.564, 0.828] | 0.183 [0.068, 0.299] | -0.031 [-0.087, 0.017] | 0.824 |
| `role` | 0.921 [0.848, 0.950] | 0.719 [0.546, 0.832] | 0.182 [0.058, 0.317] | -0.031 [-0.118, 0.027] | 0.789 |

- Every M1 has p 0.0001. The 99th percentile of each null is 0.17 to 0.22.

Pairs of replies, state 17. X is the agreement of the two prompt-only maps. The last column is (M1_j + M1_k) / 2 - X:

| Pair | X | Mean M1 minus X |
|---|---|---|
| `old`, `short` | 0.897 [0.816, 0.925] | 0.015 [0.008, 0.036] |
| `old`, `long` | 0.887 [0.802, 0.921] | 0.013 [0.005, 0.027] |
| `old`, `words` | 0.854 [0.761, 0.899] | 0.024 [0.012, 0.048] |
| `old`, `role` | 0.888 [0.798, 0.920] | 0.031 [0.015, 0.064] |
| `short`, `long` | 0.869 [0.776, 0.904] | 0.037 [0.022, 0.075] |
| `short`, `words` | 0.857 [0.764, 0.902] | 0.027 [0.012, 0.058] |
| `short`, `role` | 0.889 [0.804, 0.926] | 0.036 [0.020, 0.070] |
| `long`, `words` | 0.831 [0.726, 0.885] | 0.041 [0.017, 0.087] |
| `long`, `role` | 0.864 [0.758, 0.904] | 0.049 [0.026, 0.097] |
| `words`, `role` | 0.826 [0.711, 0.883] | 0.065 [0.028, 0.129] |

- States 9 and 23: X is 0.683 to 0.834 and 0.803 to 0.878. Each difference is above 0 (0.012 to 0.071 and 0.018 to 0.080).

## 6. Rule outcomes

| Rule | Outcome |
|---|---|
| 1. The prompt alone gives a role map with reply k | Yes for all five replies at states 17, 9 and 23 |
| 2. The gap holds for reply k | Yes for all five replies at states 17, 9 and 23 |
| 3. The result does not depend on the one fixed reply | "the result does not depend on the one fixed reply" (state 17) |
| 4. Size | `short`, `words`, `role`: no evidence of a change at any state. `long`: down at states 17 and 23, includes 0 at state 9. |
| 5. `role` and reason 3 | "no evidence for reason 3 from this reply" at states 17, 9 and 23 |
| 6. Two prompt-only maps | "give different prompt-only maps" for all 10 pairs at states 17, 9 and 23 |

The agent's guess before the run (`THRESHOLDS.md`): M2 between 0.55 and 0.85 for `short`, `long` and `words` (right), and M2 up a little for `role` (wrong: the point went down).

## 7. Cost

| Item | Value |
|---|---|
| Modal app `ap-3aG88BQS08HmrcInVQEk3q` | $0.2049: A100-80GB $0.1511, memory $0.0309, CPU $0.0229 |
| Source | `modal billing report --start 2026-11-13 --end 2026-11-14 --resolution h --show-resources --json`, read 13/11 17:56 UTC |
| Estimate before the run | $0.30 to $0.50, hard stop about $1.15 |
| Analysis | Mac CPU, $0 |

## 8. My words (13/11/2026)

1. "All four" (on the four candidate replies)
2. "explain what this does as one sentence"
3. "why does this run need to happen, answer this as one sentence?"
4. "Yes, run it" (the go for the Modal run, with the rules)
5. "1. Yes: I upload the files to HF and log the run in the vault." (on the session board, 22:00 SAST; a relay session passed it on; the board's outbox has it as message `1bf065c9` for this session)

## 9. Not done

- No HF upload. The files are on the Modal volume and on my Mac. The uploader `hf_upload.py` is ready and has not run. It takes `fixed_reply/full/` and `fixed_reply/full.log` from the Modal volume and `results_full/fixed_reply_results.json` and `analysis_full.log` from this folder, makes one commit, checks SHA-256 and size of each file, and writes `hf_receipt_261113_fixed_reply.json`. The launcher log `full.log` stays local, because it holds my Modal workspace name. Command, from the repo root: `.venv/bin/modal run experiments/q1_emergence/261113_fixed_reply_variants/hf_upload.py`
- At 22:02 SAST the agent's permission check stopped the upload and the vault edits, because the go came through another session. One row went into the vault's experiment index and was removed again. The three vault pages (`Weeks/2026-W46.md`, `Reference/Experiment index.md`, `Reference/Cost log.md`) have the same SHA-256 as before.
- No vault entry (week file, experiment index, cost log) and no `research/PLAN.md` edit. The vault text is ready in the shared notes folder: `fixed_reply_vault_entry_draft_261113.md`.
- No change to the draft, to the control's folder or to pod A's folder.
- No commit.
- No `/challenge-result` pass and no independent human review.
