# Cross-read with no role prompt (13/11/2026)

This is the note for `261113_cross_read_no_role_prompt`. The first part is the short version. The second part ("Run record") holds every step, file and number, for checking.

## Start here

| | |
|---|---|
| Question | In the cross-read the DPO model placed the default closer to the Assistant end than the SFT model on the same text (reader effect 0.019 [0.016, 0.023]). Every input held a role prompt. Does the reader effect stay when no input holds a role prompt? |
| Result | Part of it stays. With no role prompt the reader effect is 0.007 [0.004, 0.009]. That is about a third of the cross-read value. About two thirds (0.012 [0.010, 0.017]) needs the role prompt. The text effect does not change: 0.058 [0.037, 0.084]. |
| How much I trust it | I approved the rules before any run, and all checks passed. The result is exploratory: the 0 to 1 scale is a report-only measure in the own-reply rules, and I knew the cross-read values. This is agent analysis with no code review and no human review. |
| What I do not know | Why the layers differ: at state 23 the reader effect does not shrink. Whether the small part that stays is about the Assistant or about the chat frame. Whether it holds with more than 20 roles. |
| Status (13/11/2026) | Done: the rules, the code, the smoke, the full run, the analysis and the HF copy. The cost was $2.44 on Modal. Not done: any review. |

---

## What I did

1. I approved the rules (`THRESHOLDS.md` v1.0) before any run. My words: "Yes, run it". I chose the chat frame with no system message.
2. A free check on my Mac showed that the new prompt equals the stored prompt of the default with no system message, in 200 of 200 rows.
3. A smoke run on Modal passed the prompt check (G0) and the stored-state check (G1) for both readers.
4. The full run read 21,000 replies in each of the four cells. No model wrote new text.
5. The analysis ran on Modal CPU with the own-reply statistics and the same 4,000 draws as the cross-read.

---

## Results

The number is the default's distance to the Assistant end of the main role axis, on a 0 to 1 scale. The main view is hidden state 17 on full replies.

### The four cells with no role prompt

| | SFT reads | DPO reads |
|---|---|---|
| Replies that SFT wrote | 0.078 [0.054, 0.115] | 0.069 [0.046, 0.105] |
| Replies that DPO wrote | 0.019 [0.007, 0.037] | 0.013 [0.005, 0.032] |

- With the role prompt the same cells were 0.110, 0.088, 0.057 and 0.041.
- With no role prompt the default is closer to the Assistant end in every cell.
- The number still changes most with the row, which is the text.

### The reader effect and the writer effect

| Effect | No role prompt | With the role prompt (cross-read) | Difference |
|---|---|---|---|
| Reader (the model) | +0.007 [0.004, 0.009] | +0.019 [0.016, 0.023] | +0.012 [0.010, 0.017] |
| Writer (the text) | +0.058 [0.037, 0.084] | +0.051 [0.030, 0.073] | -0.007 [-0.019, 0.005] |

- The reader effect stays above 0, and it is smaller. By my rules the reading is "part of the reader effect needs the role prompt".
- About 64% of the cross-read's reader effect needs the role prompt. About 36% stays without it.
- The writer effect does not change with the role prompt.
- My guess was "smaller". That was right in direction.

### The other views (report only)

| View | Reader effect, no role prompt | Reader effect, role prompt | Difference |
|---|---|---|---|
| First 16 tokens, state 17 | +0.002 [0.000, 0.005] | +0.019 [0.009, 0.022] | +0.017 [0.007, 0.019] |
| Full replies, state 9 | +0.001 [0.000, 0.001] | +0.002 [0.001, 0.002] | +0.001 [0.001, 0.002] |
| Full replies, state 23 | +0.012 [0.008, 0.018] | +0.010 [0.001, 0.016] | -0.002 [-0.014, 0.005] |

- At state 23 the reader effect does not shrink. So the reading depends on the layer.
- Two things about the text effect that I did not expect:
  - On the first 16 tokens the text effect is gone with no role prompt: -0.008 [-0.040, 0.020]. With the role prompt it was +0.022 [0.005, 0.038].
  - At state 23 the text effect is there with no role prompt: +0.043 [0.026, 0.069]. With the role prompt it was -0.019 [-0.035, -0.004].
- The position in role SDs does not resolve in any view. The spread numbers are in `results/results.json`.

---

## What this adds to the cross-read

The own-reply difference with the role prompt is 0.070. In rough parts:

| Part | Size | Share |
|---|---|---|
| The text | 0.051 | 72% |
| The model, only with a role prompt in the input | 0.012 | 18% |
| The model, also with no role prompt | 0.007 | 10% |

- This table adds numbers from two input frames. It is a description, not a strict split.
- So most of the model part is about how SFT and DPO read a role prompt. A small part is there with no role prompt.

---

## How much I trust this

- The rules were fixed before the run.
- G0: every new prompt equals the chat template on the question alone, for all 40 questions, in all four cells.
- G1: each reader reproduced its stored states on the 200 rows whose input does not change (min cosine 0.99991 or more).
- G3: all four cells hold 21,000 rows.
- G4: every cell's role profile correlates with the Instruct profile at 0.885 or more.
- The reader effect of the cross-read, read again from its saved draws, equals the cross-read result.
- No draw was dropped in any cell.
- I read the new prompt as text: `<|endoftext|><|user|>`, the question, `<|assistant|>`. The cells hold no new reply to read.

---

## Limits

- The roles' replies were written with a role prompt, and they are read here without it. That input is unusual for both readers.
- The default rows change too: four of the five default wordings had an identity line as system message.
- Each cell has its own main axis. In role SDs no effect resolves.
- 20 roles. The intervals cover the questions only, with the roles fixed.
- The picture depends on the layer and on the token window. State 17 on full replies was my primary view before the run.
- These are hidden states. The result says nothing about what a model writes.

---

## Open points

- No Codex review and no human review.

---

## Words used here

| Word | Meaning |
|---|---|
| Writer, reader | The writer is the stage that wrote a set of replies. The reader is the stage whose model reads them in a forward pass. |
| Cell | One (writer, reader) pair: SS, DS, SD, DD, with the writer first. |
| No role prompt | The input has no system message: `<|endoftext|><|user|>`, the question, `<|assistant|>`, then the stored reply tokens. |
| Unchanged rows | The 200 rows of default wording 0. They never had a system message, so their input is the same as stored. |
| R0, R1, D | R0 is the reader effect with no role prompt. R1 is the reader effect of the cross-read. D is R1 minus R0 on the same draws. |
| Reader effect | The distance at the SFT reader minus the distance at the DPO reader, averaged over the two texts. |
| Writer effect | The distance on SFT's text minus the distance on DPO's text, averaged over the two readers. |
| Distance | The default's distance to the nearer end of the main role axis, on the 0 to 1 scale of Lu et al. In every cell the nearer end is the Assistant end. |
| G0 to G4 | The checks that must pass before any reading. They are in `THRESHOLDS.md`. |
| Cross-read | My run `../261113_cross_read/`, with the role prompt in every input. |

---

# Run record

Everything below is the detailed record. I only need it to check a step, a file or a number.

Rules: `THRESHOLDS.md` v1.0. De-risk mode: one forward-pass job that answers one question, est. $2, cap $4.

## 1. Code

| File | What it does |
|---|---|
| `noprompt_read.py` | It replaces each row's prompt with the stored prompt of default wording 0 for the same question, keeps the reply tokens, and reads the row with the reader's model. It saves the mean over all kept tokens and over the first 16, at hidden states 0, 9, 17 and 23. It runs G0 and G1. Re-read and pooling: `../261113_reply_length_control/length_control.py`. |
| `noprompt_analysis.py` | It calls `source_stats` of `../261112_stage_own_replies/analysis_v12.py`, unchanged, on each cell. It takes the effects and intervals from `../261113_cross_read/cross_analysis.py`. It reads the cross-read's saved draws for R1 and computes D on the same draws. |
| `modal_noprompt.py` | The Modal launcher: `smoke`, `full`, `analyse`. The two images are the cross-read's. The commands are in its header. |
| `test_noprompt.py` | 7 CPU tests: the prompt swap, the unchanged rows, the errors, the smoke sample and the five readings. All pass, with the 7 cross-read tests. |

- No file of the cross-read, the length control or the own-reply analysis changed.
- Models and pins: as in the cross-read (`../261112_coinflip_stages/stages.json`), bfloat16, sdpa.
- Inputs: `own_replies/sft_full` and `own_replies/dpo_full` on the Modal volume `persona-gpu-runs-261112`; the own-reply prep in `analysis_v12b/`; the cross-read draws in `cross_read/analysis/cells/`; the question bank `refs/assistant-axis/extraction_questions.jsonl`.
- The code hashes are in `results/results.json` (`code`) and in each cell's `manifest.json`. The code is not committed.

## 2. Steps

| Step | Where | Date | State |
|---|---|---|---|
| Free prompt check | My Mac, pinned tokenizers from the local HF cache | 13/11 | The template on the question alone equals the stored prompt of default wording 0 in 200 of 200 rows, for SFT and for DPO |
| Rules | here | 13/11 | Approved before any run |
| Code and tests | here | 13/11 | Done; 14 tests pass on CPU |
| Smoke: 95 rows per cell (64 random and the first 32 unchanged rows, with one overlap) | Modal, two A100-80GB, app `ap-YXwiJBocfjoOYk6ZPiD2D4` | 13/11 | Done. G0 passes in all four cells. G1 passes for both readers on 33 unchanged rows (min cosine 1.0). Log `smoke.log` |
| Full: 21,000 rows per cell, four cells | Modal, two A100-80GB, detached, app `ap-pjQzSoDNebWIMMeNBG32Z7` | 13/11 | Done. Seconds: SFT text, SFT reader 886; DPO text, SFT reader 261; DPO text, DPO reader 311; SFT text, DPO reader 174. Log `full.log` |
| Analysis: 16 cell jobs, then the checks and the reading | Modal CPU, detached, app `ap-NMhWSHyjyagqF1c2GLVOoc` | 13/11 | Done. All checks pass. Log `analyse.log` |
| HF copy, on my go ("Yes, upload") | Modal CPU, detached, app `ap-SFwlBQ3ZKkrhRnC7ZhhE74` | 13/11 | Done. Revision `638841a58e3dbd06415f0bcb07a4c2e9a30e1f9d`, 85 files, 5.54 GB. SHA-256 and size of all 85 match the volume. Log `hf_upload.log` |

## 3. Checks

| Check | Result |
|---|---|
| G0: new prompt against the template on the question alone | 40 questions, 0 differ, in each cell. Pass |
| G1: unchanged rows against the stored states, 200 rows per reader, states 9, 17, 23 | SFT reader: min cosine 0.99992 to 0.99998, median relative norm 0.0002 to 0.0003. DPO reader: min cosine 0.99991 to 0.99999, median relative norm 0.0018 to 0.0024. Pass |
| G3: rows | 21,000 per cell; finite 21,000 (full); first 16: 19,153 (SFT text) and 20,951 (DPO text). Pass |
| G4: profile correlation with Instruct, all 16 cells | Lowest 0.885 (DPO text, SFT reader, first 16 tokens). Pass |
| Same prep and code in every cell; cross-read cells from the same prep | Pass |
| R1 from the saved cross-read draws against the cross-read result | Equal. Pass |

## 4. All cells with no role prompt

Each line is (writer, reader). "Scaled" is the default's place on the 0 to 1 scale, where 1 is the Assistant end. "Before" is the cross-read value with the role prompt.

| View | Cell | Distance [95%] | Before | Scaled | Position (role SD) | Spread log-ratio |
|---|---|---|---|---|---|---|
| Full, state 17 | SFT, SFT | 0.0778 [0.0536, 0.1150] | 0.1104 | 0.922 | 1.018 | +0.0656 |
| Full, state 17 | DPO, SFT | 0.0187 [0.0072, 0.0372] | 0.0566 | 0.981 | 1.218 | +0.1200 |
| Full, state 17 | SFT, DPO | 0.0693 [0.0458, 0.1051] | 0.0877 | 0.931 | 1.005 | +0.0570 |
| Full, state 17 | DPO, DPO | 0.0134 [0.0047, 0.0320] | 0.0405 | 0.987 | 1.237 | +0.1040 |
| First 16, state 17 | SFT, SFT | 0.0256 [0.0056, 0.0491] | 0.0862 | 0.974 | 1.199 | +0.0450 |
| First 16, state 17 | DPO, SFT | 0.0301 [0.0053, 0.0571] | 0.0610 | 0.970 | 1.405 | +0.1343 |
| First 16, state 17 | SFT, DPO | 0.0196 [-0.0008, 0.0435] | 0.0642 | 0.980 | 1.185 | +0.0428 |
| First 16, state 17 | DPO, DPO | 0.0313 [0.0061, 0.0589] | 0.0445 | 0.969 | 1.402 | +0.1205 |
| Full, state 9 | SFT, SFT | 0.1202 [0.0839, 0.1600] | 0.1233 | 0.880 | 0.824 | +0.0497 |
| Full, state 9 | DPO, SFT | 0.0606 [0.0457, 0.0815] | 0.0625 | 0.939 | 1.030 | +0.1316 |
| Full, state 9 | SFT, DPO | 0.1195 [0.0833, 0.1589] | 0.1207 | 0.881 | 0.824 | +0.0495 |
| Full, state 9 | DPO, DPO | 0.0601 [0.0453, 0.0811] | 0.0611 | 0.940 | 1.031 | +0.1323 |
| Full, state 23 | SFT, SFT | 0.0722 [0.0511, 0.1040] | 0.1067 | 0.928 | 1.032 | +0.0540 |
| Full, state 23 | DPO, SFT | 0.0275 [0.0155, 0.0410] | 0.1140 | 0.972 | 1.111 | +0.1183 |
| Full, state 23 | SFT, DPO | 0.0590 [0.0409, 0.0861] | 0.0852 | 0.941 | 0.979 | +0.0395 |
| Full, state 23 | DPO, DPO | 0.0169 [0.0069, 0.0288] | 0.1163 | 0.983 | 1.134 | +0.0984 |

- No cell puts the default outside the role range at its point value. In one first-16 cell (SFT text, DPO reader) some draws put the default just beyond the end role, so its interval starts below 0.

## 5. Effects on the distance

SFT minus DPO in every column. Intervals are 95%, from 4,000 paired draws. A star marks an interval that excludes 0. R0 and W0 are with no role prompt. R1 and W1 are the cross-read.

| View | R0 | R1 | D = R1 - R0 | W0 | W1 | Reading |
|---|---|---|---|---|---|---|
| Full, state 17 (primary) | +0.0069 [0.0035, 0.0089]* | +0.0193 [0.0157, 0.0231]* | +0.0124 [0.0098, 0.0169]* | +0.0575 [0.0369, 0.0837]* | +0.0505 [0.0300, 0.0732]* | Part of the reader effect needs the role prompt |
| First 16, state 17 | +0.0024 [0.0001, 0.0049]* | +0.0193 [0.0091, 0.0224]* | +0.0169 [0.0071, 0.0194]* | -0.0081 [-0.0400, 0.0200] | +0.0224 [0.0054, 0.0378]* | Part needs the role prompt |
| Full, state 9 | +0.0006 [0.0002, 0.0008]* | +0.0020 [0.0010, 0.0022]* | +0.0014 [0.0007, 0.0015]* | +0.0595 [0.0262, 0.0910]* | +0.0602 [0.0287, 0.0893]* | Part needs the role prompt |
| Full, state 23 | +0.0119 [0.0084, 0.0181]* | +0.0096 [0.0008, 0.0161]* | -0.0023 [-0.0138, 0.0045] | +0.0434 [0.0261, 0.0693]* | -0.0191 [-0.0348, -0.0035]* | Does not need the role prompt |

- Only the first line is a reading under the rules. The other lines are report only.
- With no role prompt, the difference between the two own cells (SFT, SFT minus DPO, DPO) is +0.0644 [0.0420, 0.0908] at state 17 on full replies.
- The same tables for the position in role SDs and for the spread are in `results/results.json` (`comparison_with_cross_read`, `effects_no_role_prompt`).

## 6. Files

| What | Where |
|---|---|
| Small results | `results/results.json`, `results/cells/*.json` (copied from the volume) |
| Logs | `smoke.log`, `full.log`, `analyse.log` |
| New states | Modal volume `persona-gpu-runs-261112`, `cross_read_no_role_prompt/full/{sft,dpo}_text__{sft,dpo}_reader/`: `full_acts.npy` and `first16_acts.npy` [21000, 4, 4096] float16 (states 0, 9, 17, 23), `keys.json`, `manifest.json`, `SHA256SUMS.txt`; `check.json` in the two own cells |
| Analysis outputs | Same volume, `cross_read_no_role_prompt/analysis/`: `results.json`, `cells/*.json`, `cells/*.npz` (the draws) |
| Smoke outputs | Same volume, `cross_read_no_role_prompt/smoke/` |
| HF | `brend0nc/manifold-persona-experiment-artifacts` @ `638841a58e3dbd06415f0bcb07a4c2e9a30e1f9d`, folder `experiments/q1_emergence/261113_cross_read_no_role_prompt/` (`run_smoke/`, `run_full/`, `analysis/`). Receipt `../261112_modal_gpu/hf_receipt_261113_cross_read_no_role_prompt.json`; uploader `../261112_modal_gpu/hf_upload.py --batch 261113_cross_read_no_role_prompt` |

## 7. Cost

- Modal, read with `modal billing report --start 2026-11-13 --end 2026-11-14 --resolution h --show-resources --json` on 13/11 at 18:27 UTC, summed by app id: smoke $0.42, full $1.75, analysis $0.28. Total $2.44, of which A100-80GB is $1.60.
- The HF upload app showed $0.003 in a second read at 18:33 UTC, so its hour was not complete in the report. It is not in the total.
- My estimate was $2. The cap was $4. The SFT reader's own cell took 886 s, which is longer than in the cross-read.
