# Cross-read: SFT and DPO read each other's replies (13/11/2026)

This is the note for `261113_cross_read`. The first part is the short version. The second part ("Run record") holds every step, file and number, for checking.

## Start here

| | |
|---|---|
| Question | On their own replies the default is 0.110 from the Assistant end at SFT and 0.041 at DPO. Does that difference follow the writer (the reply text) or the reader (the model)? |
| Result | Both. The text carries about 72% of the difference (writer effect 0.051 [0.030, 0.073]). The reader carries about 28% (reader effect 0.019 [0.016, 0.023]). On the same text, the DPO model places the default closer to the Assistant end than the SFT model does. |
| How much I trust it | I approved the rules before any run, and all four checks passed. The two stored cells were recomputed exactly. The result is exploratory: the 0 to 1 scale is a report-only measure in the own-reply rules, and I knew the two stored cells. This is agent analysis with no code review and no human review. |
| What I do not know | Whether the reader effect comes from the reply or from the role prompt in the input. Whether it holds with more than 20 roles. Why hidden state 23 gives another picture. |
| Status (13/11/2026) | Done: the rules, the code, the smoke, the full run, the analysis and the HF copy. The cost was $1.33 on Modal. Not done: any review. |

---

## What I did

1. I approved the rules (`THRESHOLDS.md` v1.0) before any run. My words: "Yes, run it".
2. The code reuses the re-read of the length control and the statistics of the own-reply analysis. Nothing in those two files changed.
3. A smoke run on Modal read 64 rows per cell. Each reader reproduced its own stored states (check G1).
4. The full run read 21,000 replies per new cell: SFT read DPO's replies, and DPO read SFT's replies. No model wrote new text.
5. The analysis ran on Modal CPU with the own-reply statistics and the same 4,000 draws.

---

## Results

The number is the default's distance to the Assistant end of the main role axis, on a 0 to 1 scale. The main view is hidden state 17 on full replies.

### The four cells

| | SFT reads | DPO reads |
|---|---|---|
| Replies that SFT wrote | 0.110 [0.082, 0.143] (stored) | 0.088 [0.064, 0.114] (new) |
| Replies that DPO wrote | 0.057 [0.041, 0.075] (new) | 0.041 [0.025, 0.058] (stored) |

- The number changes most with the row. That is the text.
- It also changes with the column. On both texts the DPO reader gives the smaller distance.
- In every cell the default is on the Assistant's side (scaled place 0.89 to 0.96) and inside the role range.

### The two effects

| Effect | Value [95%] | Share of the own-reply difference |
|---|---|---|
| Writer (the text) | +0.051 [0.030, 0.073] | 72% |
| Reader (the model) | +0.019 [0.016, 0.023] | 28% |
| Interaction | +0.007 [0.001, 0.013] | |
| Own-reply difference (writer plus reader) | +0.070 [0.047, 0.096] | 100% |

- Both intervals exclude 0. By my rules the reading is "both".
- I expected "follows the writer". The text does carry most of the difference. It does not carry all of it.
- The reader effect is small, and its interval is narrow, because both readers see the same text in each draw.

### The other views (report only)

| View | Writer effect | Reader effect | Own-reply difference |
|---|---|---|---|
| First 16 tokens, state 17 | +0.022 [0.005, 0.038] | +0.019 [0.009, 0.022] | +0.042 [0.022, 0.057] |
| Full replies, state 9 | +0.060 [0.029, 0.089] | +0.002 [0.001, 0.002] | +0.062 [0.030, 0.091] |
| Full replies, state 23 | -0.019 [-0.035, -0.004] | +0.010 [0.001, 0.016] | -0.010 [-0.027, 0.008] |

- The reader effect has the same sign in all four views. Its size depends on the layer: it is near 0 at state 9.
- At state 23 there is no own-reply difference, and the writer effect has the other sign.

### Spread and position in role SDs (report only)

- Spread: where the SFT-to-DPO difference resolves, it follows the text. On the first 16 tokens the writer effect is -0.095 [-0.145, -0.025] and the reader effect is -0.003 [-0.018, 0.001]. On full replies neither effect resolves (writer -0.085 [-0.165, 0.008]).
- Position in role SDs: neither effect resolves in any view. The own-reply analysis gave the same answer for this measure.

---

## How much I trust this

- The rules were fixed before the run. I had seen the two stored cells, and I expected another result.
- G1: each reader reproduced its own stored states in the smoke (min cosine 0.99999 or more).
- G2: the analysis recomputed the two stored cells and got the stored values (largest difference 7e-18).
- G3: both new cells hold 21,000 rows. The first-16 counts equal the writers' counts in the length control (19,153 and 20,951).
- G4: every cell's role profile correlates with the Instruct profile at 0.935 or more.
- No draw was dropped in any cell.
- The new cells hold no new text, so there was no new reply to read. The inputs are the replies that I read on 13/11 (20 prompts per stage).

---

## Limits

- The role prompt is in every input. The reader effect can come from how each model reads the prompt. In pod C, with no role prompt and Instruct's text, the SFT and DPO readers differ by 0.004 only (0.047 against 0.043).
- Each cell has its own main axis. The 0 to 1 value can change when the end roles move and the default does not. In role SDs the reader effect does not resolve.
- 20 roles. The intervals cover the questions only, with the roles fixed.
- The picture depends on the layer. State 17 was my primary state before the run.
- These are hidden states. The result says nothing about what a model writes.

---

## Open points

- The read with no role prompt is done: `../261113_cross_read_no_role_prompt/`. About two thirds of the reader effect needs the role prompt, and about one third stays without it.
- No Codex review and no human review.

---

## Words used here

| Word | Meaning |
|---|---|
| Writer | The stage that wrote a set of replies. |
| Reader | The stage whose model reads a set of replies in a forward pass. No new text is written. |
| Cell | One (writer, reader) pair. SS and DD are the stored own-reply cells. DS is DPO's text read by SFT. SD is SFT's text read by DPO. |
| Writer effect | The distance on SFT's text minus the distance on DPO's text, averaged over the two readers. |
| Reader effect | The distance at the SFT reader minus the distance at the DPO reader, averaged over the two texts. |
| Interaction | The writer effect at the SFT reader minus the writer effect at the DPO reader. |
| Distance | The default's distance to the nearer end of the main role axis, on the 0 to 1 scale of Lu et al. In every cell the nearer end is the Assistant end. |
| G1 to G4 | The checks that must pass before any reading. They are in `THRESHOLDS.md`. |
| Smoke | A small test run (64 rows per cell) before the full run. |
| Pod C | My run `261029_fixed_text_read_through`, where every stage reads Instruct's replies with no role prompt. |
| Modal | The cloud service where the jobs ran. |

---

# Run record

Everything below is the detailed record. I only need it to check a step, a file or a number.

Rules: `THRESHOLDS.md` v1.0. De-risk mode: one forward-pass job that answers one question, est. $1, cap $3.

## 1. Code

| File | What it does |
|---|---|
| `cross_read.py` | One reader reads one writer's stored prompt ids and kept reply ids. It saves the mean over all kept tokens and over the first 16, at hidden states 0, 9, 17 and 23. It imports the re-read and pooling from `../261113_reply_length_control/length_control.py`. |
| `cross_analysis.py` | It calls `source_stats` of `../261112_stage_own_replies/analysis_v12.py`, unchanged, on each cell, with the own-reply reference profile, masks and 4,000 shared draws (seed 2026111312). It then computes the two effects and the reading. |
| `modal_cross.py` | The Modal launcher: `smoke`, `full`, `analyse`. The GPU image is the length control's. The CPU image is the own-reply analysis's. The commands are in its header. |
| `test_cross_read.py` | 7 CPU tests: the effects add up to the own-reply difference; planted writer-only and reader-only differences give the right reading; the finite-row rule. All pass. |

- The six analysis code files have the same SHA-256 as in the own-reply run (`../261112_stage_own_replies/results/analysis_v12b/results_v12.json`, `code`). Checked on 13/11 before the smoke. The hashes of this run are in `results/results.json` (`code`) and in each cell's `manifest.json` on the volume.
- Models: `allenai/OLMo-2-1124-7B-SFT` @ `1de02c0175118a9de5854aec80a1f970e701e928` and `allenai/OLMo-2-1124-7B-DPO` @ `e34ea60adf…` (pins in `../261112_coinflip_stages/stages.json`), bfloat16, sdpa. Both have the same `tokenizer.json` (sha256 `73fd5254…`).
- Inputs: `own_replies/sft_full` and `own_replies/dpo_full` on the Modal volume `persona-gpu-runs-261112`; the own-reply prep in `analysis_v12b/` on the same volume.
- The code is not committed.

## 2. Steps

| Step | Where | Date | State |
|---|---|---|---|
| Rules | here | 13/11 | Approved before any run |
| Code and tests | here | 13/11 | Done; 7 tests pass on CPU |
| Smoke: 64 rows per cell, two readers | Modal, two A100-80GB, app `ap-Z0VzaxWlIkHGBuUZgAvEs8` | 13/11 | Done. G1 passes for both readers. Log `smoke.log` |
| Full: 21,000 rows per new cell | Modal, two A100-80GB, detached, app `ap-OKdfAcsB39m9UatVWdyoFs` | 13/11 | Done. SFT text read by DPO: 204 s. DPO text read by SFT: 367 s. Log `full.log` |
| Analysis: 16 cell jobs, then the checks and the reading | Modal CPU, detached, app `ap-x9mzshT6V5QewDK5bWTdZ3` | 13/11 | Done. All checks pass. Log `analyse.log` |
| HF copy, on my go ("Yes, upload") | Modal CPU, app `ap-xKnMKFzqp9DFXHS520xxSa` | 13/11 | Done. Revision `25d1c211552f5df5c7c76c458433179e813101ff`, 71 files, 2.77 GB. SHA-256 and size of all 71 match the volume. Log `hf_upload.log` |

## 3. Smoke (64 rows per cell, fixed sample, seed 0)

| Cell | Check G1, states 9, 17, 23: min cosine / median cosine / median relative norm | Finite rows, full / first 16 |
|---|---|---|
| SFT text, SFT reader | 1.0 / 1.0 / 0.0002, pass | 64 / 60 |
| DPO text, SFT reader | not applicable | 64 / 64 |
| DPO text, DPO reader | 0.99999 / 1.0 / 0.0002, pass | 64 / 64 |
| SFT text, DPO reader | not applicable | 64 / 60 |

- G1 says that this code path reproduces each reader's stored states. The two new cells use the same path with the other stage's rows.
- The first-16 counts follow the writer: 4 of the 64 SFT replies are shorter than 16 tokens.

## 4. Checks in the analysis

| Check | Result |
|---|---|
| G2: stored cells recomputed against `results_v12.json` (0 to 1 distance, position, spread; full and first 16) | Largest difference 6.9e-18. Pass |
| G3: rows in the new cells | 21,000 each; finite 21,000 (full); first 16: 20,951 (DPO text) and 19,153 (SFT text). Pass |
| G4: profile correlation with Instruct, all 16 cells | Lowest 0.935 (SFT text, SFT reader, state 17, full). Pass |
| Same prep and code in every cell | Pass |

## 5. All cells

Each line is (writer, reader). "Scaled" is the default's place on the 0 to 1 scale, where 1 is the Assistant end.

| View | Cell | Distance [95%] | Scaled | Position (role SD) | Spread log-ratio |
|---|---|---|---|---|---|
| Full, state 17 | SFT, SFT | 0.1104 [0.0816, 0.1428] | 0.890 | 0.901 | +0.0890 |
| Full, state 17 | DPO, SFT | 0.0566 [0.0406, 0.0751] | 0.943 | 1.023 | +0.1684 |
| Full, state 17 | SFT, DPO | 0.0877 [0.0640, 0.1143] | 0.912 | 0.923 | +0.0854 |
| Full, state 17 | DPO, DPO | 0.0405 [0.0254, 0.0583] | 0.959 | 1.073 | +0.1759 |
| First 16, state 17 | SFT, SFT | 0.0862 [0.0634, 0.1099] | 0.914 | 1.107 | +0.0903 |
| First 16, state 17 | DPO, SFT | 0.0610 [0.0369, 0.0881] | 0.939 | 1.244 | +0.1844 |
| First 16, state 17 | SFT, DPO | 0.0642 [0.0459, 0.0856] | 0.936 | 1.150 | +0.0928 |
| First 16, state 17 | DPO, DPO | 0.0445 [0.0258, 0.0722] | 0.955 | 1.293 | +0.1881 |
| Full, state 9 | SFT, SFT | 0.1233 [0.0883, 0.1620] | 0.877 | 0.810 | +0.0828 |
| Full, state 9 | DPO, SFT | 0.0625 [0.0470, 0.0836] | 0.937 | 1.008 | +0.1514 |
| Full, state 9 | SFT, DPO | 0.1207 [0.0860, 0.1592] | 0.879 | 0.813 | +0.0805 |
| Full, state 9 | DPO, DPO | 0.0611 [0.0462, 0.0830] | 0.939 | 1.011 | +0.1502 |
| Full, state 23 | SFT, SFT | 0.1067 [0.0853, 0.1286] | 0.893 | 0.789 | +0.0892 |
| Full, state 23 | DPO, SFT | 0.1140 [0.0911, 0.1357] | 0.886 | 0.731 | +0.1807 |
| Full, state 23 | SFT, DPO | 0.0852 [0.0632, 0.1135] | 0.915 | 0.720 | +0.1137 |
| Full, state 23 | DPO, DPO | 0.1163 [0.0931, 0.1389] | 0.884 | 0.730 | +0.2061 |

## 6. All effects

SFT minus DPO in every column. Intervals are 95%, from 4,000 paired draws. A star marks an interval that excludes 0.

| View | Measure | Writer | Reader | Interaction | Own-reply difference | Reading |
|---|---|---|---|---|---|---|
| Full, state 17 | Distance (primary) | +0.0505 [0.0300, 0.0732]* | +0.0193 [0.0157, 0.0231]* | +0.0066 [0.0010, 0.0126]* | +0.0698 [0.0466, 0.0960]* | Both |
| Full, state 17 | Position (role SD) | -0.136 [-0.382, 0.249] | -0.036 [-0.058, 0.029] | +0.027 [-0.033, 0.108] | -0.171 [-0.414, 0.244] | Not resolved |
| Full, state 17 | Spread | -0.085 [-0.165, 0.008] | -0.002 [-0.008, 0.012] | +0.011 [-0.015, 0.016] | -0.087 [-0.164, 0.014] | Not resolved |
| First 16, state 17 | Distance | +0.0224 [0.0054, 0.0378]* | +0.0193 [0.0091, 0.0224]* | +0.0056 [-0.0028, 0.0188] | +0.0417 [0.0221, 0.0567]* | Both |
| First 16, state 17 | Position (role SD) | -0.140 [-0.420, 0.070] | -0.046 [-0.113, 0.004] | +0.007 [-0.082, 0.053] | -0.186 [-0.470, 0.018] | Not resolved |
| First 16, state 17 | Spread | -0.095 [-0.145, -0.025]* | -0.003 [-0.018, 0.001] | +0.001 [-0.010, 0.020] | -0.098 [-0.156, -0.034]* | Follows the writer |
| Full, state 9 | Distance | +0.0602 [0.0287, 0.0893]* | +0.0020 [0.0010, 0.0022]* | +0.0011 [0.0008, 0.0031]* | +0.0622 [0.0304, 0.0911]* | Both |
| Full, state 9 | Position (role SD) | -0.198 [-0.458, 0.223] | -0.003 [-0.007, 0.005] | -0.001 [-0.014, 0.003] | -0.202 [-0.462, 0.220] | Not resolved |
| Full, state 9 | Spread | -0.069 [-0.232, -0.004]* | +0.002 [0.001, 0.003]* | +0.001 [-0.001, 0.001] | -0.067 [-0.230, -0.002]* | Both |
| Full, state 23 | Distance | -0.0191 [-0.0348, -0.0035]* | +0.0096 [0.0008, 0.0161]* | +0.0238 [0.0040, 0.0420]* | -0.0095 [-0.0265, 0.0082] | Both |
| Full, state 23 | Position (role SD) | +0.024 [-0.327, 0.845] | +0.035 [-0.089, 0.494] | +0.069 [-0.103, 1.060] | +0.059 [-0.357, 1.046] | Not resolved |
| Full, state 23 | Spread | -0.092 [-0.159, -0.001]* | -0.025 [-0.032, -0.008]* | +0.001 [-0.018, 0.025] | -0.117 [-0.181, -0.019]* | Both |

- Only the first line is a reading under the rules. The other lines are report only.

## 7. Files

| What | Where |
|---|---|
| Small results | `results/results.json`, `results/cells/*.json` (copied from the volume) |
| Logs | `smoke.log`, `full.log`, `analyse.log` |
| New states | Modal volume `persona-gpu-runs-261112`, `cross_read/full/{dpo_text__sft_reader,sft_text__dpo_reader}/`: `full_acts.npy` and `first16_acts.npy` [21000, 4, 4096] float16 (states 0, 9, 17, 23), `keys.json`, `manifest.json`, `SHA256SUMS.txt` |
| Analysis outputs | Same volume, `cross_read/analysis/`: `results.json`, `cells/*.json`, `cells/*.npz` (the draws) |
| Smoke outputs | Same volume, `cross_read/smoke/` |
| HF | `brend0nc/manifold-persona-experiment-artifacts` @ `25d1c211552f5df5c7c76c458433179e813101ff`, folder `experiments/q1_emergence/261113_cross_read/` (`run_smoke/`, `run_full/`, `analysis/`). Receipt `../261112_modal_gpu/hf_receipt_261113_cross_read.json`; uploader `../261112_modal_gpu/hf_upload.py --batch 261113_cross_read` |

## 8. Cost

- Modal, read with `modal billing report --start 2026-11-13 --end 2026-11-14 --resolution h --show-resources --json` on 13/11 at 18:27 UTC, summed by app id: smoke $0.29, full $0.66, analysis $0.27, HF upload $0.10. Total $1.33, of which A100-80GB is $0.70.
- The cap was $3.
