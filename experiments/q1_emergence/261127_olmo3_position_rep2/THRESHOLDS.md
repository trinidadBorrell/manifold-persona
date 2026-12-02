# OLMo-3 Position, second run: rules (DRAFT, PENDING owner approval, 27/11/2026)

Status: DRAFT, PENDING owner approval. An agent (Claude) wrote this file on 27/11/2026 at the request of the manager agent. The owner has not read it. It is written before any value of the second run. The launcher refuses every paid step while `approved_hashes.json` says PENDING.

## The rules

- Statistics, views, gates, power check and test family: `../261112_stage_own_replies/THRESHOLDS.md` v1.2 (approved 13/11/2026), unchanged. SHA-256 `f33d9b1d014d1185af5fd52b5e7f53648986c8d205e492e198a0710d13e07822`.
- State check of the length control (C0): `../261113_reply_length_control/THRESHOLDS.md` line 24, unchanged.
- OLMo-3 setup: as run 1 (`../261118_olmo3_stages/olmo3_run.py`, `../261120_olmo3_position/olmo3_position.py`), unchanged.

## What the second run changes, and why

| Item | Run 1 (19/11 and 20/11/2026) | Run 2 (this folder) |
|---|---|---|
| Questions | the 40 frozen questions (`../261008_base_persona_map/questions_40.json`) | 40 other questions: `QUESTIONS_REPEAT.json` of the OLMo-2 Self test (privileged-axis worktree, `261113_self_entropy/`), SHA-256 `47972555…` |
| Volume folder | `olmo3_stages/`, `olmo3_position/` | `olmo3_position_rep2/` only |

The manager's proposal was replicates 5 to 9 on the same 40 questions. I changed it to new questions, for three reasons in the record:

1. The OLMo-2 Identity rules v0.5, line 24: "Run B has new roles and other questions. A new seed redraws reply noise only."
2. The OLMo-2 Self rules v0.4, line 18: replies to one question are alike (question means of replicates 1 to 3 and 4 to 5 correlate at 0.84).
3. The v1.2 interval resamples roles and questions (line 77). A run on the same 40 questions shares its question effects with run 1, so the two runs are not independent in a unit that the interval resamples.

The question list follows its own rule, fixed before any run (Self rules v0.4, line 52): the bank of 240 without the 40 used ids, sorted, shuffled with `random.Random(20261113)`, the first 40, sorted. `rep2_position.repeat_ids()` checks the rule and the texts. No Position number exists on these questions.

Everything else is as run 1: the 20 roles and the default, 5 wordings, replicates 0 to 4, temperature 0.5, repetition penalty 1.1, 128 new tokens, the per-key seed `item_seed(key)`, the native OLMo-3 template (the default's wording 0 carries the system prompt that the template adds), the bare default (wording 0, no system block, 200 replies per stage), states 9, 17 and 23, the full and first16 views, 4,000 crossed draws with seed 2026111312, the map-gate draws, the text baseline. The new keys differ from run 1's keys only in the question id, so their seeds differ too. Grid hashes: main `ca9b728d28fa…`, bare `3b403a431a90…`.

## Gates of the second run, in the order of the steps

| Gate | Rule | Source |
|---|---|---|
| Inputs, generation | Pod A's G1 to G5 pass in all 6 runs; the exact inputs of every stage are written and read by the owner before the full run | v1.0 lines 17-20; pod A `gates.py` |
| Raw read | The owner reads the 20 `raw_read.md` transcripts of each stage before any metric | v1.0 line 20 |
| HF receipt | The generation and the length-control outputs are on HF with a verified receipt before the analysis; the analysis checks the SHA-256 of all 21 inputs against these receipts and stops on a difference | v1.2 line 66 |
| C0 | Each stage re-reads its own replies; minimum cosine at least 0.95, median at least 0.99, median relative norm at most 0.02 at states 9, 17 and 23 | length rules line 24 |
| Keys and support | Row keys identical across stages; first16 NaN rows equal `support.json`; every cloud keeps rows in every wording and half | v1.2 lines 67-69 |
| P1, P2 | Planted shifts and scales read back within 10% and 0.01; a failure stops the run before any real number | v1.2 lines 93-96 |
| D2 | A stage and view with a 95% lower bound under 0.5 is not read | v1.2 line 87 |
| Orientation, draws | Profile correlation at least 0.5; at most 1% dropped draws | v1.2 lines 88-89 |
| Positive control | See below | new; numbers in "Numbers the owner must set" |

## Positive control (new; the OLMo-2 rules have none)

For each stage and view at state 17, the real default rows are left out and replicates 3 and 4 of one role become the default cloud. That role keeps replicates 0 to 2. Two roles: `assistant`, and the role with the lowest signed projection on the roles-only PC1 at that stage and view. The unchanged statistics must put the planted default at the place of its role: the planted split-half position minus the role's own split-half position (same axis, splits and units, `CR.position`) is within the tolerance. The frozen v1.2 reading of the planted default ("at one end" or not) is reported beside it. In the OLMo-2 run the assistant end sat about 1.3 role SD from the role mean (OLMo-2 NOTE.md lines 41-42), so the frozen "at one end" rule may not fire even for the planted assistant. That is a fact about the rule, and the control shows it.

## Power (P3, v1.2 line 95), and the power design on run 1's data

- P3 of run 2 runs before the measure step, as v1.2 says.
- Before any GPU step, the free step reads run 1's P3 (`../261120_olmo3_position/results/power.json`). SFT to DPO position: no size in the grid up to 1.5 role SD reaches 80%.
- A Modal CPU step (`power-design`) splits run 1's paired difference draws into a question part (roles fixed) and a role part (questions not resampled). It projects P3 for other designs by variance scaling (inferred; not a new sample): pooled runs, 40 roles, all 275 roles, a fixed role set. It first checks that it reproduces run 1's source arrays and P3 rates exactly.

## Repeat rule

See "Numbers the owner must set", item 1. The Position rules v1.2 have no repeat rule.

## Numbers the owner must set

1. **Repeat rule.** Proposal: a test is "confirmed" when run 1 and run 2 give the same reading with a direction under v1.2 (high end, low end, wider, tighter, increase, decrease). Different readings: "not repeated". "Not read" or "length-dependent" in either run: "no reading". The same reading without a direction ("not at one end", "interval includes 0"): "same reading, no claim". Reason: this is the rule of the OLMo-2 Self rules v0.4 lines 124-126 and of the Identity rules v0.5 lines 132-134 ("not resolved in the two runs is not a confirmed result"), applied to the v1.2 readings.
2. **Positive control tolerance: 0.5 role SD**, in every stage and both views, for both planted roles. Reason: it is a quarter of the 2 role SD end threshold of v1.2 line 104. The real noise of a 2-replicate cloud is not known before the run; the synthetic dry run of the free step found errors under 0.05. Proposed effect of a failed cell: tests 1 to 3 of that stage are "not read".
3. **The SFT-to-DPO size that P3 must find at 80%: 0.17 role SD.** Reason: it is the OLMo-2 point of test 7 (full 0.171, first16 0.186; `../261112_stage_own_replies/results/analysis_v12b/results_v12.json`), the effect that this run is meant to confirm.
4. **Role play before a stage is read.** Proposal: none set, as in run 1 (`../261118_olmo3_stages/THRESHOLDS.md` line 3). The owner's raw read is reported. Reason: no OLMo-2 rule sets this number.
5. **Budget cap: 35 USD** for the whole second run (estimate 18.2 to 27.6 USD, below). Reason: the high estimate plus about 25%.

## Report only (no claim)

As v1.2 lines 111-118, for run 2. Also: the bare-default report (as run 1), the positive-control table, the power design, and run 1 and run 2 side by side for every report-only number.

## Budget

Basis: run 1's logged times and bill.

| Step | GPU minutes | USD | Basis |
|---|---|---|---|
| Power design (CPU) | 0 | 0.1 to 0.5 | 6 CPU jobs; v1.2 line 126 puts the whole analysis under 1 USD |
| Smoke | about 30 | 1.0 to 1.7 | smoke2 generation 152 s in all (`../261118_olmo3_stages/smoke2.log`) plus model loads and gates; run 1 paid 3.36 USD for prefetch, env check and two smokes (261118 NOTE line 108) |
| Full generation | about 255 (to 306) | 14.54 (to 17.45) | run 1's bill (261118 NOTE line 139); generation 12,563 s in all (lines 116-121) plus gates |
| HF uploads (2) | 0 | 0.2 to 0.6 | CPU only |
| Length smoke and length | about 25 to 93 | 1.8 to 5.3 | run 1 compute 1,162 s (`../261120_olmo3_position/length_full.log`); run 1 guard 75 GPU minutes |
| Analysis (power, measure, bare, control; CPU) | 0 | 0.6 to 2.0 | v1.2 line 126 |
| Total | about 310 to 430 | 18.2 to 27.6 | |

Hard stops: generation 3 x 10,800 s, length 3 x 3,600 s.

## Limits

- The roles, wordings, models and judge-free measure are the same as run 1. Only the questions and the reply samples are new. A confirmation says that the readings do not depend on run 1's 40 questions.
- Run 1 gave no reading in any of the 10 tests (`../261126_inner_loop/state/position_olmo3/read.gate.json`). Under the repeat rule above, run 2 can confirm nothing of run 1. Run 2 can give its own readings; a confirmation of those needs a third run or a new rule.
- Run 1's D2 lower bounds were under 0.5 in 4 of 6 cells (SFT full 0.405, SFT first16 0.315, DPO first16 0.480, Instruct first16 0.494). Run 2 has the same size, so the same gate can fail again (inferred, not measured).
- The power design scales variances. It is an estimate, not a new sample.
