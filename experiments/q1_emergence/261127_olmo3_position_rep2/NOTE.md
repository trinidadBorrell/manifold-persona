# OLMo-3 Position, second run (order position_olmo3_rep2)

An agent (Claude) wrote this folder on 27/11/2026 at the request of the manager agent. The owner has not read it. Nothing here is committed. No GPU step, paid step or HF upload has run.

## Start here

| Item | Record |
|---|---|
| Question | On OLMo-3 7B, with 40 questions that run 1 did not use, do SFT, DPO and Instruct give the same ten Position readings (rules v1.2) as run 1? |
| Design | Run 1's grid, sampler, models, template, bare default, length control and analysis, unchanged and pinned. Only the 40 questions change (`QUESTIONS_REPEAT.json` of the OLMo-2 Self test). |
| Why new questions, not replicates 5 to 9 | The OLMo-2 Identity rules v0.5 line 24: "A new seed redraws reply noise only." The v1.2 interval resamples questions. See `THRESHOLDS.md`. |
| State | Free step done (27/11, 00:25 SAST, CPU, $0). Its gate FAILED on power. The loop refuses every later step. |
| Can it change the verdict? | No, not for the SFT-to-DPO move. Run 1's P3 sees no SFT-to-DPO size up to 1.5 role SD; the OLMo-2 size is 0.17. Run 1 has no reading in any test, so run 2 can confirm nothing of run 1. |
| Owner decisions | See "Owner decisions" below. |

## Files

| File | Content |
|---|---|
| `rep2_position.py` | Wrapper. Loads run 1's `olmo3_run.py` and `olmo3_position.py` unchanged (pinned) and patches at run time: the question list, the run paths, the HF input check. New: input dump, positive control, agreement, power design, local checks, the free step. |
| `modal_rep2.py` | Modal launcher: approval guard, cost guard, smoke before full, volume commit every 300 s, finished cells skipped, one remote orchestrator per long step (safe with `--detach`). |
| `test_rep2.py` | 29 CPU tests, all pass. |
| `THRESHOLDS.md` | Rules, DRAFT, PENDING. Keeps v1.2 unchanged. Five numbers for the owner. |
| `approved_hashes.json` | `"approved": "PENDING"` and the SHA-256 of the 4 rule files. |
| `../261126_inner_loop/orders/position_olmo3_rep2.json` | The order: 11 steps, 54 pinned files, 43 rows. |
| `../261126_inner_loop/run_position_olmo3_rep2.sh` | The owner's run script, 4 phases. Not run. |

## Free step (27/11/2026, CPU, no network, $0)

Result file: `../261126_inner_loop/state/position_olmo3_rep2/free.json`.

| Check | Result |
|---|---|
| CPU tests | 29 passed |
| Pinned files | all match. `src/manifold_persona/rows.py` is pinned at its working hash `0995cc5c…` (run 1 used it); HEAD's hash is `ba1e1e03…` (not used) |
| Questions | 40, follow their rule, no overlap with run 1 |
| Keys | 21,000 main and 200 bare per stage; the same code path reproduces run 1's grids (`10c347a1e60d`, `e0b142cb6a0a`); run 2 grids `ca9b728d28fa…`, `3b403a431a90…`; no shared key |
| Positive control, dry run (synthetic clouds) | found: planted assistant error -0.014 role SD, planted lowest role (teenager) +0.034; a default moved by 3 role SD is not found. Code path only, not the model |
| P3 of run 1, SFT to DPO position | no size up to 1.5 role SD reaches 80% (planted increase: 0.001, 0.000, 0.000, 0.002, 0.588 at 0.25 to 1.5) |
| OLMo-2 size of that move | 0.171 role SD (full), 0.186 (first16) |
| OLMo-2 role-count check | 0.86 role SD detectable with 20 roles; 0.17 needs about 504 roles (95%) or 855 (99.5%) on a 1/sqrt(roles) scaling; the bank has 275 |
| Gate | FAILED: the two power checks |

## Owner decisions

1. The free gate failed on power. Recommended: do not run the GPU part as a confirmation. First run the `power_design` step (Modal CPU, under $0.5) to see how much of the SFT-to-DPO variance comes from questions and how much from roles. To run it, override the free step.
2. Approve or change the five numbers in `THRESHOLDS.md` ("Numbers the owner must set").
3. If you want run 2 for the other tests anyway (spread, DPO to Instruct): approve the order and give the go per phase. Cost $18.2 to $27.6, cap $35.

## What I did not check

- The real tokenizers render: they are not on this VM. The smoke step writes and checks the exact inputs.
- No Modal code ran. The launcher is tested as source text only.
- The power design numbers do not exist yet (they need run 1's arrays on the volume).
- No human or Codex review.
