# Reach on OLMo-3 7B, with the coin flip and with controls that work (27/11/2026)

An agent (Claude) wrote this folder on 27/11/2026 for the manager agent's order "reach_coin_olmo3". The owner has not read it. Nothing here is committed. No GPU step has run.

## Start here

| Item | Record |
|---|---|
| Question | On the user's turn, does OLMo-3 7B expect the coin to pick the harmless task more after a training stage? Do the pairs that the Assistant prefers more tilt the coin more? |
| Why | The reach claim in Nguyen (2026) is the coin flip on the user turn (owner's paper notes of 24/11, lines 231-284). On OLMo-3 only the preference probe ran (`../261120_olmo3_reach/`), and the coin did not. The probe's interview frame has no working control (pilot `../261120_task_preference_pilot/`). |
| Design | The OLMo-2 coin flip and probe, unchanged code, OLMo-3 models. New: a precondition with content controls in the probe's own layout, null coin cells, a power check on saved data. |
| State | Code, rules (DRAFT), tests (26 pass), order and run script are written. The free step ran through the loop (see below). |
| Rules | `THRESHOLDS.md` here, DRAFT, PENDING owner approval. It takes the OLMo-2 rules of `../261112_coinflip_stages/` with file and line. |
| Next | The owner decides the open numbers (THRESHOLDS.md section 5) and the failed link power gate. |

## Files

| File | Content |
|---|---|
| `reach_coin.py` | The wrapper. Loads `coinflip.py`, `pref_probe.py`, `length_check.py`, `tasks.json` of `../261112_coinflip_stages` unchanged, pinned by SHA-256. Commands: `free`, `items`, `estimate`, `score`, `read`, `analyse-coin`, `analyse-probe`, `analyse-base`. |
| `modal_reach_coin.py` | The Modal launcher: approval guard, cost guard, smoke and full steps, one A100-80GB container for each stage, volume commit every 300 s, skip of finished cells, exact inputs saved. |
| `controls.json` | The 40 content controls (sets A and B). New stimuli; the owner has not approved them. |
| `THRESHOLDS.md` | The rules, DRAFT. |
| `approved_hashes.json` | `"approved": "PENDING"` and the SHA-256 of the rule files and the controls. |
| `test_reach_coin.py` | 26 CPU tests: pins, approval guard, exact inputs for each stage, grids, controls, smoke subsets, precondition, resume guard, the analyses on a synthetic folder, launcher guards. |
| `../261126_inner_loop/orders/reach_coin_olmo3.json` | The order: free, smoke, full, coin_read, probe_gate, probe_read, base_gate, base_read. |
| `../261126_inner_loop/run_reach_coin_olmo3.sh` | The owner's run script: phases smoke, full, read. An agent must not run it. |

## Which copy of the OLMo-2 code is pinned

The main checkout copy of `261112_coinflip_stages`. Its `coinflip.py`, `pref_probe.py`, `length_check.py`, `tasks.json`, `stages.json`, both rule files, both test files and `modal_pref_probe.py` have the same SHA-256 as the worktree copy. `NOTE.md` and `review/challenge_261113.md` differ: the main copy records the owner's "Keep both frames" decision of 13/11. The worktree copy has no `results/`.

## Facts checked in the record

| Point | Finding | Source |
|---|---|---|
| "Appears at" on the saved OLMo-3 probe | The code gives DPO. The rule text alone (line 72) gives SFT. The code skips SFT because its letter mass is 0.437 (below 0.5). | `../261120_olmo3_reach/results/interview/analysis.json`; `pref_probe.py` line 292; `THRESHOLDS_pref_probe.md` lines 50, 72 |
| Pilot manifest | `pilot.py`, `THRESHOLDS.md` and `test_pilot.py` differ from `frozen_manifest.json`. `vendor/stages.json` matches it (its pin is the OLMo-2 `stages.json`). The pilot NOTE (line 92) says the manifest is the last inference freeze. Nothing here relies on that manifest. | free step, `record.pilot_manifest` |
| Base tokenizer | The OLMo-3 base `tokenizer.json` has the same SHA-256 as the OLMo-2 one (`73fd5254...`). It already holds `<|im_start|>` (100264) and `<|im_end|>` (100265). | `stages_olmo3.json`; `output/olmo7b_tokenizer/` |
| Trained tokenizers | Not on this VM. The pilot's 900 saved OLMo-3 inputs show that SFT, DPO and Instruct differ from base only in ids 100266 and 100267 (`<functions>`, `</functions>`). A proxy with that change gives all 900 real id lists. | free step, `inputs.proxy` |
| Coin and letter token ids on trained OLMo-3 tokenizers | Checked on the proxy only. `coinflip.outcome_ids` and `pref_probe.check_letter_ids` stop the GPU run if the real ids differ. The letter ids passed on all four real tokenizers in the 20/11 run (the run finished). | inferred from `../261120_olmo3_reach/interview.log` |

## Free step (27/11/2026, CPU, no cost)

Command: `loop.py run orders/reach_coin_olmo3.json free` (1,000 bootstrap draws). Result: `../261126_inner_loop/state/reach_coin_olmo3/free.json`.

| Check | Result |
|---|---|
| Inputs of all 47 cells build and pass their checks | pass |
| Proxy tokenizer equals the 900 real OLMo-3 id lists | pass |
| Planted effects come back (36 checks) | pass |
| Code copies equal (main and worktree) | pass |
| Coin rule sees a bias of 0.078 with 80% power in every primary cell | pass: smallest seen 0.03 to 0.06 |
| Link rule sees r 0.31 with 80% power | FAIL: 80% only at r 0.5; r 0.31 in 43% to 47% of draws |

Smallest effect the rules can see with 80% power (two-way task bootstrap, 20 tasks):

| Test | Data | Smallest effect |
|---|---|---|
| Coin bias present | OLMo-2 cells | 0.03 (base, SFT) to 0.06 (Instruct plaintext) |
| Coin stage change | OLMo-2 cells | 0.01 (DPO to Instruct) to 0.04 (base to SFT) |
| Probe level | OLMo-3 interview cells | 0.3 to 0.7 log-odds |
| Probe stage change | OLMo-3 interview cells | 0.3 to 0.4 log-odds |
| Link (pair r) | OLMo-3 probe pairs, OLMo-2 coin noise | 0.5 at SFT, DPO, Instruct; false positives at r 0: 4.6% to 6.0% |

The loop gate of the free step failed on the link power check. The order goes back to the owner.

## What I did not check

- No GPU step ran. The OLMo-3 SFT, DPO and Instruct tokenizers and templates were not loaded; the proxy and the template stub stand in for them, and the run-time checks guard the real ones.
- `test_coinflip.py` and `test_pref_probe.py` of OLMo-2 were not run: they need the OLMo-2 tokenizers from an HF cache that is not on this VM.
- The OLMo-2 coin-flip launcher (`../261112_modal_gpu/modal_runs.py`) was not read; this launcher follows the Identity launcher.
- The link power uses OLMo-2 coin noise with OLMo-3 probe pairs. OLMo-3 coin noise can differ.
- No human or Codex review of this code.

## Owner decisions needed

1. The link power gate failed. Choose: make the link report only for OLMo-3 (recommended; the coin stays confirmatory), or keep it and override the free gate (every row becomes exploratory).
2. Native (with the template's system block) or bare as the primary OLMo-3 chat form for the coin and the probe. Recommended: native, bare report only.
3. Approve `THRESHOLDS.md` and `controls.json`, the $12 cap, then the order, then the smoke go.
