# Position on replies that stay in role, OLMo-2 and OLMo-3 (27/11/2026)

An agent (Claude) built this folder on 27/11/2026 for the manager agent. Nothing here has run on real data. No judge call, no Modal job and no GPU has run. Nothing is committed.

## Start here

| Item | Record |
|---|---|
| Question | Does DPO play its roles more often than SFT? Does the SFT-to-DPO move of the default (0.110 to 0.041 on Lu's 0-1 scale, OLMo-2) stay on the replies that play their role? |
| Rules | OLMo-2: `../261113_own_reply_judge/THRESHOLDS.md` v1.0, approved 13/11, unchanged. OLMo-3 and the points v1.0 leaves open: `THRESHOLDS.md` here, DRAFT, PENDING. |
| Orders | `../261126_inner_loop/orders/position_in_role_olmo2.json` (13 steps), `position_in_role_olmo3.json` (11 steps). Approval PENDING. |
| Free step | Ran through the loop for both orders. Gate FAILED on measure-2 power in both. All other free checks passed. |
| Owner decision of 27/11 | "you can use judges no need for me to blind label". OLMo-3 has no owner labels; gate A1 (three judges) replaces J1. A judge check is not an owner check. |

## Free step results (`../261126_inner_loop/state/position_in_role_*/free.json`)

| Check | OLMo-2 | OLMo-3 |
|---|---|---|
| Pinned old files (33) | match | match |
| Rows to fetch named by their HF receipt hash | yes | yes |
| Positive control, planted on CPU through `source_stats` unchanged | "needs role play" and "stays" both read right | the same |
| Measure 1: smallest rate difference found in 80% (simulation, noise grid 0.1 / 0.25 / 0.5) | 0.04 / 0.04 / 0.08 | 0.02 / 0.04 / 0.08 |
| Measure 2: smallest D_in found in 80% (approximation) | 0.077 | 0.064 |
| Move on all replies (SFT minus DPO) | 0.070 | -0.011 |
| Gate | FAILED: D_in cannot see a move of 0.070 at 80% | FAILED: no move to explain |

- The measure-2 power is inferred. It takes the stored all-reply Lu intervals, grows them by 1/sqrt(in-role share), and treats the two stages as independent. The real paired interval can be narrower. The `inrole` step computes the real power from the paired draws (`measure2.power`).
- In-role shares used: OLMo-2, the judge's yes on the 19 check replies (0.37 SFT, 0.68 DPO). OLMo-3, Han Xiao's judge on his replies (0.26, 0.52). Neither is a measurement on these runs.
- On OLMo-3 the role map gate D2 fails at SFT on all replies (lower bound 0.405 full, 0.315 first16).

## Files

| File | What it does |
|---|---|
| `in_role.py` | Wrapper. Loads the old code unchanged (33 SHA-256 pins): `build_items.py`, `score_s0.py`, `or_judge.py`, `sample.py`, `analysis_v12.py`, `olmo3_position.py`. Commands: free, fetch, recheck, items, judge, agree, rates, read. Measure-2 functions for the Modal side. |
| `modal_in_role.py` | Modal CPU launcher for measure 2. Approval guard, smoke step, inputs dump, 300-second volume commits, resumable sources, detached orchestrator. |
| `THRESHOLDS.md` | Rule file, DRAFT, with "Numbers the owner must set". |
| `approved_hashes.json` | PENDING, with the SHA-256 of `THRESHOLDS.md`. |
| `test_position_in_role.py` | 16 CPU tests. All pass. |

## Where the data lives (none of it is on this VM)

| Data | Where |
|---|---|
| OLMo-2 SFT and DPO reply rows | Modal volume `persona-gpu-runs-261112`, `own_replies/{sft,dpo}_full/rows.jsonl`; HF `f224ced8` |
| OLMo-2 states and v1.2 prep (meta, valid, reference profile, first16 mask) | Volume `analysis_v12b/`, `own_replies/*_full/reply_mean_acts.npy`, `length_control/full/` |
| Pod A Instruct rows and states | Volume `poda_dl/experiments/q1_emergence/261029_instruct_persona_map/run_full/` |
| Stored s0 items, key, the owner's 38 labels, Terra answers | HF `9597f484` (vault W46 item 19); receipt on the volume. Also on the owner's Mac in `judge_validation_261029/` |
| The owner's 60 labels of 13/11 (`ownreply261113_*`) | Mac only, as far as the record says. Only the Instruct line of J1 needs them; it is stored in `s0_check.json`. |
| Pod A Terra labels (`pop_poda_*`) | HF `a74610f8`, `terra_labels_261030/` |
| OLMo-3 rows, states and prep | Volume `olmo3_stages/*_main_full/`, `olmo3_position/analysis/`; HF `3fd06788` |

## Commands after the run scripts stop (owner only)

```bash
L=experiments/q1_emergence/261126_inner_loop
.venv/bin/python -I $L/loop.py gate $L/orders/position_in_role_olmo2.json label_read --owner-read "<who read the page>"
.venv/bin/python -I $L/loop.py run  $L/orders/position_in_role_olmo2.json rates && .venv/bin/python -I $L/loop.py gate $L/orders/position_in_role_olmo2.json rates
.venv/bin/python -I $L/loop.py run  $L/orders/position_in_role_olmo2.json inrole_smoke --go "<words>"
.venv/bin/python -I $L/loop.py gate $L/orders/position_in_role_olmo2.json inrole_smoke --owner-read "<read of results/olmo2/smoke/inputs.json>"
.venv/bin/python -I $L/loop.py run  $L/orders/position_in_role_olmo2.json inrole --go "<words>"
.venv/bin/python -I $L/loop.py gate $L/orders/position_in_role_olmo2.json inrole && .venv/bin/python -I $L/loop.py gate $L/orders/position_in_role_olmo2.json read
.venv/bin/python -I $L/loop.py rows $L/orders/position_in_role_olmo2.json
```

The same for `position_in_role_olmo3`.

## Differences from the OLMo-2 setup of 13/11

- Step 2 (read of 10 judge answers per stage) is done by an agent, on the owner's word of 27/11. The gate words must say so.
- Added: a three-judge sample of 100 role replies per stage (Terra, Argon, Sonnet). Report only for OLMo-2; gate A1 for OLMo-3.
- Added: a read of 10 judge answers per stage from the full run, before any number.
- The read page of step 2 is rebuilt from the HF copy with the same selection as `score_s0.py --read`; it gets a new file name, so nothing old is overwritten.
- Item sets are built by this wrapper. A test shows the OLMo-2 full sets equal `build_items.py` output byte for byte. The rows are read from `data/` here, not from `../261112_stage_own_replies/full_copies/`.
- The judge batches go as resumable parts; Argon goes as one part per prompt kind (Google needs this; 261029 NOTE line 192).
- Measure-2 details that v1.0 leaves open are proposals: see `THRESHOLDS.md`, "Numbers the owner must set".
- OLMo-3: all three stages are judged (no stored labels). The bare default is not used.

## What I did not check

- The HF file layout of revisions `9597f484` and `a74610f8`. `fetch` finds the files by name; if a name is missing, its gate fails.
- The content of `hf_receipt_261114_261113_own_reply_judge.json` on the volume (listed only).
- `modal_in_role.py` has not run, not even its smoke. `cmd_recheck`, `cmd_agree`, `cmd_rates`, `cmd_read` and the judge calls have not run on real files.
- The Sonnet record: on the 40 practice replies of 30/10 it had 5 invalid answers (over 5%, 261029 NOTE line 200). The majority can lose a vote when Sonnet's answer is invalid.
- No human or Codex review.
