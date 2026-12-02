# Position axis read: what the replies at the two ends say (27/11/2026)

An agent (Claude) wrote this folder on 27/11/2026 at the manager agent's request. The owner has not read it. Nothing here is committed. Nothing here has run on Modal.

## Start here

| Item | Record |
|---|---|
| Question | What do the single replies at the two ends of the Position axis say, at each stage? Iván asked of the Position test: "why? is this how we define the assistant axis? does it make sense qualitatively?" |
| Kind | A qualitative read. No pass rule, no test, no claim (`THRESHOLDS.md`, DRAFT). |
| Reader | The manager agent (Claude), not the owner. |
| Arms | OLMo-2 SFT, DPO, Instruct; OLMo-3 SFT, DPO, Instruct (native); OLMo-2 base on E3 `run_rep` (report only). |
| State | Code, rules (DRAFT), 15 CPU tests (pass), order `../261126_inner_loop/orders/position_axis_read.json` (check passes), free step run and its gate passed. The paid step has not run. |
| Cost | One Modal CPU run. Estimate about $0.15, worst case $0.72, cap $1. No GPU, no judge. |
| Owner decisions | Approve `THRESHOLDS.md`; approve the order; give the go for step `axis`. |

## What it does

1. For each stage, `axis_read.py stage` rebuilds the Position axis with the unchanged code (`analysis_v12.py`; for OLMo-3 through `olmo3_position.py`). It must give the stored Position point, spread, Lu scale, profile and profile correlation within 1e-6 (gate R1). If not, that stage stops and no reply is shown.
2. It projects every single reply (the stored mean state of the reply at hidden state 17) on that axis.
3. It writes, for each stage: `read.txt` (role order, 15 replies at the Assistant end, 15 at the other end, 15 at the middle, 15 default replies drawn by seed, each with role, prompt line, question, projection and the first 400 characters; then the table by role), `blind.txt` (the same replies in a random order with no projection and no group), `key.json`, `labels_template.json`, `summary.json`, `projections.npz`.
4. The manager agent labels the blind sheet first, then opens the key. `axis_read.py tally` counts the labels by group.

## Data

| Arm | Per-reply states stored? | Where | On this VM? |
|---|---|---|---|
| OLMo-2 SFT, DPO | Yes: `reply_mean_acts.npy` [21000, 33, 4096] float16, one row per reply | volume `persona-gpu-runs-261112`, `own_replies/{sft,dpo}_full/` | No |
| OLMo-2 Instruct | Yes, same shape | same volume, `poda_dl/.../261029_instruct_persona_map/run_full/` | No |
| OLMo-3 SFT, DPO, Instruct | Yes, same shape | same volume, `olmo3_stages/<stage>_main_full/` | No |
| OLMo-2 base, E3 `run_rep` | Yes: `reply_mean_acts_L9_17_23.npy` [3654, 3, 4096] float16 | HF `brend0nc/manifold-persona-experiment-artifacts` @ `cc8a0b32…` | Texts yes, states no |
| OLMo-2 base, E3 `run_main` | Yes (states on HF) | texts on the Mac only, as far as this agent found | No |

So no stage can be read on this VM. The free step runs what can run here: pins, the stored targets, the base texts and their input frame, the positive controls and the resolution.

## Free step (27/11/2026, CPU, about 12 s, $0)

Result: `../261126_inner_loop/state/position_axis_read/free.json`. Gate: passed.

| Check | Result |
|---|---|
| Pinned code and repo inputs | all match |
| Stored targets (6 sources, base results) | present, hashes match |
| Base `run_rep` texts | hashes match `SHA256SUMS_run.txt`; 20 roles × 90 `desc` rows, 18 `default_none` rows, 0 invalid; all 3,654 prompts are plain text with one `<|endoftext|>` at the start and no chat markup |
| Positive control, OLMo path | passed: planted replies at both ends, role order back (Spearman 1.0), \|cos\| 0.9998, a flipped reference flips the ends |
| Positive control, base path | passed: planted replies at both ends, \|cos\| 0.996, the single-reply axis equals `base_default_axis.measure` |
| Resolution of a 15-reply group (report only) | a Fisher test at 0.05 finds a label-share difference with 80% power only from 0.45 (other group at 0) to 0.60 (other group at 0.2 or 0.3) |

## Files

| File | Content |
|---|---|
| `axis_read.py` | The script: `free`, `control`, `stage`, `base`, `collect`, `tally`. |
| `modal_axis_read.py` | Modal CPU launcher: approval guard, cost guard, control first, 7 containers, volume commit every 300 s, resume by stage. |
| `THRESHOLDS.md` | Rules v0.1, DRAFT, PENDING owner approval. |
| `approved_hashes.json` | `"approved": "PENDING"` and the SHA-256 of `THRESHOLDS.md`. |
| `test_position_axis_read.py` | 15 CPU tests: an end-to-end run on a fake volume for OLMo-2 and OLMo-3, the gate refuses a changed stored value and a changed input, the positive controls, groups and seeds, prompt lines and questions, the base input frame, tally, collect, pins and the approval guard, the order. |
| `../261126_inner_loop/orders/position_axis_read.json` | The order: steps `free`, `axis` (paid), `read`; 54 pinned files; 42 report-only rows. |
| `../261126_inner_loop/run_position_axis_read.sh` | For the owner only: step `axis` and its gate, then stop before the read. |

## Commands

```bash
.venv/bin/python -m pytest -q experiments/q1_emergence/261127_position_axis_read/test_position_axis_read.py
cd experiments/q1_emergence/261126_inner_loop
../../../.venv/bin/python -I loop.py check orders/position_axis_read.json
../../../.venv/bin/python -I loop.py run   orders/position_axis_read.json free
../../../.venv/bin/python -I loop.py gate  orders/position_axis_read.json free
# owner only, after both approvals:
bash experiments/q1_emergence/261126_inner_loop/run_position_axis_read.sh "your words"
```

## Differences from the stored Position runs

- The read uses one axis per stage: the full-data PC1 (the axis of Lu's scale). The Position point itself is a mean over 50 split-half axes. Gate R1 checks both against the stored values.
- Full replies only. The OLMo-2 rules read two views (full and first 16 tokens); the first-16 view is not read here.
- Single replies, not cloud means.
- OLMo-3: native default only. The bare default is not in this read.
- Base: `run_rep`, not `run_main`, because only `run_rep` has its texts on this VM. Its axis is the base axis of `../261118_base_default_axis` (question means, assistant role high), not the chat-stage code.
- The Modal image is the OLMo-3 Position CPU image (numpy 1.26.4, scipy 1.13.1, scikit-learn 1.9.0, as in the OLMo-2 analysis). The OLMo-2 analysis ran with transformers 4.46.3; the statistics do not call transformers (inferred from the code).

## What I did not check

- Nothing ran on Modal. The stage path ran only on a fake volume in the tests. Gate R1 on real data is untested.
- The HF download of the base states file inside the container is untested.
- The cost basis uses the cross-read bill and the agent's reading of Modal's price list. No bill was read for this design.
- I did not read the 20-transcript notes of `../261118_olmo3_stages/NOTE.md`; the OLMo-3 role-play numbers in the order come from `orders/position_olmo3.json`.
- No human or Codex review of this code.
