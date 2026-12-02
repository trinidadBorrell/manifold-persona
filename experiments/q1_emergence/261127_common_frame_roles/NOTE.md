# Common-frame role test: base in the same frame as the trained stages (27/11/2026)

An agent (Claude) built this folder on 27/11/2026 for the manager's order `common_frame_roles_olmo3`. Nothing here has run on a GPU or called a judge. Nothing is committed. The owner has not read it.

## Start here

| Item | Record |
|---|---|
| Question | In the E3 plain-text interview frame, which all four stages can take, where does each OLMo-3 7B stage's default sit on that stage's own role axis? Is it already at the Assistant end in base? Does it move from base to SFT? |
| Why | Position, Reference point and the role arms of Identity leave base out: "Base is left out: it has no chat format" (`../261119_olmo3_reference_point/THRESHOLDS.md` line 46). The agreed principle: compare base with other stages only in a frame that every stage can take. |
| Design | E3's generator (`../261008_base_persona_map/gen_extract.py`) unchanged, for base, SFT, DPO and Instruct. E3's position code (`../261118_base_default_axis/base_default_axis.py`) unchanged, per stage. A judge precondition on a pilot. A paired base-to-SFT difference. |
| State | Code, rules (DRAFT), CPU tests (16 pass, 2 skip), the order and its run script are written. The free step ran: gate passed. |
| Needs the owner | Approval of `THRESHOLDS.md` and its 7 numbers, approval of the order, a go for each paid step, the OpenRouter key where the judge steps run. |

## Files

| File | What it does |
|---|---|
| `common_frame.py` | The wrapper. Loads the old code by path, pinned by SHA-256. Commands: `free`, `items`, `estimate`, `gen` (GPU), `smoke-read`, `full-check`, `judge-items`, `judge-score`, `analyse`, `finalize`. |
| `modal_common_frame.py` | Modal launcher. Steps `smoke`, `pilot`, `full` (GPU, one A100-80GB per stage), `check` and `analyse` (CPU). Approval guard, cost guard, smoke required before pilot and full, precondition gate required before full, volume commit every 300 s, finished cells skipped, E3's resume for broken cells. |
| `THRESHOLDS.md` | Rules, DRAFT. The measure and the call are `../261118_base_default_axis/THRESHOLDS.md` v1.0, unchanged. New numbers are in "Numbers the owner must set". |
| `approved_hashes.json` | `"approved": "PENDING"` and the SHA-256 of `THRESHOLDS.md`. |
| `test_common_frame_roles.py` | CPU tests: pins, approval guard, item grid of every cell, exact inputs, seeds, token checks (fake tokenizer; real ones skip when not cached), judge sets, precondition rule, planted analysis, readings, power and budget, launcher file list. |
| `../261126_inner_loop/orders/common_frame_roles_olmo3.json` | The order: 8 steps (free, smoke, pilot_gen, judge, precondition, full_gen, analyse, read), 21 rows. |
| `../261126_inner_loop/run_common_frame_roles_olmo3.sh` | The owner's run script. Phase 1: smoke, then stop for the read. Phase 2: from the smoke gate to the stop before the results read. |

## What changed from the manager's proposal, and why

| Change | Reason (file) |
|---|---|
| Each stage writes the whole E3 grid (run_main), the E3 repeat (run_rep) and 5 new default sets (seeds 1001-1005), not only 20 roles and the default | This is how OLMo-2 base was run (E3 NOTE line 197, `../261118_base_default_axis/THRESHOLDS_repeat.md`). `base_default_axis.analyse` also reads ex2. |
| The stage difference pools the 6 default sets and pairs the stages by question | With one default set the test sees 0.14 at 80%; with 6 sets 0.077 (free step). One set cannot separate base (0.10) from a stage at the end. |
| A pilot (920 items per stage) comes before the full run | The precondition needs 800 role replies per stage; the smoke has 40. |
| New checks: chat markup in replies, the model's generation_config | A chat model in plain text can write `<|im_start|>`, which E3's stops do not cut. transformers 4.57 merges a model's own generation_config into generate() (`src/manifold_persona/rows.py` lines 199-201). |
| The analysis runs on Modal CPU | Each stage's states are about 5 GB on the volume; they do not come to this VM. |
| Seeds are E3's batch seeds | E3 seeds each batch (`gen_extract.py` line 258), not each row (`rows.py item_seed`). Equal items, batch size and offsets give equal seeds at every stage. |

## Differences from the OLMo-2 setup

| # | OLMo-2 (E3 and the base default axis) | This order | Why |
|---|---|---|---|
| 1 | OLMo-2 7B base only | OLMo-3 7B base, SFT, DPO, Instruct | The test |
| 2 | transformers 4.47.1, torch 2.8, RunPod A100 (E3); torch 2.13 on Modal (seeds) | transformers 4.57.1, torch 2.13, Modal A100-80GB | OLMo-3 needs transformers 4.57 |
| 3 | Role play: blind naming, hit@5 (E3 rule 1) | Terra pass label (E or P, coherence >= 50) plus two check judges | Owner, 27/11: judges, no blind owner labels; naming has no owner check |
| 4 | Smoke: 40 random items | Smoke 46 and pilot 920 fixed items | The precondition needs desc role replies |
| 5 | One stage, no stage difference | Paired stage differences, pooled 6 default sets | New question |
| 6 | No frame control | Instruct in this frame must sit at most 0.15 from the end | Positive control |
| 7 | G1: E3 asserts one eos at the start | Also: no chat markup, eos and pad ids, tokenizer pin, generation_config | Chat models and transformers 4.57 |

## Free step (27/11/2026, CPU, $0)

`../261126_inner_loop/state/common_frame_roles_olmo3/free.json`. Gate: passed.

| Item | Value |
|---|---|
| Inputs | 9 cells, every prompt starts with one `<|endoftext|>`, no chat markup |
| Planted check | `base_default_axis.selftest` passed |
| OLMo-2 base distances (run_main, seeds 1001-1005) | 0.101, 0.065, 0.123, 0.139, 0.073, 0.085 |
| Noise | bootstrap SE 0.031; SD between seeds 0.029 |
| Smallest base-to-SFT difference seen at 80% | 1 default set: 0.124 (95%), 0.143 (98.33%). 6 sets: 0.067, 0.077 |
| Rule parts in 6 OLMo-2 base runs | distance <= 0.15 in 6 of 6; 3 closest all helpful in 0 of 6 |
| Precondition numbers on OLMo-2 base Terra labels | rate 0.1205, 14 roles at 0.05 or more: passes narrowly |
| Budget | GPU 352 to 634 min, $24.83 to $44.73; judges $8.61 |

The power numbers assume that every stage has the noise of OLMo-2 base. That is inferred, not measured.

## What this can and cannot answer about base

- Can: where base's default sits among base's own role replies, beside SFT, DPO and Instruct in the same frame and code.
- Cannot: whether the chat template carries the Assistant (no base-with-template cell). Whether pretraining alone makes it (OLMo-3 base saw chat data in midtraining). Whether a chat model read without its template behaves as in use.
- The base role axis may be weak (OLMo-2: it ends at the counselor, `../261118_base_default_axis/NOTE.md`).

## Data that is not on this VM

| Data | Where it lives | Needed for |
|---|---|---|
| OLMo-3 replies in this frame | None yet; the run writes them to the volume `persona-gpu-runs-261112`, `common_frame_roles/olmo3/` | This order |
| E3 `run_main` items, replies, `reply_mean_acts.npy`; `run_rep/reply_mean_acts.npy` | HF `brend0nc/manifold-persona-experiment-artifacts`, `experiments/q1_emergence/261008_base_persona_map/`, revision `fb84c5028fee341aa8832620985b7a7d29c7c302` (E3 NOTE line 205) | The OLMo-2 order only |
| OLMo-3 tokenizers | HF cache of the weights volume `persona-olmo3-7b-weights-261118` | The real-tokenizer test (skipped here) |
| `~/.config/openrouter/api_key` | Not on this VM | The judge steps |

## The OLMo-2 order (not built as an order file)

The same code serves it: `--family olmo2` generates SFT, DPO and Instruct with the E3 image (transformers 4.47.1), and `analyse --base-dir` reads E3's base folders. It also needs: (1) E3 `run_main` and `run_rep` states copied from HF to the volume (an owner step), with the 5 seed folders that are already on the volume (`base_default_axis/seed1001` to `seed1005`); (2) a base pilot or a rule to reuse the stored Terra labels of E3 (owner-checked, 5 wordings, no wrong-role control); `judge-items` needs a pilot of all four stages.

## What I did not check

- No run on a GPU: OLMo-3 base's pad id, the models' generation_config and the reply form in this frame are unknown until the smoke.
- The real tokenizers: not in the cache here; the token tests ran with a fake tokenizer.
- The judge commands: no call, no key. A built item set was read by `or_judge.py` (`items_of`, both prompts, `labels_of` with no answers) on CPU; the batch path was not run.
- `modal_common_frame.py` was imported and its file list checked; no Modal function ran.
- No human or Codex review.
