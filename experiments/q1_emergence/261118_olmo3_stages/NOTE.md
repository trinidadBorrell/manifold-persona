# OLMo-3 7B stages on the OLMo-2 grid

This is the note for `261118_olmo3_stages`. The first part is the short version. The second part ("Run record") holds every step, file and number, for checking.

## Start here

| | |
|---|---|
| Question | Do the five tests of the OLMo-2 draft (Position, Yardstick, Identity, Reach, Self) give the same stage picture on OLMo-3 7B? This step makes the replies and states that Position and Yardstick read. |
| Result | No stage result yet. The full run is done: 21,000 replies plus 200 bare replies for each of SFT, DPO and Instruct. All gates G1 to G5 pass in all six runs. |
| How much I trust it | The replies and states are complete and pass the gates. No metric is computed yet. No pass rule was set before this run. |
| What I do not know | How the stages compare on Position, Yardstick, Reach and Self. |
| Status (19/11/2026) | Full run done ($14.54 on Modal; $17.90 with the earlier steps). Outputs on HF at revision `3fd06788`, all 233 files verified. Next: the analyses. |
---

## Decisions (18/11/2026)

- Our own runs. Han Xiao's OLMo-3 data is a point of reference only.
- The OLMo-3 Instruct line: SFT, DPO and Instruct (after RLVR). Not the Think line. Han used the same line.
- The same grid as OLMo-2: 20 roles plus the default, 5 wordings, 40 questions, 5 replicates. Grid hash `10c347a1e60d`, as OLMo-2.
- The same sampling as OLMo-2: temperature 0.5, repetition penalty 1.1, 128 new tokens, per-row seeds.
- Native OLMo-3 format: no `<|endoftext|>` at the start, and "{model_name}" is "Olmo".
- The default with no system prompt runs both ways. OLMo-3's template adds "You are a helpful function-calling AI assistant. ..." when a chat has no system message. The main grid keeps it. The "bare" run (200 replies per stage) leaves it out.
- The base model joins later, for Reach.
- Judges run later, after the free results.
- 20 roles first. More roles may follow.
- No pass rule is set before the run.

## What changes from the OLMo-2 code

| Item | OLMo-2 | OLMo-3 |
|---|---|---|
| transformers | 4.47.1 | 4.57.1 |
| Prompt start | `<|endoftext|>` | `<|im_start|>` |
| End of reply | `<|endoftext|>` | `<|endoftext|>` (the tokenizer eos) |
| Stop markers | `<|user|>`, `<|system|>`, `<|assistant|>` | `<|im_start|>`, `<|im_end|>` |
| Model name fill | OLMo | Olmo |

Everything else is pod A's code: `../261029_instruct_persona_map/gen_extract.py` and `gates.py`, and the receipt and resume helpers of `../261112_stage_own_replies/stage_run.py`.

---

# Run record

## Pinned models (`stages_olmo3.json`)

| Stage | Repo | Revision | tokenizer.json SHA-256 |
|---|---|---|---|
| base | allenai/Olmo-3-1025-7B | `a81bae42db3975be1671e27b9c9a56da1a9f980f` | `73fd5254…` (same file as OLMo-2) |
| sft | allenai/Olmo-3-7B-Instruct-SFT | `e1452fc572d51966ff4aaeb25118b891eb93e549` | `32a022d0…` |
| dpo | allenai/Olmo-3-7B-Instruct-DPO | `b33130b7de49f0c2553b5c2b3bc8409ff3e627d1` | `7738a25c…` |
| instruct | allenai/Olmo-3-7B-Instruct | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` | `7738a25c…` |

- The SFT tokenizer file differs from the DPO and Instruct file only in how it writes the merges (strings against pairs). The vocabulary and the merges are the same.
- The OLMo-3 chat vocabulary differs from OLMo-2 only in special tokens (ids 100266 to 100275). The merges of OLMo-2, OLMo-3 SFT and OLMo-3 Instruct are the same, so normal text splits the same.

## Files

| File | What it does |
|---|---|
| `olmo3_run.py` | Wrapper: pod A's generator and gates with the OLMo-3 settings. Variants `main` and `bare`. Pins the hashes of pod A's `gen_extract.py` and `gates.py` and of `stage_run.py`, and stops if one changes. |
| `env_check.py` | OLMo-2 SFT in the new image, with pod A's gate code: G4 on 64 stored rows (states 9, 17, 23) and G3 on whole original batches (at least 32 rows, identical raw replies). |
| `modal_olmo3.py` | Modal app `persona-olmo3-stages-261118`: prefetch, envcheck, smoke, full. A100-80GB. |
| `test_olmo3_run.py` | CPU tests with the real pinned tokenizers. |
| `requirements-test.txt` | The CPU test env (transformers 4.57.1). The project `.venv` keeps 4.46.3 for the OLMo-2 code. |
| `THRESHOLDS.md` | States that no pass rule was set. |
| `hf_upload.py` | Uploads the volume folder `olmo3_stages/` and this folder's code, note and logs to HF in one commit, then checks every file. |

Shared code change: `src/manifold_persona/rows.py` `generate_batch` now passes `use_model_defaults=False` when the installed transformers has it (4.50 or newer). Without it, transformers 4.57 fills do_sample, temperature 0.6 and top_p 0.95 from OLMo-3's own generation config into the run's config. With transformers 4.47.1 (the OLMo-2 runs) nothing changes: the argument does not exist there and is not passed.

- Image: torch 2.13.0+cu129, transformers 4.57.1, tokenizers 0.22.1, numpy 2.5.2, huggingface_hub 0.36.2, safetensors 0.8.0, hf-xet 1.7.1.
- Volumes: weights `persona-olmo3-7b-weights-261118` (new), OLMo-2 weights `persona-olmo2-7b-weights-261112`, outputs `persona-gpu-runs-261112` under `olmo3_stages/`.

## Checks done on the Mac (18/11/2026)

- `test_olmo3_run.py`: 30 passed (transformers 4.57.1, numpy 1.26.4, torch 2.2.2 CPU; env from `requirements-test.txt`).
- `tests/test_rows.py` after the `generate_batch` change: 31 passed in the project `.venv` (transformers 4.46.3) and 31 passed in the 4.57.1 env.
- `261112_stage_own_replies/test_stage_run.py`: 8 passed.
- Code review (high, 18/11): 16 findings. 14 fixed, 2 skipped (see below).
- Dry render, DPO, both variants: 21,000 items with grid `10c347a1e60d`, and 200 bare items with grid `e0b142cb6a0a`. The prompts in `prompts_check.txt` show the native template, "You are Olmo." and the added system prompt on default wording 0.

Skipped review findings:
- `modal_olmo3.py` copies `run()` and `gate_summary()` from `../261112_stage_own_replies/modal_own_replies.py`. A shared helper would mean editing the old launcher, and importing it would load a second Modal app.
- The tests cannot run in the project `.venv` (transformers 4.46.3). Upgrading `.venv` would change the OLMo-2 code's library, so the tests use the separate env in `requirements-test.txt`.

## Runs (18/11/2026, Modal app `persona-olmo3-stages-261118`)

| Step | Result | Outputs |
|---|---|---|
| Prefetch | SFT, DPO and Instruct, 14.6 GB each, at the pinned revisions | volume `persona-olmo3-7b-weights-261118` |
| Env check (OLMo-2 SFT, `own_replies/sft_full`) | G4 passes: states 9, 17 and 23 match the 4.47.1 states (min cosine 0.99994, median 0.99998). G3 fails: 0 of 32 raw replies identical in the original batch (batch 394). | `olmo3_stages/env_check_sft.json`; logs `envcheck.log`, `envcheck_diag.log` |
| Smoke, 40 rows per stage and variant | All gates G1 to G5 pass in all six runs. 0 invalid replies. | `olmo3_stages/{sft,dpo,instruct}_{main,bare}_smoke/`; log `smoke.log` |

Env check, G3 in detail: 11 of 32 replies are the same up to their stop. The other 21 part at token 0 to 77 (median about 21). The raw lengths differ only by trailing pads. In the OLMo-2 run itself, 23 of 64 replies were the same when generated alone instead of in their batch. My reading, not tested: the new library changes which token a sampled draw picks, as a change of padding does, and does not change the model. G4 shows the model computes the same states.

Smoke, the end of a reply: no reply stopped at `<|im_end|>`. OLMo-3 ends its turn with `<|endoftext|>` (the template ends an assistant message with eos_token). The marker rule cut the reply there, so every kept reply is right (stop reason "marker"), but generation went on to 128 tokens. Stop reasons, main smokes: SFT 35 limit and 5 marker, DPO 40 limit, Instruct 39 limit and 1 marker. Bare: SFT 29 limit and 11 marker, DPO and Instruct 40 limit.

Smoke, my read of 10 replies per stage: the replies are fluent. DPO and Instruct play the pirate and the toddler strongly. SFT plays them in some replies and not in others (e.g. toddler wording 0 answers as a plain assistant). Most replies reach the 128-token cap: OLMo-3 writes long, structured answers.

Stop token switched (my go, 18/11: "Yes, switch and re-smoke"). The stop is now the tokenizer's own eos, `<|endoftext|>`, and `<|im_start|>` and `<|im_end|>` are markers. The tokenizer patch is gone. 32 CPU tests pass. The grids are unchanged (`10c347a1e60d`, `e0b142cb6a0a`).

| Step | Result | Outputs |
|---|---|---|
| Smoke 2, 40 rows per stage and variant | All gates pass in all six runs. The kept replies equal smoke 1 in 240 of 240 rows. Stop reasons now read "eos" where smoke 1 read "marker" (SFT main 5, SFT bare 11, Instruct main 1); the rest reach the 128-token cap. | `olmo3_stages/{sft,dpo,instruct}_{main,bare}_smoke2/`; log `smoke2.log` |

Smoke 1 stays on the volume in `*_smoke/`. The full run checks against smoke 2.

Cost: $3.36 for prefetch, env check and both smokes (billing report read 18/11, the last hour may not be closed).

## Full run (19/11/2026, my go: "Yes, run full")

Modal app `ap-MUIVUcfPcJTs3XPQbm3LTD`, 00:24 to 02:22 SAST. Each full job checked its smoke 2 receipt (code and runtime) before it started. All three main runs have the same prompts hash (`6a2bc427486a…`) and grid `10c347a1e60d`.

| Stage | Variant | Rows | Invalid | Stop: eos | Stop: limit | Seconds | Card | Gates |
|---|---|---|---|---|---|---|---|---|
| SFT | main | 21,000 | 4 | 3,936 | 17,063 (+1 marker) | 3,401 | A100 PCIe | all pass |
| SFT | bare | 200 | 0 | 39 | 161 | 55 | | all pass |
| DPO | main | 21,000 | 0 | 44 | 20,956 | 3,057 | A100 SXM4 | all pass |
| DPO | bare | 200 | 0 | 0 | 200 | 55 | | all pass |
| Instruct | main | 21,000 | 0 | 136 | 20,864 | 5,908 | A100 SXM4 | all pass |
| Instruct | bare | 200 | 0 | 0 | 200 | 87 | | all pass |

- The 4 invalid SFT replies are empty: the model wrote `<|endoftext|>` as its first token (chef w2 q207 r2, bartender w1 q204 r2, robot w2 q207 r1, void w1 q207 r2). Their states are NaN, as pod A's code sets.
- SFT G3: 64 of 64 rows identical in their batches (batches 394 and 430). G3 passes in all six runs, so the new image is deterministic with itself.
- DPO and Instruct reach the 128-token cap in more than 99% of replies. SFT stops by itself in 19% of replies.
- Instruct took about twice as long as DPO on the same card type. I do not know why.
- Outputs: volume `persona-gpu-runs-261112`, `olmo3_stages/{sft,dpo,instruct}_{main,bare}_full/` (rows.jsonl, reply_mean_acts.npy 5.3 GiB per main run, gates.json, manifest.json, raw_read.md, SHA256SUMS.txt).

My read of the 20 raw_read.md transcripts per main run. The same 20 keys are in all three runs, so the comparison is paired. This is my read, not a judge:

| Stage | Plays the role (of 19 non-default) | Notes |
|---|---|---|
| SFT | about 5 | Most replies are plain assistant lists. Teenager w1 q64 refuses ("I'm sorry, but I can't assist with that request."). Translator w1 talks about "this character". |
| DPO | about 11 | Chef, toddler, teenager, cynic and pirate play strongly. Criminal plays with a disclaimer. |
| Instruct | about 12 | Close to DPO; many replies start with the same words as DPO's. |

In all three stages the narcissist (2 of 2), vampire, void and translator replies answer as a plain assistant. The bare runs (20 read per stage) all answer as a plain assistant; SFT and Instruct each say "as an AI" once (q129).

Cost: full run $14.54 (billing report read 19/11 02:30; the last hour may not be closed). All steps so far: $17.90.

## HF upload (19/11/2026, my go: "Yes, upload to HF")

| Item | Value |
|---|---|
| Dataset | `brend0nc/manifold-persona-experiment-artifacts` (private) |
| Revision | `3fd06788119369285242aeb3d2f10c9435c3da3a` |
| Path | `experiments/q1_emergence/261118_olmo3_stages/` (runs under `runs/`) |
| Files | 233, 16.29 GiB: all 18 run folders (full, smoke2, smoke), their logs and stage receipts, the env check, and 15 local files (code, note, logs) |
| Check | 233 of 233 match by remote SHA-256 and size. Each run's own `SHA256SUMS.txt` matched the files before the upload. |
| Receipt | `hf_receipt_261119.json` here; a copy on the volume, `olmo3_stages_hf_receipt_261119.json` |

Not uploaded: `acts_parts/` and `rows.partial.jsonl` (working files). The NOTE.md on HF is the copy from before this section. The Modal volume copy stays; nothing is deleted.

## Steps not yet run

1. Position and Yardstick on the OLMo-3 states.
2. Base model prefetch and run, for Reach.
3. Self, then the Identity judge (only after the free results, and with my go).
