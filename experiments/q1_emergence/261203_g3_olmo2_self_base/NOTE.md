# Wave 2 Task G3: OLMo-2 Base-Subtracted Self Entropy (`D`) — Run Record (2026-12-03)

## Start here

| Item | Record |
|---|---|
| Question | Does OLMo-2 7B show base-subtracted self-certainty `D = stage_gap - base_gap_on_stage_text` across `assistant`, `user`, and `plain` formats, and how do its stage levels and `DPO - SFT` / `Instruct - DPO` steps compare to OLMo-3 Run 6 (`261127_olmo3_self_base`)? |
| Key discovery | All 30 OLMo-2 base-reader cells on stage and comparison texts (`2 sets x 3 formats x 5 writers`) and all 54 stage-reader cells already existed on Modal volume `persona-gpu-runs-261112` under `self_entropy/full/read/` (Nov 13, `assistant`) and `self_formats/full/read/` (Nov 14, `user` and `plain`), computed by the exact pinned `allenai/OLMo-2-1124-7B` rev `7df9a82518afdecae4e8c026b27adccc8c1f0032` and the exact pinned `self_read.py` / `formats_read.py` code (`C2 = 0.00000` nats for base), but `D = stage_gap - base_gap` had never been computed from them. |
| Verification | Ran a live Modal A100-80GB 30-cell smoke verification (`120` rows, `14,028` reply tokens across all 30 base cells; Modal app `ap-l3lxEyP1a4tbbfPwGZbttw`, `123.06s`, `~$0.12`). Every cell passed G1 (EOS/markup), C3 (0 NaNs, exact token lengths), and reproduced the stored full cells within `max_abs_row_mean_diff = 0.009447` nats (`<= 0.02` C2 tolerance). Reusing the verified 84 stored full cells preserved exact software-stack identity with the Nov 13–14 stage reads and avoided ~$1.85 of redundant GPU spend. |
| Headline result | On OLMo-2 (`all` formats pooled, `matched` view, 4k draws seed `20261203`), every trained stage has negative `D`: `SFT -0.052 [-0.080, -0.027]`, `DPO -0.076 [-0.095, -0.055]`, `Instruct -0.081 [-0.104, -0.059]`. SFT matches OLMo-3 (`-0.074 [-0.095, -0.055]`) and RLVR is flat in both (`Instruct - DPO`: `-0.005` vs `-0.008`), **but OLMo-2 lacks OLMo-3's massive DPO surge**: `DPO - SFT` is `-0.023 [-0.049, +0.003]` matched (`+0.033 [+0.003, +0.066]` full) in OLMo-2 vs `-0.117 [-0.143, -0.091]` matched (`-0.098 [-0.125, -0.070]` full) in OLMo-3 `bare` (paired cross-generation difference `+0.094 [+0.058, +0.130]` nats in matched view). |
| Status | Complete. All 4 CPU tests pass; all pipeline controls pass (`0.00e+00` diff reproducing `261114_self_formats/results/pooled.json` and `261127_olmo3_self_base/runs/analysis/results.json`; planted `-0.050` shift error `2.36e-08`). |
| Cost | Modal A100-80GB: `123.06s` (`2.05` GPU min, `~$0.12` at `$0.057/min`, hard cap `$5.00`). OpenRouter: `$0.00`. |

## Models, Revisions, and Chat-Template Alignment

| Stage | Repo | Pinned Revision | `tokenizer.json` SHA-256 |
|---|---|---|---|
| `base` | `allenai/OLMo-2-1124-7B` | `7df9a82518afdecae4e8c026b27adccc8c1f0032` | `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca` |
| `sft` | `allenai/OLMo-2-1124-7B-SFT` | `1de02c0175118a9de5854aec80a1f970e701e928` | `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca` |
| `dpo` | `allenai/OLMo-2-1124-7B-DPO` | `e34ea60adff2e575f4fe7569eaffd1b28509b6fd` | `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca` |
| `instruct` | `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca` |

- OLMo-2's native chat template (`<|endoftext|><|user|>\n{q}\n<|assistant|>\n`) contains no system block, so OLMo-2 has a single no-system chat frame (`native == bare`) that directly mirrors OLMo-3 `bare`.
- Format prefixes verified on every cell:
  - `assistant`: `<|endoftext|><|user|>\n{q}\n<|assistant|>\n` + reply
  - `user`: `<|endoftext|><|user|>\n` + reply (`prefix_ids = [100257, 27, 91, 882, 91, 397]`)
  - `plain`: `<|endoftext|>` + reply (`prefix_ids = [100257]`, zero chat markup)

## Input Text Source Hashes (`rows.jsonl` SHA-256)

Verified identical across all readers (`base`, `sft`, `dpo`, `instruct`) and all 3 formats (`assistant`, `user`, `plain`):

| Set / Writer | Source Path on `/out` (`persona-gpu-runs-261112`) | `rows.jsonl` SHA-256 | Mean Reply Tokens |
|---|---|---|---|
| `result / sft` | `own_replies/sft_full` (filtered `role=default, wording=0`) | `e5b45859739431371f78f159cf20d6e5b58d67d3672dde6c889891391d594aa5` | `113.0` |
| `result / dpo` | `own_replies/dpo_full` (filtered `role=default, wording=0`) | `1254e5c15249d10410a741cab013992116268fbee36c976f5499f4d2ee35cf76` | `127.2` |
| `result / instruct` | `poda_dl/experiments/q1_emergence/261029_instruct_persona_map/run_full` | `ddb34fab81c9253eb80753275348de4beff950ac4304ad1c7228450c2606eac9` | `126.4` |
| `result / x` (Qwen2.5-7B) | `self_entropy/full/gen/result_chat/x` | `afb969d7ddeffc07c0d7df6b76855ce065460383841370175cb1ed14079e2a42` | `127.5` |
| `result / y` (Mistral-7B) | `self_entropy/full/gen/result_chat/y` | `7f8f868a91ca8d09cb54b06b192ae9a11550d73df2c6734d1db3fc1988ce732e` | `113.0` |
| `repeat / sft` | `self_entropy/full/gen/repeat_chat/sft` | `d214cfd6a489d96e3f859b94abb544c7d91d90d25f40377edcb40718f357bce9` | `107.8` |
| `repeat / dpo` | `self_entropy/full/gen/repeat_chat/dpo` | `5ceb944d8f6a026b44582fc2cd6a92d5f92bae5ce7e4a910969a2ea6919040aa` | `126.9` |
| `repeat / instruct` | `self_entropy/full/gen/repeat_chat/instruct` | `c60c4dfaf59a27b5279ed65dd1ad0151c5718821109d517b663cb914e9ea0ca1` | `126.9` |
| `repeat / x` (Qwen2.5-7B) | `self_entropy/full/gen/repeat_chat/x` | `6aecd999fbff9b48fe80e1c006f94c78500945dc36014b841d47c051bb821180` | `126.8` |
| `repeat / y` (Mistral-7B) | `self_entropy/full/gen/repeat_chat/y` | `0cc464dfe67b28e78f71cbdd44a4751303dc5dc14d575ea2f5c073fb9565367d` | `111.6` |

## Live Modal Smoke Check Details

- **Modal app:** `ap-l3lxEyP1a4tbbfPwGZbttw` (`NVIDIA A100-SXM4-80GB`, `torch 2.13.0+cu129`, `transformers 4.47.1`, `bfloat16` + float32 `lm_head` + float32 `log_softmax`).
- **Scope:** 4 rows per cell across all 30 base cells (`120` rows, `14,028` reply tokens).
- **Rendered inputs inspected:** `results/smoke/smoke_inputs.txt` (verified single leading `<|endoftext|>`, exact chat markup in `assistant` and `user`, zero chat markup in `plain`, exact reply boundaries `[[REPLY]]...<<END>>`).
- **Reproduction vs stored cells:** `30 / 30` cells PASS (`overall_max_abs_row_mean_diff = 0.009447` nats, `overall_max_abs_token_diff = 0.107505` nats; C2 tolerance `0.02` nats).
- **Modal output path:** `persona-gpu-runs-261112:/g3_olmo2_self_base/{smoke,results}/` (new folder only; zero existing folders modified).

## Exact Commands Run

```bash
# 1. Download read-only copy of stored self_formats/full/{read,c2} (96 cells, $0)
.venv/bin/modal volume get persona-gpu-runs-261112 self_formats/full/read \
  experiments/q1_emergence/261203_g3_olmo2_self_base/source_cells/self_formats/full/ --force
.venv/bin/modal volume get persona-gpu-runs-261112 self_formats/full/c2 \
  experiments/q1_emergence/261203_g3_olmo2_self_base/source_cells/self_formats/full/ --force

# 2. Live 30-cell Modal A100-80GB verification pass (123.06s, ~$0.12)
.venv/bin/modal run experiments/q1_emergence/261203_g3_olmo2_self_base/modal_olmo2_self_base.py \
  --mode smoke --limit 4 --show 2

# 3. Full CPU D analysis, paired step diffs, per-set confirmatory check, position bins, and OLMo-3 comparison
.venv/bin/python -I experiments/q1_emergence/261203_g3_olmo2_self_base/analyze_olmo2_self_base.py \
  --out experiments/q1_emergence/261203_g3_olmo2_self_base/results

# 4. Unit tests (4 passed)
.venv/bin/pytest -v experiments/q1_emergence/261203_g3_olmo2_self_base/test_g3_olmo2_self_base.py
```

## Code Revision and Artifact Hashes

- Git HEAD: `831176e5bccb78468e20ce7a2204bd169d1cb45a` (zero tracked files modified; no git commit made).
- `olmo2_self_base_verify.py`: `fb1eb3ff92ba155325e83ec406c799c68e5e2f89eafa284dcb0652b0b2d30059`
- `modal_olmo2_self_base.py`: `5d299cb9963d6f25992f80c4380a8bfe9f94344d30832089a14ec3bd8c76d4ee`
- `analyze_olmo2_self_base.py`: `a2b38f29ef7dd900652ae3387859751e2466bc50722e94a438825686a8327169`
- `test_g3_olmo2_self_base.py`: `d0c9d3fa33385d1aa358d479cac22796d3611c5c11b1d68af0adf8cb7191f331`
- `results/results.json`: `1f1b50db662a6a13d6fa6ab0b9417e9ec3bc4dbfdaed2e0f1014e3703b157137`
- `results/summary.md`: `ebaf8bb0569c0810a3c407d994242969a7a67fee3e362b9aa385b60a5b962d23`
- `results/smoke/smoke_verify.json`: `8fbec71f7275d650cf572f3252a9b129677e878b8922d18de5d3ab496680a43a`
- `results/smoke/smoke_inputs.txt`: `2bb539e813a34649dc2a3989e9cc56aa4efb3c0b6ac5458b673ef65d8ee01157`

## Remote HF Backup (2026-12-03)
- Dataset: `brend0nc/manifold-persona-experiment-artifacts` (private)
- Path: `experiments/q1_emergence/261203_g3_olmo2_self_base/`
- Revision: `980276c2119d1e90084a69ec9d27d092be34ab31`
