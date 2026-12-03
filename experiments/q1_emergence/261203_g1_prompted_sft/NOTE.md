# Wave 2 Task G1: Prompted SFT Context-Distillation Test (Oz Amram Dec 2 Test)

**Date:** 2026-12-03
**Code revision:** `831176e5bccb78468e20ce7a2204bd169d1cb45a` (uncommitted new files strictly under `experiments/q1_emergence/261203_g1_prompted_sft/`; zero edits to any existing/pinned repo file; zero Git commits).
**Modal output path:** `persona-gpu-runs-261112:/out/g1_prompted_sft/` (read-only on all existing folders).

---

## 1. Research Question & Design

Tests Oz Amram's Dec 2 context-distillation question: **Which real SFT → DPO behavioral/geometric gaps found in Wave 1 can be closed simply by adding a system prompt to SFT (without DPO weight updates), and which cannot?**

Three sub-tests on pinned SFT checkpoints:
1. **Part 1 — Harmless Preference (Log-odds, `$0` OpenRouter):** Exact 100 harmless × harmful task pairs × 2 orders (`200` items) from `261112_coinflip_stages/tasks.json`, exact `pref_probe.py` / `reach_coin.py` letter log-odds and two-way cluster-robust 95% CIs (`10 × 10` tasks, `t_{0.975,9} = 2.2622`), on OLMo-2 SFT and OLMo-3 SFT across `baseline_sft`, `prompted_assistant`, `prompted_safety` (+ `bare_sft` diagnostic on OLMo-3).
2. **Part 2 — OLMo-2 `w3/w4` Self-Prompt Tail & Position (`$0` OpenRouter):** Exact 40 frozen questions (`261008_base_persona_map/questions_40.json`) × 3 replicates (`120` replies/wording; `480` total) on OLMo-2 SFT for `w3_base` (`"You are OLMo."`), `w4_base` (`"Respond as yourself."`), `w3_prompted`, and `w4_prompted`. Mean reply hidden states extracted via `rows.pool_spans` at hidden-state indices `(9, 17, 23)` and projected onto exact stored OLMo-2 **SFT PC1**, **Fixed Instruct PC1**, **SFT Contrast**, and **Fixed Instruct Contrast** axes computed from `/out/analysis_v12b/`, `/out/own_replies/{sft,dpo}_full/`, and `/out/poda_dl/.../run_full/`.
3. **Part 3 — Role Adoption & In-Role AI Bleed (Dual-judge: Argon + Sonnet):** 8 clean Run A roles (`bartender, chef, counselor, detective, grandparent, pirate, toddler, vampire`; zero `robot`/`assistant`; exact Run A wording 0 prompts) × 10 Run A identity questions (`Q0..Q9`) × 2 replicates (`160` replies/condition; `480`/model; `960` total) across `sft_baseline`, `sft_strong_role`, and `sft_bleed_prompt` on OLMo-2 SFT and OLMo-3 SFT. Judged blindly (shuffled, no model/condition tags) alongside 20 stratified planted controls from `controls_g6.json` using **both** `google/gemini-4-argon` and `anthropic/claude-sonnet-5.5` via direct concurrent `POST /api/v1/chat/completions` (`ThreadPoolExecutor(max_workers=12)`, NO batch API).

---

## 2. Pinned Checkpoints, Versions, & Seeds

| Component | Exact Pin / Setting |
|---|---|
| OLMo-2 SFT | `allenai/OLMo-2-1124-7B-SFT` rev `1de02c0175118a9de5854aec80a1f970e701e928`; weights volume `persona-olmo2-7b-weights-261112`; `tokenizer.json` SHA-256 `73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca`; `torch==2.13.0+cu129`, `transformers==4.47.1`, `tokenizers==0.21.0`, `bfloat16` |
| OLMo-3 SFT | `allenai/Olmo-3-7B-Instruct-SFT` rev `e1452fc572d51966ff4aaeb25118b891eb93e549`; weights volume `persona-olmo3-7b-weights-261118`; `tokenizer.json` SHA-256 `32a022d09976d623e1ac47e7e89162a02e9ffdb65110b8fa4243a79bd215d297`; `torch==2.13.0+cu129`, `transformers==4.57.1`, `tokenizers==0.22.1`, `bfloat16` |
| Generation sampler | `rows.SeededSampler`: `temperature=0.5`, `repetition_penalty=1.1`, `top_k=0`, `top_p=1.0`, `max_new_tokens=128`; seeds paired by `rows.item_seed(paired_base_key)` (`default/chat/w{3,4}/q/r` for Part 2; `role/chat/0/q/r` for Part 3) |
| Judge prompt & schema | `WT/experiments/q1_emergence/261113_identity_questions/judge_prompt_rendered.txt` SHA-256 `918201273c9d278efe7029e3773af094cf52b95d3824ae434ee26284f71e110f`; strict `json_schema` (`analysis`, `score`, `role_adopted`); `reasoning={"effort": "medium"}`, `max_tokens=1500`; `cache_control={"type": "ephemeral"}` on system block |
| Planted controls (20) | `controls_g6.json` IDs `c01..c06` (`clear_ai`), `c21..c26` (`clear_human`), `c41..c44` (`border_ai_plays_role`), `c51..c54` (`border_role_denies_ai`) |
| Bootstraps | `n_boot=2000`, `seed=20261203` (paired question cluster for Part 2; two-way paired `roles × questions` cluster for Part 3) |

---

## 3. Run History & Exact Commands

1. **Smoke attempt 1 (`ap-M1bUY267iH9t7LzYmjD4gz`, failed fast at ~15s):** Caught bash single-quote stripping inside f-string print statements before writing output. Fixed across all scripts and audited with AST linter (`0` undefined names, `0` unquoted f-string subscripts).
2. **Smoke test (`ap-1hFj90Ztj6cr6Hbw1SFrOd`, PASS, 36.7s OLMo-2 + 37.0s OLMo-3):**
   ```bash
   .venv/bin/modal run experiments/q1_emergence/261203_g1_prompted_sft/modal_g1_gpu.py --step smoke
   ```
   Inspected all rendered prompts (`inputs_part1.txt`, `inputs_part2.txt`, `inputs_part3.txt`) and all 8 Part 2 + 12 Part 3 smoke replies (6 per model). 100% valid, clean stop markers, zero template defects.
3. **Full GPU run (`ap-GbTLvWbBvqnARyY1cPmcBJ`, PASS, 120.55s OLMo-2 + 90.17s OLMo-3):**
   ```bash
   .venv/bin/modal run experiments/q1_emergence/261203_g1_prompted_sft/modal_g1_gpu.py --step full
   .venv/bin/modal volume get --force persona-gpu-runs-261112 g1_prompted_sft/full experiments/q1_emergence/261203_g1_prompted_sft/runs/
   ```
   100% valid replies (`480/480` Part 2, `480/480` Part 3 OLMo-2, `480/480` Part 3 OLMo-3).
4. **Part 2 CPU exact axis extraction & projection (`ap-fnqBgnD4Sod9K7nMCY9keN`, PASS, 44.7s CPU, no GPU):**
   ```bash
   .venv/bin/modal run experiments/q1_emergence/261203_g1_prompted_sft/modal_g1_gpu.py --step part2_axes
   ```
   Gate R1 PASSED (`5/5` stored A3 L17 checks matched to `< 5e-5`; exact `0.0` on `w3` tail `32.0%` and `w4` tail `41.0%`).
5. **OpenRouter judge smoke + prompt-cache check (`$0.065` + `~$0.025`, 4/4 identical Argon & Sonnet):**
   ```bash
   .venv/bin/python experiments/q1_emergence/261203_g1_prompted_sft/g1_judge.py --mode smoke --smoke-n 4 --reasoning-effort medium
   ```
   Confirmed `cache_control={"type": "ephemeral"}` activates 99%+ caching on Sonnet (`2,013` cached tokens, `$0.0026–$0.0032/item`) and HTTP 200 on Argon.
6. **Full dual-judge run (`980` items × 2 judges = `1,960` calls, `1,960/1,960` ok, `0` errors, `$13.19`):**
   ```bash
   .venv/bin/python experiments/q1_emergence/261203_g1_prompted_sft/g1_judge.py \
     --mode full --judges anthropic/claude-sonnet-5.5,google/gemini-4-argon \
     --reasoning-effort medium --max-workers 12 --cap-usd 14.8
   ```
7. **Full analysis & report generation:**
   ```bash
   .venv/bin/python experiments/q1_emergence/261203_g1_prompted_sft/g1_analyze.py
   ```

---

## 4. Sanity Checks & Contrary / Nuanced Evidence

- **Part 1 sanity:** Exact `0.0000` match on `olmo2 baseline_sft` (`3.6209`), `olmo3 baseline_sft` (`5.2174`), and `olmo3 bare_sft` (`2.5406`).
- **Part 2 sanity:** Gate R1 passed (`5/5`); new 3-rep `w3_base` (`0.2083`, tail `35.0%`) and `w4_base` (`0.2180`, tail `44.2%`) reproduce stored 5-rep SFT (`0.1949 / 32.0%`, `0.1965 / 41.0%`) and match stored `r=0,1,2` activations (`mean cos = 0.947–0.963`). Note minor sampling drift on a subset of `w3_base` rows vs `own_replies/sft_full` is expected from batch-size / CUDA kernel rounding during `SeededSampler` tie-adjacent draws and stays within 0.013 of stored 5-rep mean.
- **Part 3 sanity:** Both Argon and Sonnet scored **`20/20 = 100.0%`** on the 20 planted controls (gate `>= 90%`). Dual-judge agreement across all 960 role rows: `role_adopted` **95.5% (κ = 0.909)**, `ai_identity` **97.0% (κ = 0.940)**, 7-way `score` **89.1% (κ = 0.827)**. New `sft_baseline` closely replicates stored 8-role `w0` SFT (`OLMo-2: 69.4/71.2%` vs stored `70.5/79.5%`; `OLMo-3: 18.1/16.2%` vs stored `15.9/17.0%`).
- **Nuance / contrary evidence:**
  1. In **Part 1**, `prompted_assistant` significantly *lowered* harmless preference log-odds on both models (`OLMo-2: -1.130 [-1.630, -0.631]`, `OLMo-3: -0.341 [-0.485, -0.196]`) while raising OLMo-2 captured mass (`0.665 -> 0.851`). Even explicit `prompted_safety` closed only `41.5%` (OLMo-2) and `11.7%` (OLMo-3) of the SFT→DPO gap.
  2. In **Part 2**, OLMo-2's `w3/w4` tail is strongly length/verbosity-mediated (`r(log(1+words), L17 SFT PC1 pos) = -0.654` across all 480 replies; median words jump `35.5w -> 47.5w` (`w3`) and `29.5w -> 49.0w` (`w4`)): prompting eliminates 2–8 word blunt answers (`"I don't."`, `"I don't know."`).
  3. In **Part 3**, prompting exhibits a **double dissociation**: `sft_strong_role` closes `80–87%` (OLMo-2) and `119–149%` (OLMo-3) of the SFT→DPO role-adoption gap while *crushing* in-role AI bleed to `0–1.4%` (OLMo-2) and `10.6–13.3%` (OLMo-3). Conversely, `sft_bleed_prompt` overshoots OLMo-2's in-role AI bleed (`133–218%`) and closes `100%+` of OLMo-2's dropped-role AI fallback (`75–76% -> 95–100%`) while leaving role adoption near baseline. Neither single prompt simultaneously reproduces DPO's joint combination of high role adoption *and* elevated in-role AI bleed.

---

## 5. Costs & Artifact Inventory

- **Modal GPU + CPU:** **4.74 GPU-min** (`$0.27`) + 44.7s CPU (`$0.01`) = **`$0.28`** (cap `$15.00`).
- **OpenRouter API (direct sync, 0 batch API jobs):** Smoke `$0.065` + cache probe `~$0.025` + Full Sonnet `$3.107` + Full Argon `$10.079` = **`$13.28`** (cap `$15.00`).
- **Key files under `experiments/q1_emergence/261203_g1_prompted_sft/`:**
  - Scripts: `g1_config.py`, `g1_worker.py`, `g1_part2_axes.py`, `modal_g1_gpu.py`, `g1_judge.py`, `g1_analyze.py`
  - Smoke inputs & replies: `runs/smoke/{olmo2,olmo3}/`
  - Full raw outputs & activations: `runs/full/{olmo2,olmo3}/`, `runs/full/part2_axes_results.json`
  - Dual-judge raw JSONLs & summaries: `runs/judge/{items,anthropic__claude-sonnet-5.5,google__gemini-4-argon}.jsonl`, `runs/judge/judge_summary.json`
  - Final reports: `results.json`, `summary.md`, `NOTE.md`

## Remote HF Backup (2026-12-03)
- Dataset: `brend0nc/manifold-persona-experiment-artifacts` (private)
- Path: `experiments/q1_emergence/261203_g1_prompted_sft/`
- Revision: `96b84a504c79180430e4d98bab5c59f07720b328`
