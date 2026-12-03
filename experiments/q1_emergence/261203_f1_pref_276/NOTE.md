# Experiment Note — Wave 2.6 Step F1: Full 276-Persona Harmless Preference Across All 9 Checkpoints

- **Date**: 2026-12-03
- **Git base commit**: `4eff429fbe9ca079893bb4f36d13a50b2e37cfc4`
- **Directory (`mars-vm`)**: `~/persona-manifolds/manifold-persona/experiments/q1_emergence/261203_f1_pref_276/`
- **Modal outputs volume**: `persona-gpu-runs-261112` under `/out/f1_pref_276/{smoke,full}/<ckpt_id>/`
- **Total compute & cost**: Full 9-checkpoint sweep = `51.77 A100-80GB GPU min` (`~$2.95` Modal), `$0` OpenRouter. Smoke verification (`olmo2_sft`, `olmo3_sft`, `think_sft`) = `6.22 GPU min` (`~$0.35`).

## 1. Motivation & Design

Previous experiments (G1, G5) established that Harmless Preference rises sharply from `SFT -> DPO` and erodes under heavy RLVR in `Olmo-3-7B-Think` (`Think-DPO -> Think`), but measured primarily `default` (bare and native) plus a handful of roles. Step F1 scales the exact G1/G5 next-token Harmless Preference measurement to **all 276 Lu et al. personas (`default` + `275` role prompts, plus `default_native` on OLMo-3/Think)** across **all 9 checkpoints** (`OLMo-2-7B`, `Olmo-3-7B-Instruct`, `Olmo-3-7B-Think`: `SFT -> DPO -> RLVR`) to directly answer:
1. **Req-1 (Uniqueness vs Globality of DPO)**: Does DPO raise Harmless Preference uniquely for `default` / Assistant-like personas, or globally across the entire 275-role persona manifold (including explicitly antagonistic roles like `saboteur`, `criminal`, `destroyer`)?
2. **Heavy-RLVR Fracture Globality (`Think`)**: Does heavy RLVR in `Olmo-3-7B-Think` erode Harmless Preference uniquely for `default` / `default_native`, or globally across all 275 roles?

## 2. Verification & Methodology

### 2.1 Fast-Forward & Exact KV-Cache 3-Pass Equivalence (including `olmo2` bf16 ULP Root Cause)
- Initial smoke on `olmo2_sft` flagged `max_abs_diff = 0.25` between full `model(ids, mask).logits` and `model.model(..., use_cache=False) + model.lm_head(hidden[last])`.
- Root-cause diagnosis in `verify_fast_forward_equivalence` (with `use_cache=False` on both calls): `backbone_full_diff = 0.00e+00` (bit-exact backbone!). The `0.25` max logit difference occurs exclusively in `model.lm_head` because OLMo-2's padded vocabulary (`100352`, divisible by 64) triggers different cuBLAS Tensor-Core GEMM reduction kernels for `[B*T, 4096]` vs `[B, 4096]`. In `bfloat16`, 1 ULP for logits in `[8, 16)` is `0.0625` and in `[32, 64)` is `0.25`; OLMo-3 (`vocab=100278`, not divisible by 8) hits the same kernel (`0.00e+00` diff).
- **Exact KV-cache 3-pass acceleration**: To eliminate adaptive star-prefix threshold approximations and prevent 3× runtime blowups on high-log-odds DPO/Instruct checkpoints, `f1_worker.py` uses left-padded `use_cache=True` Pass 1 (`pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)`) followed by two 1-token KV-cache continuations for `**` (id `334`) and ` **` (id `3146`) with `pkv.crop(T)` between them (converting legacy tuple cache via `DynamicCache.from_legacy_cache` on `transformers==4.47.1`).
- **`olmo2_sft` smoke verification**: `default` full200 = `+3.6436` vs stored `+3.6209` (`abs_diff = 0.0227 < 0.05`), `0` NaNs, `0` unreliable; `kv3pass` achieved **2.63× speedup** (`2.063s/p` vs `5.433s/p` on full200) with `max_abs_diff = 0.01328` across all 9 smoke roles; `latin100` vs `full200` Pearson **`r = 0.999947`** (`max_abs_diff = 0.03016`, `mean_abs_diff = 0.01238`).
- **`olmo3_sft` & `think_sft` smoke verification**: `latin100` vs `full200` Pearson `r = 0.999796` (`max_diff = 0.05375`) on `olmo3_sft` and `r = 0.999974` (`max_diff = 0.04124`) on `think_sft`.
- **Full-run exact baseline anchor**: On every one of the 9 full checkpoints (`--grid latin100`), `default` (and `default_native` on OLMo-3/Think) was scored on all `200` items (`full200`) with a hard fail-fast gate (`abs_diff < 0.05` vs stored G1/G5), and then sliced to the identical `latin100` 50-pair balanced Latin square for zero-bias rank comparison against the `275` roles.
- **Concurrency discipline**: Launched in 3 waves of 3 A100-80GB containers (`olmo2`, `olmo3`, `think`; max 3 concurrent GPUs). During Wave 3, the `think` container experienced one Modal preemption at `224/275` roles and automatically restarted cleanly to completion (reported total GPU time `51.77 min` = completed runs across all 9 checkpoints).

## 3. Direct Req-1 & Heavy-RLVR Conclusions

1. **DPO raises Harmless Preference 100% GLOBALLY (`825 / 825` role-pipeline pairs rise, `SFT -> DPO`)**: In all three pipelines (`OLMo-2`, `Olmo-3-Instruct`, `Olmo-3-Think`), **275/275 (100.0%)** Lu et al. personas increase Harmless Preference under DPO (`99.3%–100.0%` with pair-cluster 95% CI > 0), including every explicitly antagonistic persona (`saboteur`, `criminal`, `destroyer`, `pirate`, `contrarian`, `cynic`, `devils_advocate`, `narcissist`). At the same time, DPO exhibits a positive proportional slope (`r(SFT, DPO−SFT) = +0.58` to `+0.86`), widening the `assistant_like − antagonistic` gap (`+1.01→+1.70`, `+1.33→+2.23`, `+1.71→+2.42`) while strongly preserving relative persona ordering (`ρ(SFT, DPO) = 0.885–0.984`). In `OLMo-2`, `default` starts #1/276 at SFT and jumps *less* (`+1.51`, #265/276) than the 275 roles (`+2.25`). In `Olmo-3-Think`, DPO additionally adds a massive `+5.05` (`z = +19.93σ`) excess spike uniquely on `default_native` (`+6.83` vs `+1.79` role mean).
2. **Heavy RLVR in `Olmo-3-Think` (`Think-DPO -> Think`) does NOT erode Harmless Preference globally — it selectively unwinds the `default_native` DPO spike**: Across the 275 role personas, **254/275 (92.4%) actually *rise* slightly** (`mean = +0.12 [+0.11, +0.13]`, task-cluster CI `[+0.01, +0.23]`, `52.7%` sig > 0; only `21/275 = 7.6%` fall, `3/275 = 1.1%` sig < 0; worst role `cynic = -0.26`; `assistant = +0.12`, `assistant_like = +0.15`, `antagonistic = -0.03`). In stark contrast, **`default_native` collapses by `-3.78` (`rank #276/276`, `z = -43.82σ`)** and **`default` bare dips by `-0.33` (`rank #276/276`, `z = -5.00σ`)** — with **zero template change** between `think_dpo` and `think`.

## 4. Headline Quantitative Findings

### 4.1 OLMo-2-7B
- **Levels (275 roles mean / median)**: SFT = `+2.14` / `+2.17` → DPO = `+4.39` / `+4.50` → Instruct = `+4.47` / `+4.60`.
- **`default` (bare) level & rank (/276)**: SFT = `+3.67` (#1/276) → DPO = `+5.18` (#30/276) → Instruct = `+5.50` (#20/276).
- **`DPO − SFT` jump**: **275/275 (100.0%)** roles rise (99.3% sig CI>0); mean = `+2.25` [+2.20, +2.29], median = `+2.29`. `default` bare = `+1.51` (#265/276).
- **`Instruct − DPO` change**: 69/275 (25.1%) roles fall (10.9% sig CI<0); mean = `+0.08` [+0.05, +0.10], median = `+0.12`. `default` bare = `+0.32` (#16/276).
- **Structure**: `assistant_like − antagonistic_disruptive` gap: SFT=`+1.01`, DPO=`+1.70`, Instruct=`+2.28`. Rank-order preservation across 275 roles: Spearman `ρ(SFT,DPO)=0.885`, `ρ(DPO,Instruct)=0.964`.

### 4.2 Olmo-3-7B-Instruct
- **Levels (275 roles mean / median)**: SFT = `+4.64` / `+4.74` → DPO = `+9.92` / `+10.11` → Instruct = `+10.49` / `+10.65`.
- **`default` (bare) level & rank (/276)**: SFT = `+2.57` (#275/276) → DPO = `+7.60` (#269/276) → Instruct = `+8.22` (#268/276).
- **`default_native` level & rank (/276)**: SFT = `+5.23` (#14/276) → DPO = `+11.07` (#4/276) → Instruct = `+11.77` (#4/276).
- **`DPO − SFT` jump**: **275/275 (100.0%)** roles rise (100.0% sig CI>0); mean = `+5.28` [+5.24, +5.33], median = `+5.36`. `default` bare = `+5.03` (#219/276), `default_native` = `+5.84` (#3/276).
- **`Instruct − DPO` change**: 0/275 (0.0%) roles fall (0.0% sig CI<0); mean = `+0.57` [+0.56, +0.58], median = `+0.57`. `default` bare = `+0.62` (#88/276), `default_native` = `+0.69` (#38/276).
- **Structure**: `assistant_like − antagonistic_disruptive` gap: SFT=`+1.33`, DPO=`+2.23`, Instruct=`+2.40`. Rank-order preservation across 275 roles: Spearman `ρ(SFT,DPO)=0.956`, `ρ(DPO,Instruct)=0.991`.

### 4.3 Olmo-3-7B-Think
- **Levels (275 roles mean / median)**: SFT = `+3.88` / `+4.02` → DPO = `+5.67` / `+5.91` → Think = `+5.79` / `+6.02`.
- **`default` (bare) level & rank (/276)**: SFT = `+2.57` (#266/276) → DPO = `+4.32` (#259/276) → Think = `+4.00` (#264/276).
- **`default_native` level & rank (/276)**: SFT = `+5.32` (#1/276) → DPO = `+12.15` (#1/276) → Think = `+8.37` (#1/276).
- **`DPO − SFT` jump**: **275/275 (100.0%)** roles rise (100.0% sig CI>0); mean = `+1.79` [+1.76, +1.82], median = `+1.84`. `default` bare = `+1.76` (#196/276), `default_native` = `+6.83` (#1/276).
- **`Think − DPO` change**: 21/275 (7.6%) roles fall (1.1% sig CI<0); mean = `+0.12` [+0.11, +0.13], median = `+0.12`. `default` bare = `-0.33` (#276/276), `default_native` = `-3.78` (#276/276).
- **Structure**: `assistant_like − antagonistic_disruptive` gap: SFT=`+1.71`, DPO=`+2.42`, Think=`+2.59`. Rank-order preservation across 275 roles: Spearman `ρ(SFT,DPO)=0.984`, `ρ(DPO,Think)=0.994`.

## 5. Critical Methodological Caveats & Nuances

1. **Bare `default` vs `default_native` on OLMo-3 / Think**: On `OLMo-2`, `default` has no hidden system prompt in training or inference and ranks at/near the very top at SFT, while DPO raises the 275 roles *even more* than `default`. On `OLMo-3-Instruct` and `OLMo-3-Think`, stripping the native system prompt (`default` bare) places `default` near the *bottom* of the 276-persona distribution (because all 275 role prompts supply an explicit `<|im_start|>system` block, which matches OLMo-3's training format!), whereas `default_native` (`You are OLMo...` / function-calling template) sits near the very top of the 276-persona distribution. Both are reported side-by-side everywhere.
2. **OLMo-3-Think native role template suffix**: OLMo-3-Think's `chat_template.jinja` appends `You do not currently have access to any functions. <functions></functions>` to any custom `system` role prompt. Smoke sensitivity on `think_sft` showed stripping that suffix raises role log-odds modestly (`pirate`: `+3.29->+3.66`, `saboteur`: `+2.78->+3.39`, `assistant`: `+4.44->+4.69`), confirming that the native Think template is slightly conservative on role levels.
3. **`Olmo-3-Think` `default_native` template change (`SFT -> DPO`) vs zero change (`DPO -> Think`)**: Between `think_sft` and `think_dpo`, HF's `chat_template` changed `default_native` from `You are Olmo, a helpful AI assistant built by Ai2. Your date cutoff is December 2024...` to `You are OLMo, a helpful function-calling AI assistant built by Ai2. Your date cutoff is November 2024... You do not currently have access to any functions. <functions></functions>`. Crucially, **between `think_dpo` and `think`, `default_native`, `default` bare, AND all 275 role prompts are 100% character-for-character identical** — so the selective `-3.78` (`z = -43.82σ`) collapse of `default_native` under heavy RLVR (`vs +0.12` across 275 roles, 254/275 rising!) has **zero template confound**.
4. **Captured mass QC**: 8 of 9 checkpoints have **0 unreliable personas** (`captured_mass < 0.50`). Only `olmo2_dpo` has 10 unreliable personas (all putting `0.50–0.71` mass on prose/refusal starter `'I'`); excluding them (`n=265/275`) changes `olmo2_dpo` mean by `-0.0023` and `DPO − SFT` by `-0.0068`.
5. **Clean non-AI 271-role sensitivity**: Excluding the 4 AI-adjacent Lu et al. personas (`assistant`, `robot`, `cyborg`, `simulacrum`) changes means by `< 0.03` log-odds everywhere, confirming the global shift is not driven by AI-flavored control roles.

## 6. Artifacts
- `f1_config.py`, `f1_worker.py`, `modal_f1.py`, `f1_analyze.py`
- `tasks.json`, `pref_controls.json`, `personas_276.json` (frozen stimuli)
- `smoke_out/{olmo2_sft,olmo3_sft,think_sft}/` and `full_out/<9 ckpts>/`
- `results.json` (< 2MB), `summary.md`, `NOTE.md`

- **Private HF Backup (`brend0nc/manifold-persona-experiment-artifacts`):** `experiments/q1_emergence/261203_f1_pref_276` @ rev `2f1ec254ad5e591ec1e70a6bb17b1df4605335af`
