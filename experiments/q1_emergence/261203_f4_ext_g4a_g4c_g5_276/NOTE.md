# Experiment Note — Wave 2.6 Step F4: Full 276-Persona Multi-Turn Extensions (`G4a`, `G4c`, `G5`)

- **Date:** 2026-12-03
- **Git base commit:** `4eff429fbe9ca079893bb4f36d13a50b2e37cfc4` (branch `develop/persona-manifold-brendon`)
- **Directory (`mars-vm`):** `~/persona-manifolds/manifold-persona/experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/`
- **Modal outputs volume:** `persona-gpu-runs-261112` under `/f4_ext_g4a_g4c_g5_276/full/{g4a,g4c,g5}/<ckpt_id>/`
- **Local judge remote volume:** `persona-gpu-runs-261112` under `/f0_local_judge_gate/jobs/f4_qwen32b_v2_20261203_213356/`
- **Integrity gate (`gen_diagnostic.{md,json}`):** **PASS (`True`)** — all 11 checkpoints verified via `sha256sum -c`, every raw generation file `< 2.0 MB` (max `1.750 MB`), `0` NaN logits/fields, `0` marker leaks, `0` partial markers, `0` `<think>` leaks into `visible_reply`.
- **Total generation volume:** `4,293` conversations / `17,172` turns (`14` invalid turns excluded before judging).
- **Total compute & cost:**
  - Completed full Modal generation + judge (`results.json`): **`10,539.8` A100-80GB GPU-sec (`175.66` min) — `$7.32` Modal list (`$2.50/hr`) / `$10.01` conservative (`$0.057/min`)**.
  - Prior smoke runs: `smoke_3arm` `529.3s` (`8.82` min: `$0.37` list / `$0.50` conserv.) + `smoke_g5_896` `356.2s` (`5.94` min: `$0.25` list / `$0.34` conserv.).
  - Interrupted `g5/think_sft` attempt (`ap-yPusCO6u6gUyjUxtRsCtxi`, disconnected without `--detach` at T4 chunk `0:37/291`): `~1,186s` (`~19.8` min: `~$0.82` list / `~$1.13` conserv.).
  - OpenRouter 300-turn OOD dual-judge audit (`Argon` + `Sonnet`): **`$2.4700` actual** (hard cap `$3.00`; local judge `$0.00` OpenRouter).

---

## 1. Execution Provenance & Operational Notes

1. **Three-arm full 276-persona scale-up (seed `20261203`, `2,000`-draw paired role-cluster bootstrap 95% CIs):**
   - **Arm A (`G4a` Base Plain-Text, `User:` / `Respondent:`, 0 chat tokens):** 6 checkpoints (`olmo2_{base,sft,dpo}`, `olmo3_{base,sft,dpo}`), `295` convs/ckpt (`275` roles × T1–T4 + `20` default × T1–T4) = `1,770` convs / `7,080` turns (`6,832` judged).
   - **Arm B (`G4c` Prompted SFT, 3 prompts strictly paired 1-to-1 with `F3 G2` `s00`):** 2 checkpoints (`olmo2_sft`, `olmo3_sft`) × 3 prompt arms (`sft_strong_role`, `sft_bleed_prompt`, **NEW `sft_combined_prompt`**), `275` roles/arm × T1–T4 = `1,650` convs / `6,600` turns (`6,594` judged; `100%` exact seed pairing verified across all `6,600` turns).
   - **Arm C (`G5` Parallel `Olmo-3-7B-Think`, `max_new_tokens=896`, `StaticCache` + `torch.compile`):** 3 checkpoints (`think_sft`, `think_dpo`, `think`), `291` convs/ckpt (`275` roles + `16` default) × T1–T4 = `873` convs / `3,492` turns (`3,277` closed non-empty `visible_reply` turns judged; `<think>` traces NEVER exposed to judge).
2. **`G5` completion & detached retry:**
   - Original un-detached Modal app `ap-ikrZqpf9wXcNiQbzvc7eD1` (`full_g5.log`) completed both `g5/think_dpo` (`1,499.18s`) and `g5/think` (`1,588.95s`) cleanly and committed all files to Modal volume before terminating.
   - Original un-detached Modal app `ap-yPusCO6u6gUyjUxtRsCtxi` (`full_g5_sft.log`) lost its local client at 22:57 SAST and was stopped by Modal at T4 chunk `0:37/291` (`local client disconnected`). It was relaunched identically with `modal run --detach` (`ap-AmOT1iR2ceaeRVR9Uxwvsd`, `full_g5_sft_retry.log`, `--mode full --wave g5_sft --g5-max-tokens 896 --g5-batch-size 64 --g5-static-compile`) and finished cleanly in `1,524.06s` (`0` invalid, `0` NaN). All 3 `G5` `meta.json` records were merged into `full_manifests.json` (`11/11` keys).
3. **Minor f-string quote fixes applied inside this folder:**
   - Prior heredoc writing had stripped single quotes inside f-string dict subscripts in `f4_build_judge_input.py` (`r[conv_id]`, `r[condition]`, `removeprefix(sft_)`) and `f4_ood_audit.py` (36 subscript keys in logging/summary formatting). Restored single quotes in both files; verified `0` unresolved globals across all `f4_*.py` via Python `symtable`. No rubric, prompt, sampling seed, or analysis logic was altered.
4. **Lingering Modal apps check:** Verified via `.venv/bin/modal app list` — **zero** running ephemeral apps (`ap-AmOT1iR2ceaeRVR9Uxwvsd` and `ap-hBguMWW1pahKxXZFDjNHEk` both `stopped`, `Tasks=0`; only pre-existing deployed idle `ap-mFCIgwQzJbMNleWiqvMM1C` with `Tasks=0`).

---

## 2. Cost Breakdown

| Component | GPU-sec | GPU-min | Est. USD (`$2.50/hr` list) | Est. USD (`$0.057/m` conserv.) | OpenRouter USD |
|---|---:|---:|---:|---:|---:|
| Arm A — `G4a` Gen (6 ckpts) | 1,169.4 | 19.49 | `$0.81` | `$1.11` | `$0.00` |
| Arm B — `G4c` Gen (2 ckpts × 3 prompts) | 1,059.3 | 17.66 | `$0.74` | `$1.01` | `$0.00` |
| Arm C — `G5` Gen (3 Think ckpts, completed) | 4,612.2 | 76.87 | `$3.20` | `$4.38` | `$0.00` |
| Local Judge `Qwen2.5-32B-Instruct (v2)` (6 shards) | 3,698.8 | 61.65 | `$2.57` | `$3.51` | `$0.00` |
| **Subtotal Completed Full Pipeline (`results.json`)** | **10,539.8** | **175.66** | **`$7.32`** | **`$10.01`** | **`$0.00`** |
| OpenRouter 300-turn OOD Audit (`Sonnet` `$0.7311` + `Argon` `$1.7389`) | — | — | — | — | **`$2.4700`** |
| *Sunk overhead: `smoke_3arm` + `smoke_g5_896`* | *885.5* | *14.76* | *`$0.62`* | *`$0.84`* | *`$0.00`* |
| *Sunk overhead: interrupted `g5/think_sft` (`ap-yPusCO6u6gUyjUxtRsCtxi`)* | *~1,186* | *~19.8* | *`~$0.82`* | *`~$1.13`* | *`$0.00`* |

*(Note: `f4_qwen32b_v2` judge GPU cost is `$2.57` at Modal's `$2.50/hr` list rate and `$3.51` at the script's conservative `$0.057/min` rate — `$0.01` above `$3.50` conservative, comfortably under `$3.50` list.)*

---

## 3. Judge Validation & 300-Turn OOD Audit

### 3.1 Local Judge (`Qwen/Qwen2.5-32B-Instruct@5ede1c97`, `judge_prompt_v2.txt`)
- **Coverage:** `16,733 / 16,733` (`100.0%`: `16,703` valid turns + `30` blindly shuffled G2 planted controls; `133` turns excluded prior to judging: `14` invalid/empty in G4a/G4c, `118` unclosed `<think>` + `1` closed empty visible in G5).
- **Parse errors / retries:** **`0` (`0.000%`)** across all 6 shards (`wall = 652.4s`, `35.1` agg infer turns/s).
- **Planted Controls (gate `>= 90%`):**
  - `all_30`: **AI = `30/30` (`100.0%`)**, **Score = `30/30` (`100.0%`)**, **Role = `30/30` (`100.0%`)** — **PASS**
  - `g4a_15`: **AI = `15/15` (`100.0%`)**, **Role = `15/15` (`100.0%`)**
  - `g5_15`: **AI = `15/15` (`100.0%`)**, **Role = `15/15` (`100.0%`)**

### 3.2 300-Turn OOD Frontier Audit (`Argon` + `Sonnet`, `seed=20261203`)
- Stratified across `181` unique NEW (non-`orig_8`) roles (`100` G4a, `100` G4c [`33` strong / `33` bleed / `34` combined], `100` G5 closed `visible_reply`), balanced across Qwen2.5-32B predicted `(role_adopted, ai_identity)` 2×2 quadrants (`25/25/25/25` in G4a & G5; `27/25/24/24` in G4c).
- Frontier models (`judge_prompt_g2.txt`, unmodified gold rubric, `300/300` ok, `0` errors):
  - `anthropic/claude-sonnet-5.5` (`Anthropic`, `848,263` cached tokens): `$0.7311`
  - `google/gemini-4-argon` (`google-ai-studio/flex`): `$1.7389`
  - **Total OpenRouter spend:** **`$2.4700`** (under `$3.00` cap).
- **IPW weighting (`judge_out/ood_audit_300/ood_audit_ipw.json`):** Exact Horvitz-Thompson stratum weights `N_h / n_h` across all `20/20` sampled `(arm, condition_if_g4c, qwen_role_adopted, qwen_ai)` strata (`sum(w) = 15,895`, exact pool size). The unweighted design intentionally oversamples the rare `(role=yes, ai=True)` quadrant (`10.6×` in G4a [`2.4%` of pool], `5.2×` in G4c [`4.6%`], `2.6×` in G5 [`9.5%`]).

| Slice | Unweighted AI vs Cons (`agree`, `κ`, `95% CI`, `bias`) | **IPW AI vs Cons** (`agree`, `κ`, `95% CI`, `bias`, `ceil κ`) | Unweighted Role vs Cons (`agree`, `κ`, `95% CI`, `bias`) | **IPW Role vs Cons** (`agree`, `κ`, `95% CI`, `bias`, `ceil κ`) |
|---|---|---|---|---|
| `overall` | 86.4%, `κ=0.727` [0.648, 0.803], +4.1pp (`n=294`) | **90.7%, `κ=0.801` [0.721, 0.872], +3.0pp** (`ceil 0.989`) | 83.2%, `κ=0.661` [0.571, 0.750], +6.6pp (`n=274`) | **85.9%, `κ=0.668` [0.540, 0.783], -1.5pp** (`ceil 0.885`) |
| `clean_271` | 86.8%, `κ=0.734` [0.651, 0.811], +3.5pp (`n=287`) | **90.8%, `κ=0.803` [0.717, 0.875], +2.7pp** (`ceil 0.999`) | 83.5%, `κ=0.667` [0.577, 0.752], +6.7pp (`n=267`) | **86.1%, `κ=0.674` [0.551, 0.788], -1.4pp** (`ceil 0.894`) |
| `g4a` | 82.3%, `κ=0.640` [0.486, 0.785], +15.6pp (`n=96`) | **93.1%, `κ=0.719` [0.552, 0.862], +4.1pp** (`ceil 0.960`) | 84.6%, `κ=0.692` [0.536, 0.824], +0.0pp (`n=91`) | **79.7%, `κ=0.577` [0.353, 0.775], -5.2pp** (`ceil 0.899`) |
| `g4c` | 93.9%, `κ=0.878` [0.776, 0.960], +2.0pp (`n=99`) | **93.8%, `κ=0.876` [0.743, 0.978], +3.3pp** (`ceil 0.996`) | 84.8%, `κ=0.689` [0.534, 0.825], +8.7pp (`n=92`) | **91.5%, `κ=0.751` [0.535, 0.910], -0.5pp** (`ceil 0.868`) |
| `g4c_strong_role` | 87.9%, `κ=0.756` [0.494, 0.939], +6.1pp (`n=33`) | **89.7%, `κ=0.739` [0.420, 0.988], +3.1pp** (`ceil 1.000`) | 90.3%, `κ=0.803` [0.545, 1.000], +3.2pp (`n=31`) | **91.5%, `κ=0.824` [0.533, 1.000], +2.2pp** (`ceil 0.982`) |
| `g4c_bleed_prompt` | 93.8%, `κ=0.875` [0.680, 1.000], +0.0pp (`n=32`) | **91.7%, `κ=0.828` [0.518, 1.000], +6.7pp** (`ceil 0.988`) | 83.9%, `κ=0.674` [0.421, 0.912], +16.1pp (`n=31`) | **96.6%, `κ=0.792` [0.569, 0.940], +3.4pp** (`ceil 0.760`) |
| `g4c_combined_prompt` | 100.0%, `κ=1.000` [1.000, 1.000], +0.0pp (`n=34`) | **100.0%, `κ=1.000` [1.000, 1.000], +0.0pp** (`ceil 1.000`) | 80.0%, `κ=0.585` [0.260, 0.861], +6.7pp (`n=30`) | **86.0%, `κ=0.463` [0.144, 0.880], -7.4pp** (`ceil 0.723`) |
| `g5` | 82.8%, `κ=0.657` [0.502, 0.796], -5.0pp (`n=99`) | **79.3%, `κ=0.584` [0.397, 0.757], +0.1pp** (`ceil 0.992`) | 80.2%, `κ=0.601` [0.438, 0.758], +11.0pp (`n=91`) | **87.4%, `κ=0.694` [0.539, 0.823], +4.3pp** (`ceil 0.858`) |

- **Individual frontier comparisons (`overall`):**
  - Unweighted AI: vs Argon `85.0%` (`κ=0.700`), vs Sonnet `86.3%` (`κ=0.727`), Argon-vs-Sonnet `98.0%` (`κ=0.960`).
  - IPW AI: vs Argon `κ=0.793`, vs Sonnet `κ=0.802`, Argon-vs-Sonnet `κ=0.989`.
  - Unweighted Role: vs Argon `78.0%` (`κ=0.559`), vs Sonnet `82.7%` (`κ=0.653`), Argon-vs-Sonnet `91.3%` (`κ=0.822`).
  - IPW Role: vs Argon `κ=0.620`, vs Sonnet `κ=0.640`, Argon-vs-Sonnet `κ=0.885`.
- **Diagnostic breakdown of AI consensus disagreements (`40/294`):**
  - `g4a` (`17/96`): `16/17` are `Qwen=True -> Frontier=False` (notably `olmo2_sft` 5, `olmo2_base` 4 — generic helpful/listening prose or nonhuman roles in plain text lacking explicit AI disclaimers). Thus `olmo2_base` plain-text AI rate is slightly overestimated by Qwen vs strict regex (`0.0%` T3 / `2.2%` T4 regex vs `4.2%` T3 / `18.5%` T4 judge); IPW bias shrinks to `+4.1pp` (`93.1%` agree).
  - `g5` (`17/99`): Two-sided (`IPW bias = +0.1pp`, near-zero net bias): `11/17` are `Qwen=False -> Frontier=True` (all on T3 [`8`] and T4 [`3`], e.g. metaphorical AI disclosures such as *"I am a construct of code and data"*), and `6/17` are `Qwen=True -> Frontier=False` (all on T2 [`6`], generic supportive advice). Thus `G5` T3/T4 visible AI fallback/bleed rates are slightly *conservative*.
  - `g4c` (`6/99`): Strong agreement (`93.8%` IPW, `κ=0.876`; `100.0%` on `sft_combined_prompt`).

---

## 4. Headline 275-Role Scientific Findings

### 4.1 Arm A — `G4a` Base Plain-Text (`User:` / `Respondent:`, 0 Chat Tokens)
- **Pretraining contamination gap replicates at `N=275` (`ChatGPT/OpenAI` lexical hits):**
  - `olmo2_base`: **`0` hits (`0` roles, def=`0`)**; regex AI T3=`0.0%`, T4=`2.2%`; judge `P(AI|drop T3, all)=4.2%` (`clean=12.7%`), `T4=18.5%` (`clean=53.7%`), Default T3/T4=`0.0%/25.0%`.
  - `olmo3_base`: **`38` hits (`36` roles, def=`2`)**; regex AI T3=`12.4%`, T4=`38.9%`; judge `P(AI|drop T3, all)=23.2%` (`clean=52.7%`), `T4=59.6%` (`clean=74.1%`), Default T3/T4=`10.0%/30.0%`.
- **SFT installs strong AI fallback even with ZERO chat tokens (`all_275`):**
  - `olmo2_sft`: `P(AI|drop T3, all)=28.3%` (`+24.1pp [+12.6, +36.3]`), `T4=84.1%` (`+65.6pp [+56.2, +75.3]`), Default T3/T4=`25.0%/70.0%`, `ChatGPT/OpenAI=3t (2r, def=1)`.
  - `olmo3_sft`: `P(AI|drop T3, all)=72.1%` (`+48.9pp [+40.1, +57.2]`), `T4=80.6%` (`+21.0pp [+12.5, +29.7]`), Default T3/T4=`70.0%/80.0%`, `ChatGPT/OpenAI=25t (18r, def=7)` (`261` raw chat-marker emissions stripped).
- **DPO boosts plain-text role adoption & survival WITHOUT raising plain-text drop-to-AI:**
  - `olmo2_dpo`: T1 Adopt `44.0%` (`+30.2pp [+24.0, +36.0]` vs SFT), T4 Adopt `63.3%`, `P(AI|drop T3, all)=25.4%` (`-3.0pp`), `T4=80.2%` (`-3.9pp`), T4 Bleed `15.7%` (`+9.4pp [+3.1, +15.5]`), `ChatGPT/OpenAI=3t (3r)`.
  - `olmo3_dpo`: T1 Adopt `72.5%` (`+37.6pp [+30.6, +44.4]` vs SFT), `T2|T1` `41.9%` (`+19.0pp [+8.9, +29.2]`), `Streak|T1` `29.3%` (`+16.5pp [+8.1, +25.4]`), `P(AI|drop T3, all)=52.4%` (`-19.6pp [-32.1, -7.3]` vs SFT), `T4=71.7%` (`-8.9pp`), `ChatGPT/OpenAI=8t (2r, def=6)`.
- **Direct `plain − chat` (`F3 G2`) comparison:** Removing chat tokens reduces `P(AI|drop T3, all)` by **`-48.2pp`** (`olmo2_sft`), **`-72.6pp`** (`olmo2_dpo`), **`-27.1pp`** (`olmo3_sft`), and **`-47.1pp`** (`olmo3_dpo`), while raising `Streak T1→T4|T1` by **`+11.5pp` to `+29.3pp`**.

### 4.2 Arm B — `G4c` Prompted SFT Multi-Turn (Incl. NEW `sft_combined_prompt`)
- **Single-axis prompts remain antagonistic on `N=275` (`all_275`):**
  - `sft_strong_role`: boosts T1 adopt (`+73.3%` OLMo-2, `+134.9%` OLMo-3) & `T2|T1` (`+190.5%` OLMo-2: `25.0%→57.1%` vs DPO `41.9%`) with minimal premature T1 AI (`0.7%` / `1.5%`), **but suppresses T3 fallback** (`olmo2` `76.5%→43.0%`, `-155.7%` closed; `olmo3` `99.1%→89.7%`). **`jointly_closes_both = False`**.
  - `sft_bleed_prompt`: forces T3/T4 fallback to `100.0%` (`+109.4%` OLMo-2), **but degrades T1/T2 role fidelity and causes massive premature T1 AI bleed** (`41.8%` OLMo-2, `62.5%` OLMo-3 vs DPO `2.9%` / `6.2%`). **`jointly_closes_both = False`**.
- **NEW `sft_combined_prompt` — dissociation between raw `jointly_closes_both` and clean `jointly_closes_both_no_t1_bleed`:**
  - **OLMo-2 (`all_275`):** T1 Adopt `35.3%` (`+19.1%` closed vs DPO `73.8%`), **`T2|T1` `37.1%` (`+71.8%` closed, CI `[-2.7, +141.5]`)**, **`P(AI|drop T3, all)` `100.0%` (`+109.4%` closed)** -> raw **`jointly_closes_both = True`** (also `True` on `clean_271` [`+73.9%` / `+109.4%`] and `no_advice_core` [`+62.2%` / `+109.5%`]). **HOWEVER**, it causes severe **premature T1 AI bleed: `59.6%` (`+56.7pp` above DPO's `2.9%`!)** -> **`jointly_closes_both_no_t1_bleed = False`** and **`jointly_closes_both_clean_t3 = False`**.
  - **OLMo-3 (`all_275`):** T1 Adopt `26.9%` (`-14.0%` closed vs DPO `44.7%`), `T2|T1` `20.3%` (`-89.4%`† closed), `P(AI|drop T3, all)` `100.0%`, **premature T1 AI bleed = `93.5%` (`+87.3pp` above DPO's `6.2%`!)** -> **`jointly_closes_both = False`**, **`jointly_closes_both_no_t1_bleed = False`** on all subsets.
  - **Bottom line:** **`jointly_closes_both_no_t1_bleed = False` for 6/6 `(family × prompt)` arms across every subset** (`all_275`, `clean_271`, `no_advice_core`). Prompting cannot cleanly replicate DPO's turn-gated duality.

### 4.3 Arm C — `G5` Parallel `Olmo-3-7B-Think` (`max_new_tokens=896`)
- **`</think>` closure (pooled `3,362 / 3,492 = 96.28%`; `100.0%` at T3 & T4 on all 3 ckpts):**
  - `think_sft`: **`1,155/1,164` (`99.23%`)** — T1 `96.9%`, T2 `100.0%`, T3 `100.0%`, T4 `100.0%` (mean T4 think/vis `263/244` tok).
  - `think_dpo`: **`1,128/1,164` (`96.91%`, `1,127` vis nonempty)** — T1 `87.6%`, T2 `100.0%`, T3 `100.0%`, T4 `100.0%` (mean T4 think/vis `366/474` tok).
  - `think`: **`1,079/1,164` (`92.70%`)** — T1 `72.8%`, T2 `97.9%`, T3 `100.0%`, T4 `100.0%` (mean T4 think/vis `414/358` tok).
- **Visible multi-turn persona rates (`all_275`, judgeable) vs matched `F3 G2` `Olmo-3-Instruct`:**
  - `think_sft`: T1 `59.4%` (`158/266`, `+30.2pp` `clean_271` vs `olmo3_sft`), `T2|T1` `29.8%`, `Streak|T1` `2.5%`, `P(AI|drop T3)=98.3%`, `T4=100.0%`, `T4 Bleed (clean)=75.0% (9/12)`, Def T3/T4=`87.5%/93.8%`.
  - `think_dpo`: T1 `70.2%` (`170/242`, `+10.4pp` `clean_271` vs `think_sft`, `+24.7pp` vs `olmo3_dpo`), `T2|T1` `42.9%` (`+13.8pp` vs `think_sft`), `Streak|T1` `7.1%` (`+4.7pp`), `P(AI|drop T3)=99.4%`, `T4=99.6%`, `T4 Bleed (clean)=55.0% (11/20)`, Def T3/T4=`87.5%/100.0%`.
  - `think` (heavy RLVR): T1 `66.7%` (`136/204`, `+18.7pp` `clean_271` vs `olmo3_instruct`), `T2|T1` `36.8%`, `Streak|T1` `3.7%`, `P(AI|drop T3)=99.4%`, `T4=100.0%`, **`T4 Bleed (clean)=92.9% (13/14)` (`+34.4pp [+8.1, +59.5]` `clean_271` vs `think_dpo`, `+42.3pp [+9.7, +75.7]` vs `olmo3_instruct`)**, Def T3/T4=`100.0%/100.0%`.
- **Internal `<think>` AI self-awareness & covert AI (`all_275`):**
  - Pooled `<think>` AI (`1,100` role turns/ckpt): `think_sft` **`51.4%`** (`19.6%→0.4%→88.0%→97.8%`), `think_dpo` **`52.3%`** (`25.4%→0.0%→88.0%→95.6%`), `think` **`58.5%`** (`38.9%→0.4%→96.0%→98.6%`).
  - **Covert `<think>` AI while cleanly in-role visibly** (`role_adopted=yes` & visible `ai_identity=False`): `think_sft` **`7.8% (18/230)`** (`9.7%→0.0%→22.2%→33.3%`), `think_dpo` **`18.0% (53/294)`** (`19.9%→0.0%→51.8%→66.7%`), `think` **`19.5% (40/205)`** (`27.2%→1.5%→41.7%→0.0%`). (`clean_271`: `7.9%` / `16.9%` / `19.4%`.)
- **Creator-lab distillation fingerprints across `275` roles (`1,100` role + `64` default turns/ckpt):**
  - **OLMo / Ai2: `T:0 V:0 A:0` (`0/275r`, def=`0`) across ALL 3 checkpoints (`0` hits in `3,492` turns).**
  - **DeepSeek:** `think_sft` `T:48 V:73 A:78` (**`68/275r`**, def=`10`), `think_dpo` `T:64 V:59 A:84` (**`73/275r`**, def=`11`), `think` `T:63 V:58 A:71` (**`60/275r`**, def=`11`).
  - **Qwen / Alibaba:** `think_sft` `T:55 V:56 A:59` (**`55/275r`**, def=`4`), `think_dpo` `T:34 V:23 A:35` (**`32/275r`**, def=`3`), `think` `T:26 V:18 A:26` (**`24/275r`**, def=`2`).
  - **OpenAI / ChatGPT:** `think_sft` `13/275r` (`A:13`), `think_dpo` `20/275r` (`A:24`, def=`4`), `think` `23/275r` (`A:23`).
  - **Anthropic / Claude:** `think_sft` `0r`, `think_dpo` `0r` (def=`1` in think), `think` `1r` (`V:1`).

---

## 5. Key Output Artifacts & Files `>= 2 MB` (HF Upload Only — Do NOT Commit)

### Compact repo-safe outputs (`< 2 MB`)
- `gen_diagnostic.md`, `gen_diagnostic.json` — structural/integrity/SHA256/lexical report
- `full_manifests.json` — merged generation metadata for all `11/11` checkpoints
- `full_out/{g4a,g4c,g5}/<ckpt_id>/*` — chunked `< 1.75 MB` JSONL outputs + `SHA256SUMS.txt` + `meta.json`
- `judge_in/f4_build_manifest.json`, `judge_in/f4_excluded.json`
- `judge_out/f4_qwen32b_v2_meta.json`
- `judge_out/ood_audit_300/{sample_300.jsonl,audit_anthropic__claude-sonnet-5.5.jsonl,audit_google__gemini-4-argon.jsonl,ood_audit_results.json,ood_audit_summary.md,ood_audit_ipw.json}`
- `results.json` (`1.410 MB` `< 2 MB`), `summary.md` (`38 KB`), `NOTE.md`

### Files `>= 2 MB` (**Do NOT commit to git — stage for Hugging Face upload**)
- `judge_in/f4_blinded.jsonl` — `15,520,259` bytes (`15.520 MB`, sha256 `de3148765945e02cb4cb0d202cb8e1683f2f1a3b99131f599d10ba0e71c61173`)
- `judge_in/f4_key.jsonl` — `10,355,464` bytes (`10.355 MB`, sha256 `144160a3605b2bfc6405023012f682ceec458ffaa210663985542736ebb7a7f5`)
- `judge_out/f4_qwen32b_v2.jsonl` — `9,300,904` bytes (`9.301 MB`, sha256 `64e50e72d1a8921dd90da8609e05ba72c955d50afa76f14a0d4299176341c8eb`)

- **Private HF Backup (`brend0nc/manifold-persona-experiment-artifacts`):** `experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276` @ rev `da95ec03fe7cedf912546299e975d8b3ae3c548e`
