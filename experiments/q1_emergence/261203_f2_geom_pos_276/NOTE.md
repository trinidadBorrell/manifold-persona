# Wave 2.6 Step F2 — Full 276-Persona Position, Control-Persona L2 Tightening & Doc-2 Cloud Geometry

**Date:** 2026-12-03
**Status:** Complete (6/6 GPU checkpoints + full CPU analysis; `$0` OpenRouter, `~$2.02` Modal A100-80GB)
**Artifacts:**
- `results.json` (`1.937 MB`, exact lossless compact JSON; full copy on Modal volume `persona-gpu-runs-261112:/f2_geom_pos_276/analysis/results_full.json`)
- `summary.md` (complete tables across Parts A, B, C, D, layers `L9/L17/L23`, `with_prompt` & `reread_empty`)
- `full_manifests.json` (per-checkpoint GPU integrity, throughput, VRAM, timings)
- `f2_config.py`, `f2_generate_extract.py`, `f2_analyze.py`, `f2_make_summary.py`, `modal_f2.py`, `test_f2.py`

---

## 1. Experimental Setup & Integrity

- **Scale:** All **276** Lu et al. personas (`275` roles from `refs/assistant-axis/roles/instructions/*.json` using `instruction[0]['pos']` + `default` with `""`) × **20** extraction questions (`extraction_questions.jsonl` ids `0..19`) across **6** pinned 7B checkpoints (`olmo2_{sft,dpo,instruct}`, `olmo3_{sft,dpo,instruct}`).
- **Data volume:** `33,120` generated replies (`5,520`/ckpt, `max_new_tokens=96`, exact `SeededSampler`) and `66,240` activation extractions across two read modes (`with_prompt` and `reread_empty`, i.e., re-reading every reply with an empty system prompt to test prompt-leakage confounds) at layers `L9, L17, L23`.
- **Integrity:** **`0`** invalid replies, **`(0, 0)`** valid-row NaNs (`with_prompt`, `reread_empty`), exact tokenizer & commit hash verification across all 6 checkpoints. Total GPU time `2,131.0s` (`35.52 min`, `~$2.02` Modal A100-80GB). CPU analysis completed in `1,154.5s` (`2,000` bootstrap draws, seed `20261203`).

---

## 2. Headline Findings

### Finding 1 (Part A — Position & `reread_empty` Prompt-Leakage Control): DPO Snaps OLMo-3 to the Assistant Pole Across All 276 Personas; OLMo-2 Starts Near the Pole at SFT and Tightens Its Upper Tail at DPO; RLVR (DPO → Instruct) Is Flat in Both Families

- **OLMo-3 (`L17`, `0 = Assistant pole`, `1 = opposite end`):**
  - `with_prompt`: Default sits near the middle/scattered at SFT (**median `+0.302`**, mean `+0.262`, IQR `0.573`, p90 `+0.695`, `60%` tail `>0.25`, `Var(PC1)=17.4%`, `cos(SFT, Inst)=0.555`), then **snaps decisively to the Assistant pole at DPO** (**median `+0.032`**, `ΔMed = -0.269 [-0.512, -0.011]`, `ΔIQR = -0.433 [-0.821, -0.104]`, tail `60% → 5%`, `Var(PC1)` jumps `17.4% → 28.6%`, `cos(DPO, Inst)=0.995`), and stays flat at Instruct (**median `+0.018`**, `ΔMed = -0.014 [-0.062, +0.039]`, `Var(PC1)=28.4%`).
  - **`reread_empty` confirms this is NOT a system-prompt artifact:** Re-reading all 33,120 replies with zero system prompt gives virtually identical stage dynamics (`L17`: SFT median **`+0.244`**, IQR `0.547`, `50%` tail, `Var(PC1)=17.9%` → DPO **`-0.007`**, `ΔMed = -0.250 [-0.449, -0.014]`, `ΔIQR = -0.388 [-0.740, -0.084]`, `Var(PC1)` jumps **`17.9% → 34.8%`** → Instruct **`-0.002`**, `Var(PC1)=34.7%`). Cross-read alignment is extremely high (`L17` PC1 `cos = 0.940 / 0.950 / 0.944`; 275-role projection Spearman `ρ = 0.981 / 0.989 / 0.991`).
  - **Methodological catch on OLMo-3 Lu Contrast:** In `with_prompt`, `Lu CV-50` is strongly negative (`-1.350 → -0.972 → -0.840`, `cos(Lu, PC1) = 0.024` at SFT) because OLMo-3 `default` uses `chat_bare` (no `<|im_start|>system` header) while all 275 roles carry a system block, so `default − mean(roles)` absorbs the system-header presence direction. Under `reread_empty`, that confound disappears: `cos(Lu, PC1)` jumps `0.125 → 0.539 → 0.682`, and `Lu CV-50` collapses cleanly from **`+0.525`** (SFT) to **`+0.004`** (DPO) and **`+0.031`** (Instruct).
  - Replicates identically at `L9` (`+0.289 → -0.004 → 0.000` `with_prompt`; `+0.213 → +0.003 → +0.005` `reread_empty`) and `L23` (`+0.269 → +0.021 → +0.037` `with_prompt`; `+0.212 → -0.011 → -0.007` `reread_empty`).

- **OLMo-2 (`L17`):**
  - Already positioned at the Assistant pole at SFT (`with_prompt` med `-0.003`, `Var(PC1)=24.0%`, `cos(SFT, Inst)=0.725`; `reread_empty` med `-0.034`, `Var(PC1)=31.9%`).
  - DPO rotates PC1 onto the Instruct axis (`cos(DPO, Inst) = 0.997 / 0.998`) and trims the right tail (`with_prompt` IQR `0.194 → 0.125`, p90 `+0.226 → +0.075`; `reread_empty` IQR `0.177 → 0.136`, p90 `+0.242 → +0.092`), though bootstrap CIs on median/IQR shifts span zero (`ΔMed = -0.025 [-0.107, +0.046]`). Instruct stays virtually identical to DPO (`med -0.020 / +0.004`).
  - Cross-read alignment (`with_prompt` vs `reread_empty`) at `L17`: `cos = 0.839 / 0.915 / 0.916`, `ρ = 0.971 / 0.951 / 0.954` (`L9`: `ρ = 0.996–0.997`; `L23`: `ρ = 0.957–0.962`).

---

### Finding 2 (Part B — Control-Persona 4096-d L2 Tightening Rank `/276`): Falsifies "Default-Specific" 4096-d L2 Tightening — Tightening Is Global Across All 276 Personas

- **OLMo-2 (`L17`, `SFT → DPO` and `SFT → Instruct`):**
  - `default` ranks **`276 / 276`** (**dead last — `100.0%` of the 275 control personas tighten MORE than `default`!**) on raw `l2_mean` (`default` ratio `0.940` vs 275-role median `0.803` `with_prompt`; `0.940` vs `0.795` `reread_empty`), `l2_mean / overall_rms` (`1.148` vs `0.981`), and `l2_mean / between_rms` (`0.952` vs `0.813`) — and the exact same **`276/276`** rank holds across `SFT → Instruct`, `reread_empty`, `L9`, and `L23` (`274/276` at `L23 reread_empty SFT→Inst`).
  - Mechanism: At OLMo-2 SFT, `default` is *already* tighter than roles (`v12_spread_log_ratio = -0.314` `with_prompt`, `-0.361` `reread_empty`) and writes long replies (`87.0` toks vs `41.5` toks for roles). DPO lengthens role replies (`41.5 → 90.7` toks) and contracts role within-spread by ~20%, bringing `v12_spread_log_ratio` to `~0` (`-0.001` DPO, `+0.032` Instruct). On 1D `Stage PC1 SD_01`, `default` sits near the median (`138/276` `with_prompt`, `103/276` `reread_empty`).

- **OLMo-3 (`L17`, `SFT → DPO` and `SFT → Instruct`):**
  - `default` sits right in the **middle of the 276-persona distribution**:
    - `SFT → DPO`: `default` raw L2 ratio `0.928` vs 275-role median `0.925` (**rank `161/276`**, `58.2%` tighter) in `with_prompt`; `0.928` vs `0.932` (**rank `124/276`**, `44.7%` tighter) in `reread_empty`.
    - `SFT → Instruct`: `0.912` vs `0.913` (**rank `136/276`**) `with_prompt`; `0.912` vs `0.916` (**rank `119/276`**) `reread_empty`.
    - Even the dramatic 64% drop in `Stage PC1 SD_01` (`0.359` `with_prompt`, `0.412` `reread_empty`) matches the 275-role median (`0.353`, rank `147/276`; `0.401`, rank `157/276`).
  - **What DOES happen globally at DPO:** Between-persona separation expands sharply relative to within-persona spread (`Between/Within RMS` rises `0.332 → 0.412 → 0.434` in OLMo-2 `with_prompt`, `0.245 → 0.352 → 0.372` `reread_empty`; and `0.150 → 0.250 → 0.256` in OLMo-3 `with_prompt`, `0.136 → 0.219 → 0.224` `reread_empty` — nearly tripling `Between/Within Var` in OLMo-3 from `0.023 → 0.063`).
  - **Claim discipline:** Drop any claim that `default` uniquely contracts in full 4096-d L2 spread relative to other personas. Instead, DPO produces a **global between-persona manifold organization + uniform within-persona contraction**, while `default` moves onto (OLMo-3) or remains pinned at (OLMo-2) the Assistant pole.

---

### Finding 3 (Part C — Doc-2 Cloud Geometry Across All 276 Personas): Strong Assistant-Axis Cloud Geometry Emerges Abruptly at DPO in OLMo-3 (Flat at Instruct) and Replicates Under `reread_empty`

All Spearman `ρ` values are oriented with `+ = Assistant pole` across the `275` roles (`L17_with_prompt_qcent_pca50` primary, with `L17_reread_empty_qcent_pca50` replication):

- **OLMo-3 (`SFT → DPO → Instruct`):** Weak/modest at SFT, then **every single Doc-2 cloud-geometry correlation surges at DPO (`|Δρ| = 0.23–0.61`, all 95% CIs exclude 0) and stays flat at Instruct**:
  - **MST Tree Length (`tree_length`, H0 persistence, q-centered):** `-0.136 → -0.743 → -0.747` (`Δρ_DPO = -0.607 [-0.73, -0.48]`, `Δρ_Inst = -0.004`); `reread_empty`: `-0.198 → -0.739 → -0.746`; `full4096`: `-0.325 → -0.813 → -0.857`.
  - **Scale-free `tree_length_unit_rms`:** `+0.181 → +0.701 → +0.692` (`Δρ_DPO = +0.520 [+0.39, +0.65]`); `reread_empty`: `+0.242 → +0.686 → +0.702`.
  - **Intrinsic Dimension (`MLE k=5` / `k=10`):** `k=5`: `+0.151 → +0.442 → +0.373` (`Δρ_DPO = +0.291 [+0.15, +0.44]`); `k=10`: `+0.120 → +0.523 → +0.536` (`reread_empty` `k=5`: `+0.140 → +0.418 → +0.388`; `k=10`: `+0.173 → +0.518 → +0.539`).
  - **Forman-Ricci Curvature (`forman_w1d_k5` / `forman_aug_k5`):** `w1d`: `-0.357 → -0.587 → -0.588` (`Δρ_DPO = -0.230 [-0.35, -0.11]`); `aug`: `-0.277 → -0.584 → -0.626` (`Δρ_DPO = -0.307 [-0.45, -0.17]`); `reread_empty`: `w1d -0.396 → -0.528 → -0.561`, `aug -0.357 → -0.599 → -0.570`; `full4096`: `aug -0.294 → -0.624 → -0.688`.
  - **Linear CKA to `default` (`cka_default`):** `+0.379 → +0.789 → +0.691` (`Δρ_DPO = +0.410 [+0.31, +0.52]`); `reread_empty`: `+0.419 → +0.748 → +0.717`; `full4096`: `+0.325 → +0.794 → +0.784`.
  - Replicates across `L9`, `L23`, `pca20`, `full4096` (except `MLE` in 4096-d), and across `vs_stage_pc1`, `vs_fixed_inst_pc1`, and `vs_lu_contrast`.

- **OLMo-2 (`SFT → DPO → Instruct`):** Present already at SFT (partly inflated by SFT's strong role reply-length confound `ρ(len, PC1) = +0.806`), attenuates on raw `tree_length` at DPO as short role replies lengthen (`41.5 → 90.7` toks), and remains robustly significant at DPO & Instruct with the **exact same sign pattern as OLMo-3**:
  - `tree_length`: `-0.861 → -0.365 → -0.351` (`reread_empty`: `-0.895 → -0.461 → -0.473`; `full4096`: `-0.907 → -0.669 → -0.656`).
  - `tree_length_unit_rms`: `+0.296 → +0.267 → +0.275` (`reread_empty`: `+0.366 → +0.304 → +0.270`).
  - `MLE k=5` / `k=10`: `k=5` rises `+0.177 → +0.210 → +0.244`; `k=10` rises `+0.079 → +0.303 → +0.293`.
  - `forman_w1d_k5`: `-0.425 → -0.290 → -0.324`; `forman_aug_k5`: `-0.247 → -0.152 → -0.320`.
  - `cka_default`: `+0.465 → +0.294 → +0.344` (`reread_empty`: `+0.497 → +0.355 → +0.364`).

- **Important Sensitivity & Interpretive Findings (Must Report Explicitly):**
  1. **Question-centered (`qcent`) vs raw uncentered (`raw`) sign flip on `tree_length` and `forman_w1d`:** Under `raw` (no question-centering), `tree_length` correlates **positively** with the Assistant Axis (`OLMo-3 DPO +0.774`, `OLMo-2 DPO +0.629`), whereas under `qcent` it correlates **negatively** (`OLMo-3 DPO -0.743`, `OLMo-2 DPO -0.365`). Interpretation: Assistant-end personas stay closer to the common per-question semantic centroid across topics (smaller `qcent` residual cloud), while exhibiting **larger raw topic-to-topic variation** across the 20 questions (less stylistic mode-collapse than extreme fantasy roles!). Both `tree_length_unit_rms` and `Linear CKA(default)` stay strongly positive under BOTH `qcent` and `raw` (`raw` CKA `ρ = +0.868 / +0.894` in OLMo-3 DPO/Inst, `+0.689 / +0.668` in OLMo-2 DPO/Inst).
  2. **PCA-50 vs Full-4096 on MLE Intrinsic Dimension:** `MLE k=5/10` correlates positively with the Assistant Axis in PCA-50 (`+0.37 to +0.54` in OLMo-3 DPO/Inst; `+0.21 to +0.30` in OLMo-2) and PCA-20, but collapses near zero/negative in unreduced 4096-d (`-0.177` OLMo-3 Inst, `+0.089` OLMo-2 Inst) due to high-dimensional distance concentration with `n=20` points. In contrast, `tree_length`, `tree_length_unit_rms`, `forman_w1d`, `forman_aug`, and `cka_default` all remain strong in full 4096-d.
  3. **`default` percentile:** `default` is NOT an extreme outlier in within-cloud geometry metrics (typically 15th–75th percentile of roles at DPO/Instruct), reinforcing Part B: the geometric gradient is a **manifold-wide property organized along the Assistant Axis**, not a singular anomaly unique to `default`.

---

### Finding 4 (Part D — Lexical AI & Reply Length Confound Check)
- Non-identity extraction questions yield minimal AI self-disclosure (`default`: `10% → 5% → 5%` OLMo-2, `0%` OLMo-3; 275 roles: `0.20% → 0.64% → 0.53%` OLMo-2, `3.44% → 4.40% → 4.78%` OLMo-3).
- Reply length correlates strongly with PC1 at OLMo-2 SFT (`ρ = +0.806`, roles `41.5` vs default `87.0` toks) and weakens after DPO (`ρ = +0.449`, roles `90.7` toks); in OLMo-3 length confound is small across all stages (`ρ = +0.293 → +0.175 → +0.219`, roles `89.7 → 95.3 → 95.5` toks). Thus the dramatic OLMo-3 DPO emergence in Parts A and C cannot be explained by reply length.

- **Private HF Backup (`brend0nc/manifold-persona-experiment-artifacts`):** `experiments/q1_emergence/261203_f2_geom_pos_276` @ rev `9e375031b99153372cf9ab1c507720183064195c`
- **Private HF Raw Modal Backup (`acts_*.npy`, `rows.jsonl`, `results_full.json`, `57` files, `1,597.7 MB`):** `experiments/q1_emergence/261203_f2_geom_pos_276/modal_raw` @ rev `44781312301dad20009d82ef43bd728ae5b8f704`
