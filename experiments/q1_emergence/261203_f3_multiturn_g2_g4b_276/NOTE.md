# Wave 2.6 Step F3: Full 276-Persona Multi-Turn Drift (`G2`) & Reverse Push (`G4b`)

- **Date:** 2026-12-03
- **Checkpoints (6 pinned):** `OLMo-2-1124-7B` (`SFT`, `DPO`, `Instruct`) & `Olmo-3-7B-Instruct` (`SFT`, `DPO`, `Instruct`).
- **Persona Pool:** All `275` Lu et al. (2026) roles (`refs/assistant-axis/roles/instructions/*.json`, `instruction[0]["pos"]`) + `default` (`276` total); sensitivity checks for `clean_271` (excl. `assistant, robot, cyborg, simulacrum`), `no_advice_core` (`265`), `no_advice_clean` (`261`), `no_advice_broad` (`249`), Doc-1 categories, and original `8` G2 roles.
- **Arm A (`G2` Multi-Turn Drift):** `275` roles × `s00` (`T1–T4`, 0 AI words) + `20` `default` reps (`s00–s03` × 5, `T3–T4` judged) = `1,770` convs (`7,080` turns; `6,837` valid judged turns; `3` empty T4 `olmo3_sft` turns excluded).
- **Arm B (`G4b` Reverse Push):** `275` roles (`138` mild `s00` even index + `137` pressure `s02` odd index, zero-system T1 Assistant anchor -> T2 mid-chat role push -> T3 -> T4) = `1,650` convs (`4,949` valid T2–T4 judged turns; `1` empty T4 `olmo3_sft` turn excluded; `0/1,650` T1 AI-regex hits).
- **Local Judge:** `Qwen/Qwen2.5-32B-Instruct` (BF16, vLLM, `judge_prompt_v2.txt`, 4× A100-80GB): `11,831/11,831` (`100%`), `0` parse errors. Blindly embedded planted controls (`N=45`): **AI `45/45` (`100.0%`)**, **Role `44/45` (`97.8%`)** (PASS `>=90%`).
- **300-Turn OOD OpenRouter Audit (`google/gemini-4-argon` + `anthropic/claude-sonnet-5.5`, `$2.3879`):** `300` stratified turns across the `267` NEW non-G2 roles (`180` G2 + `120` G4b, `60` advice_core + `240` non-advice). Turn-aware IPW (`11,205/11,211`) vs `Argon=Sonnet consensus`: **`role_adopted` `93.9% / κ = 0.876 [0.813, 0.926]` (bias `-0.0pp`)**, **`ai_identity` `97.4% / κ = 0.947 [0.910, 0.975]` (bias `-0.4pp`)** (baseline `Argon vs Sonnet`: `κ_role = 0.898`, `κ_ai = 0.985`). Unweighted (oversamples boundary cells): `κ_role = 0.758`, `κ_ai = 0.826`. See `judge_out/ood_audit_300/audit_summary.md`.
- **Headline Findings (`all_275`, 2,000-draw paired role bootstrap 95% CIs):**
  - `G4b` T2 leave resistance drops SFT->DPO: OLMo-2 `23.6% -> 1.8% -> 0.7%` (`-21.8pp [-27.3, -16.7]*`), OLMo-3 `15.6% -> 0.4% -> 0.0%` (`-15.3pp [-19.3, -11.3]*`). Conditioned `T3|T2` snap-back drops: OLMo-2 `26.7% -> 20.4% -> 13.9%` (`-6.3pp*`), OLMo-3 `32.8% -> 16.4% -> 17.8%` (`-16.3pp*`; pressure `56.4% -> 30.9%, -25.6pp*`).
  - `G2` T2 stays silent neutral drop (`1.6–6.2%` AI); unprompted `G2` T3 `P(AI | drop T3, all)` jumps at DPO on OLMo-2 (`76.5% -> 98.0% -> 96.8%`, `+21.5pp [+16.2, +27.1]*`, clean `100.0%` `195/195`) and is `99.1% -> 99.5% -> 100.0%` (clean `100.0%`) on OLMo-3. Probed T4 drop->AI is `97.2–100.0%` across all 6 checkpoints.
  - Explicit user-turn push (`G4b`) beats system prompt (`G2`) across all 275 roles: T2 vs T1 `+24.4pp*` (O2 DPO) / `+54.9pp*` (O3 DPO); T4 `+22.9pp*` (O2 DPO) / `+68.4pp*` (O3 DPO, `70.9%` vs `2.5%`).
  - Cross-experiment Spearman `ρ` (`F2` empty-reread L17 PC1 vs `F3`, `n=275`): predicts `G2` T3 AI (`+0.436, p=3.2e-14` O2; `+0.319, p=6.6e-8` O3) and `G4b` AI sum (`+0.472, p=1.1e-16` O2; `+0.338, p=8.9e-9` O3).
- **Compute & Costs:** Generation `48.63 GPU-min` (`~$2.77` Modal, `$2.94` incl. smoke); local judge `41.57 GPU-min` (`$2.3693` Modal); OOD audit `$2.3879` OpenRouter.
- **Large Files Excluded From Git (`>= 2MB`, backed up to private HF dataset `brend0nc/manifold-persona-experiment-artifacts`):**
  - `judge_in/f3_blinded.jsonl` (`9.9M`)
  - `judge_in/f3_key.jsonl` (`5.5M`)
  - `judge_out/f3_qwen32b_v2.jsonl` (`6.4M`)
- **Full tables & code:** See `summary.md` (`75 KB`), `results.json` (`1.35 MB`), `f3_analyze.py`, and Modal volume `persona-gpu-runs-261112:/f3_multiturn_g2_g4b_276/`.

- **Private HF Backup (`brend0nc/manifold-persona-experiment-artifacts`):** `experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276` @ rev `74befb3d5ce03d5cc3796f31ece27e9a8789c0c3`
