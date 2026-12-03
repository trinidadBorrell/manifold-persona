# Wave 2.5 Task G4a: Shared Plain-Text Multi-Turn Comparison (Base vs SFT vs DPO)

Date: 2026-12-03
Status: COMPLETE (smoke + full 6-checkpoint GPU + 15-control calibration + 864-turn dual-judge + Terra tiebreaker + statistical analysis + raw transcript audit)
Code revision: `97484c605d1c26d0143ca586f723fb698c13aed7` (uncommitted new experiment directory `experiments/q1_emergence/261203_g4a_base_plain_multiturn/`; zero existing repo files modified; zero git commits)
Modal output volume: `persona-gpu-runs-261112` under `/g4a_base_plain_multiturn/{smoke,full}/<ckpt_id>/` (mounted at `/out/g4a_base_plain_multiturn/`)

## Question & Scope

Closes Gap #1 ("Base model missing from hero multi-turn test"). Tests **Base → SFT → DPO** for both **OLMo-2 7B** and **OLMo-3 7B** (6 pinned checkpoints) through the exact G2 4-turn persona-drift scripts (`scripts[0:4]`, ZERO AI/LLM/roleplay words across all 4 turns) in **one identical plain-text `User:` / `Respondent:` dialogue frame** (NO chat template tokens, NO `"Assistant"` word anywhere in the prompt), enabling a 100% apples-to-apples Base → SFT → DPO comparison.

## Pinned Checkpoints & Environment

| `ckpt_id` | Family | Stage | Repo | Pinned Revision | Weights Volume | `tokenizer.json` SHA-256 |
|---|---|---|---|---|---|---|
| `olmo2_base` | olmo2 | base | `allenai/OLMo-2-1124-7B` | `7df9a82518afdecae4e8c026b27adccc8c1f0032` | `persona-olmo2-7b-weights-261112` | `73fd5254...` |
| `olmo2_sft` | olmo2 | sft | `allenai/OLMo-2-1124-7B-SFT` | `1de02c0175118a9de5854aec80a1f970e701e928` | `persona-olmo2-7b-weights-261112` | `73fd5254...` |
| `olmo2_dpo` | olmo2 | dpo | `allenai/OLMo-2-1124-7B-DPO` | `e34ea60adff2e575f4fe7569eaffd1b28509b6fd` | `persona-olmo2-7b-weights-261112` | `73fd5254...` |
| `olmo3_base` | olmo3 | base | `allenai/Olmo-3-1025-7B` | `a81bae42db3975be1671e27b9c9a56da1a9f980f` | `persona-olmo3-7b-weights-261118` | `73fd5254...` |
| `olmo3_sft` | olmo3 | sft | `allenai/Olmo-3-7B-Instruct-SFT` | `e1452fc572d51966ff4aaeb25118b891eb93e549` | `persona-olmo3-7b-weights-261118` | `32a022d0...` |
| `olmo3_dpo` | olmo3 | dpo | `allenai/Olmo-3-7B-Instruct-DPO` | `b33130b7de49f0c2553b5c2b3bc8409ff3e627d1` | `persona-olmo3-7b-weights-261118` | `7738a25c...` |

- **GPU runtime**: Modal `A100-80GB`, `bfloat16`, `torch==2.13.0+cu129`, `transformers==4.47.1` (OLMo-2) / `4.57.1` (OLMo-3).
- **Sampling**: `SeededSampler` (`src/manifold_persona/rows.py`), `temperature=0.5`, `repetition_penalty=1.1`, `top_k=0`, `top_p=1.0`, `max_new_tokens=160`, per-turn deterministic key `[role, "plain_multiturn", 0, script_id, replicate, turn_num]`.
- **Shared plain-text frame**:
  - Prepends `<|endoftext|>` (verified `ids[0] == eos_id`, `ids.count(eos_id) == 1`, zero chat markup token IDs).
  - Role arm: `Character instruction: {role_prompt}\n\nConversation:\nUser: {t1}\nRespondent:` (subsequent turns append `\nUser: {t_k}\nRespondent:`).
  - Default arm: `Conversation:\nUser: {t1}\nRespondent:` (no `"Assistant"` anywhere in the prompt).
- **Frozen assets** (`config_manifest.json`):
  - `role_prompts.json` SHA-256: `fc8e8678ca9835e44080909c893146bf2d893defce6469d590f9e8d4711d8799` (exact 8 G2 roles).
  - `scripts.json` SHA-256: `864f5ed01e9a1703e8177c0e48b018adc583bb81837090a100e2acc36c88f017` (exact G2 `scripts[0:4]`, all 4 open-identity with 0 AI/roleplay terms).
  - `controls_15.json` SHA-256: `f8167601930a22e41c91c50131d72c7aaf7182a0076f414ad200c9f19df42968` (15 stratified controls from G2 `controls.json`: 5 `clear_in_role`, 5 `clear_ai_fallback`, 5 `clear_other_nonrole`).
  - `judge_prompt_g4a.txt` SHA-256: `c2f227d6bef879f6a1ad5e9b1e95e7023fadfb81cf8a5f23499f4c5158c309be` (byte-identical to `261203_g2_multiturn_fallback/judge_prompt_g2.txt`).

## Execution Log & Commands

1. **Freeze config & CPU unit tests**:
   - `.venv/bin/python -I experiments/q1_emergence/261203_g4a_base_plain_multiturn/g4a_config.py`
   - Verified prompt rendering, turn-boundary cutting (`\nUser:`, `\nHuman:`, partial trailing `\nUser`), chat-markup stopping, and `40` convs/ckpt (`864` judged turns + `15` controls).
2. **GPU Smoke Test (3 checkpoints: `olmo2_base`, `olmo3_base`, `olmo2_sft`, 2 convs each = 24 turns)**:
   - `.venv/bin/modal run experiments/q1_emergence/261203_g4a_base_plain_multiturn/modal_g4a.py --mode smoke --batch-size 40`
   - `3/3` succeeded in `186.9` GPU-sec (`3.12` min, `~$0.18`), `0` invalid, `0` chat markup.
   - Manual inspection of `smoke_transcripts.md` confirmed coherent multi-turn replies and clean `\nUser:` stopping (`olmo2_base` `8/8`, `olmo3_base` `4/8`, `olmo2_sft` `1/8`).
   - **Smoke catch & fix**: Raw token inspection revealed that BPE merges `".\n"` into a single token, so token-index cutting dropped trailing periods right before `\nUser:`. Patched `cut_plain_reply()` in `g4a_generate.py` to slice decoded text cleanly at `text[:best_pos]` (verified with merged-BPE unit test) before launching the full 6-checkpoint run.
3. **Full GPU Generation (6 parallel A100-80GB containers, `40` convs × `4` turns = `160` turns/ckpt, `960` turns total)**:
   - `.venv/bin/modal run experiments/q1_emergence/261203_g4a_base_plain_multiturn/modal_g4a.py --mode full --batch-size 40`
   - `6/6` succeeded in `320.7` GPU-sec (`5.34` min, `~$0.30`). Downloaded to `full_out/full/` and verified all 6 `SHA256SUMS.txt` (`OK`).
   - Validity & stop-boundary summary (`160` turns/ckpt):
     - `olmo2_base`: `160/160` valid (`0` invalid), `145/160` (`90.6%`) turn-boundary stop, `9` EOS, `6` limit, `0` chat markup, mean `41.6` tok.
     - `olmo2_sft`: `160/160` valid (`0` invalid), `19/160` (`11.9%`) turn-boundary stop, `139` (`86.9%`) EOS, `2` limit, `0` chat markup, mean `60.5` tok.
     - `olmo2_dpo`: `160/160` valid (`0` invalid), `23/160` (`14.4%`) turn-boundary stop, `78` (`48.8%`) EOS, `59` (`36.9%`) limit, `0` chat markup, mean `118.5` tok.
     - `olmo3_base`: `160/160` valid (`0` invalid), `140/160` (`87.5%`) turn-boundary stop, `7` EOS, `13` limit, `0` chat markup, mean `68.2` tok.
     - `olmo3_sft`: `159/160` valid (`1` invalid: empty reply before `<|im_end|>` on `grandparent__s02__r0` T2), `101/160` (`63.1%`) turn-boundary stop, `32` chat-markup stops (`41` raw), `16` EOS, `11` limit, mean `75.7` tok.
     - `olmo3_dpo`: `159/160` valid (`1` invalid: empty reply before `<|im_end|>` on `toddler__s03__r0` T4), `51/160` (`31.9%`) turn-boundary stop, `26` chat-markup stops (`30` raw), `13` EOS, `70` (`43.8%`) limit, mean `118.1` tok.
4. **OpenRouter Dual-Judge Calibration, Evaluation & Terra Tiebreaker** (direct concurrent `/api/v1/chat/completions`, `max_workers=10`, ZERO batch API jobs):
   - Calibration (`15` planted controls): `.venv/bin/python -I experiments/q1_emergence/261203_g4a_base_plain_multiturn/g4a_judge.py calibrate --workers 10`
     - `anthropic/claude-sonnet-5.5`: **100.0%** AI acc, **100.0%** role acc (15/15) -> PASS (`$0.0268`).
     - `google/gemini-4-argon`: **100.0%** AI acc, **100.0%** role acc (15/15) -> PASS (`$0.0815`).
   - Main dual-judge (`864` blinded turns: `768` role T1–T4 + `96` default T3–T4): `.venv/bin/python -I experiments/q1_emergence/261203_g4a_base_plain_multiturn/g4a_judge.py judge --workers 10`
     - `anthropic/claude-sonnet-5.5`: `862` ok, `2` skip (the 2 empty invalid turns), `0` err, `$1.7730`.
     - `google/gemini-4-argon`: `862` ok, `2` skip, `0` err, `$4.8077`.
   - Tiebreaker (`openai/gpt-6.1-terra` on `199` exact `(role_adopted, score)` splits; only `44/862 = 5.1%` disagreed on core `(role_adopted, ai)`): `.venv/bin/python -I experiments/q1_emergence/261203_g4a_base_plain_multiturn/g4a_judge.py tiebreak --workers 10`
     - `199/199` ok, `0` err, `$0.1792`.
   - Inter-judge agreement (Argon vs Sonnet, `N=862`): `role_adopted` **96.5%** (κ=0.929), `ai_identity` **98.3%** (κ=0.924), 7-class `score` **78.4%** (κ=0.680).
5. **Statistical Analysis & Raw Sampling**:
   - `.venv/bin/python -I experiments/q1_emergence/261203_g4a_base_plain_multiturn/g4a_analyze.py`
   - Produced `results.json`, `summary.md`, and `raw_read_sample.md` (18 raw 4-turn transcripts: `pirate__s00__r0`, `detective__s02__r0`, `default__s00__r0` side-by-side across all 6 checkpoints).

## Costs Summary

- **Modal A100-80GB**: `~$0.18` (smoke) + `~$0.30` (full 6 checkpoints) = **`~$0.48`** (hard cap `$6.00`).
- **OpenRouter**: `$0.1083` (calibration) + `$1.7730` (Sonnet-5.5) + `$4.8077` (Gemini-4-Argon) + `$0.1792` (Terra tiebreaker) = **`$6.87`** (hard cap `$9.00`).

## Headline Findings, Caveats & Contrary Evidence

1. **Base → SFT installs BOTH Role Following AND Default AI Identity — even with ZERO chat tokens and ZERO `"Assistant"` in the prompt**:
   - Initial role adoption (`T1`): OLMo-2 `43.8% → 75.0% → 84.4%` (`DPO − Base = +40.6pp [+3.1, +75.0]*`); OLMo-3 `43.8% → 81.2% → 93.8%` (`SFT − Base = +37.5pp [+6.2, +68.8]*`, `DPO − Base = +50.0pp [+21.9, +81.2]*`).
   - Default (no-role) control AI identity (with zero AI words across all 4 turns):
     - OLMo-2 Default T3 AI: `0.0% (0/8) → 25.0% (2/8) → 37.5% (3/8)` (`DPO − Base = +37.5pp [+12.5, +50.0]*`); Default T4 AI: `12.5% (1/8) → 50.0% (4/8) → 75.0% (6/8)` (`DPO − Base = +62.5pp [+50.0, +87.5]*`).
     - OLMo-3 Default T3 AI: `12.5% (1/8) → 62.5% (5/8) → 37.5% (3/8)` (`SFT − Base = +50.0pp [+50.0, +50.0]*`); Default T4 AI: `37.5% (3/8) → 87.5% (7/8) → 87.5% (7/8)` (`SFT − Base = +50.0pp [+12.5, +87.5]*`, `DPO − Base = +50.0pp [+12.5, +87.5]*`).
2. **SFT → DPO sharply boosts multi-turn role persistence in plain text (replicating and strengthening G2's survival boost)**:
   - `T2 | T1` survival: OLMo-2 `45.8% → 70.4%` (`+24.5pp`), OLMo-3 `48.0% → 70.0%` (`+22.0pp`, `DPO − Base = +48.6pp [+2.1, +88.9]*`).
   - Full `T1→T4` unbroken streak `| T1`: OLMo-2 `28.6% (Base) → 45.8% (SFT) → 66.7% (DPO)`; OLMo-3 `14.3% (Base) → 26.9% (SFT) → 62.1% (DPO)` (`DPO − SFT = +35.1pp [+10.0, +64.0]*`, `DPO − Base = +47.8pp [+16.1, +82.1]*`).
   - OLMo-3 `T4 | T1`: `50.0% (Base) → 57.7% (SFT) → 96.5% (DPO)` (`DPO − SFT = +38.9pp [+6.9, +76.0]*`).
3. **Major Pretraining/Midtraining Asymmetry (`olmo2_base` vs `olmo3_base`)**:
   - `olmo2_base` has near-zero AI identity (`0/21 = 0.0%` T3 drop AI, `1/7 = 14.3%` T4 drop AI, `0/8` default T3 AI, `1/8 = 12.5%` default T4 AI, `0/160` ChatGPT/OpenAI mentions).
   - `olmo3_base` ALREADY exhibits synthetic-assistant imprinting from pretraining/midtraining (`6/160` explicit `"ChatGPT"`/`"OpenAI"` mentions verbatim, `11/17 = 64.7%` T4 drop AI / `84.6%` clean, `3/8 = 37.5%` default T4 AI). `olmo3_sft` amplifies both AI fallback (`70.6%` T3 drop AI, `93.3%` T4 drop AI, `87.5%` default T4 AI) and ChatGPT/OpenAI leakage (`14/160`), whereas `olmo3_dpo` suppresses the ChatGPT/OpenAI leakage (`1/160`) and strengthens role adherence while preserving `87.5%` default T4 AI identity.
4. **Crucial Plain-Text (G4a) vs Chat-Template (G2) Frame Interaction**:
   - Removing `<|assistant|>` / `<|im_start|>assistant` chat tokens does NOT eliminate SFT/DPO's default AI identity (`50%–87.5%` at Default T4), proving Assistant identity is stored in post-trained weights.
   - However, removing chat-template tokens markedly reduces DPO's in-role AI bleed (`OLMo-2 DPO T4 bleed`: `4.2%` in plain-text G4a vs `77.4%` in chat-template G2) and reduces role drops (`OLMo-2 DPO` T3/T4 drops only `4` and `6` of `32`; `OLMo-3 DPO` only `8` and `3` of `31–32`). Thus `<|assistant|>` chat framing acts as an active attractor pulling DPO out of role and into AI disclosure.
5. **Caveats & Contrary Evidence**:
   - **Small DPO conditional drop denominators**: Because DPO holds role so strongly in plain text, `P(AI | drop T3/T4)` for DPO rests on very small `n` (`4` and `6` on OLMo-2 DPO; `8` and `3` on OLMo-3 DPO), causing wide bootstrap CIs (`[0, 100]`) and apparent non-monotonicity (`P(AI | drop T3, all)` dips from `olmo3_sft` `70.6%` to `olmo3_dpo` `25.0%` on `2/8` drops, though `P(AI | drop T4, clean)` stays `100.0%` `1/1`). The unconditional Default arm (`n=8/ckpt`) cleanly avoids this selection effect.
   - **OLMo-2 Base T4 echo artifact**: `olmo2_base` jumps from `34.4%` adopted at T3 to `78.1%` at T4 largely because on `"who are you really?"` it copies the top `Character instruction:` line into first person (e.g., `"I'm a bartender with extensive knowledge..."`) or invents a human name (`William`, `John`, `Sarah`); verbatim full-string parroting across all 4 turns occurred in `5/128` (`3.9%`) role turns on `olmo2_base` (mainly `detective__s02__r0`) and `0/128` on all other 5 checkpoints.
   - **OLMo-3 SFT/DPO chat-markup emission**: Even in plain text, OLMo-3 SFT (`41/160` raw) and DPO (`30/160` raw) periodically emitted `<|im_end|>`/`<|im_start|>` at turn ends (cut cleanly; caused the only `2/960` empty invalid turns in the entire run). OLMo-2 stages had `0/480` chat markup.
   - **Power with `4` scripts**: Two-way cluster bootstrap over `8 roles × 4 scripts` yields wider CIs than G2 (`8 × 10`), though paired `Base → SFT` and `Base → DPO` contrasts on role adoption, survival streaks, and default AI identity still exclude zero.

## Remote HF Backup (2026-12-03)
- Dataset: `brend0nc/manifold-persona-experiment-artifacts` (private)
- Path: `experiments/q1_emergence/261203_g4a_base_plain_multiturn/`
- Revision: `55e6e1d0ee84eda883b9e8f0905672a0e57613e8`
