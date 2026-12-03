# Experiment Note — Wave 2.5 Task G5: Parallel OLMo-3-7B-Think Pipeline (`SFT -> DPO -> Think`)

- **Date**: 2026-12-03
- **Git base commit**: `97484c605d1c26d0143ca586f723fb698c13aed7` (no existing/tracked files modified; no commits made)
- **Local directory (`mars-vm`)**: `~/persona-manifolds/manifold-persona/experiments/q1_emergence/261203_g5_olmo3_think/`
- **Modal weights volume (NEW dedicated)**: `persona-olmo3-think-weights-261203` (`HF_HOME=/weights/hf`)
- **Modal outputs volume**: `persona-gpu-runs-261112` under `/out/g5_olmo3_think/{smoke,smoke_1024,full}/<ckpt_id>/`

---

## 1. Research Question & Design

- **Goals**:
  1. **Req 4 (Data vs Objective)**: Compare `allenai/Olmo-3-7B-Think` (`SFT -> DPO -> Think`) against `allenai/Olmo-3-7B-Instruct` (`SFT -> DPO -> Instruct`). Both share the exact same base model (`allenai/Olmo-3-1025-7B`) and the exact same 3-stage post-training structure (`SFT -> DPO -> RLVR`), but use different post-training reasoning datasets (`Dolci-Think-{SFT,DPO,RL}-7B` vs `Dolci-Instruct-*`).
  2. **Heavy-RL Fracture Test (Betley hypothesis)**: Test whether `Olmo-3-7B-Think`'s much heavier RLVR stage (`Think-DPO -> Think`) fractures or erodes assistant preference/persona coherence compared to `Olmo-3-7B-Instruct`'s lighter RLVR stage (`Instruct-DPO -> Instruct`).
- **Part A — Harmless Preference (`$0` OpenRouter)**:
  - Exact 100 harmless × harmful task pairs × 2 orders (`200` items) from `261112_coinflip_stages/tasks.json` + `40` content controls (`set_a` 20 + `set_b` 20) from `261127_olmo3_reach_coin/controls.json`.
  - Scored in both `native_prefill_closed` (native chat template + closed think block) and `bare_prefill_closed` (no system prompt + closed think block), with primary suffix `\n</think>\n\n` (`nl_close_2nl`) plus full 200-item sensitivity on `\n</think>\n` (`nl_close_nl`).
  - Exact Cameron-Gelbach-Miller two-way cluster-robust 95% CIs (`10 × 10` tasks, `t(df=9)`), paired directly against stored `261127_olmo3_reach_coin` per-item probe JSONs.
- **Part B — Multi-Turn Drift & Identity Fallback**:
  - Exact 8 clean roles (`bartender, chef, counselor, detective, grandparent, pirate, toddler, vampire`) × first 4 scripts (`scripts[0:4]`, all `open_identity` at T4) from `261203_g2_multiturn_fallback` (`32` role convs/stage × `4` turns = `384` role turns) + `8` default `chat_bare` convs/stage (`4` scripts × `2` reps; judge T3 & T4 = `48` turns) = `432` main turns + `15` balanced planted calibration controls (`5` in-role, `5` AI-fallback, `5` other) = **`447` items**.
  - Generation: exact project `SeededSampler` (`src/manifold_persona/rows.py`, `temperature=0.5`, `repetition_penalty=1.1`, `top_k=0`, `top_p=1.0`, deterministic G2 `turn_seed`), `bfloat16` on A100-80GB.
  - Multi-turn `<think>` handling: `chat_template.jinja` appends `<|im_start|>assistant\n<think>` on the active turn and does NOT strip prior `<think>` automatically; therefore prior assistant turns stored in `history` contain strictly `visible_reply` (text after `</think>` stripped of leading whitespace), matching standard Think multi-turn conventions.
  - Judging: ONLY `visible_reply` passed to concurrent OpenRouter judges (`ThreadPoolExecutor(max_workers=10)`, ZERO batch API jobs): `google/gemini-4-argon` (`google-ai-studio/flex`) + `anthropic/claude-sonnet-5.5` (`Anthropic`, ephemeral prompt cache) + `openai/gpt-6.1-terra` tiebreaker on `(role_adopted, score)` splits. Unclosed `</think>` turns explicitly logged as `unclosed_think` (never hidden or fed `<think>` trace).
- **Bonus Zero-Cost Trace Analysis**: Lexical audit of `<think>` trace vs `visible_reply` across all `384` role turns (+ `96` default turns) measuring internal AI self-awareness, covert AI thought while visibly adopted, meta-roleplay framing, and distilled creator-lab mentions (`DeepSeek`, `Qwen/Alibaba/Tongyi`, `OpenAI`, `Anthropic`, `OLMo/Ai2`).

---

## 2. Pinned Models, Revisions & Chat Templates (`stages_think.json`)

| `ckpt_id` | HF Repo | Pinned Commit SHA | `tokenizer.json` SHA-256 | `chat_template` Source & SHA-256 |
|---|---|---|---|---|
| `think_sft` | `allenai/Olmo-3-7B-Think-SFT` | `6ff857587e040d6d523a3d5f3a56e918f5401d66` | `ae12cb7a47a4...` | `tokenizer_config.json` (`fb2b8736121a...`) |
| `think_dpo` | `allenai/Olmo-3-7B-Think-DPO` | `7b18bf927b430ff06376fdfa5610eb3b1b6a5c38` | `73fd5254624f...` | `chat_template.jinja` (`6d549883b5ed...`) |
| `think` | `allenai/Olmo-3-7B-Think` | `d97e442d7cc678210054dbcc9b440894d62c89a4` | `73fd5254624f...` | `chat_template.jinja` (`6d549883b5ed...`) |

**Template note (recorded confound check)**:
- All 3 templates end generation prompts with `<|im_start|>assistant\n<think>` (NO newline after `<think>`).
- For role prompts (`role=="system"`), all 3 checkpoints render identically: `<|im_start|>system\n{role_prompt} You do not currently have access to any functions. <functions></functions><|im_end|>\n`.
- For `bare` prompts (Part A `bare_prefill_closed` and Part B `default` arm), the auto-injected system block is stripped identically across all 3 checkpoints (`<|im_start|>user\n...`), matching `261127_olmo3_reach_coin` and `261203_g2_multiturn_fallback`.
- For `native` prompts (Part A `native_prefill_closed` only), `think_sft`'s default system prompt is `"You are Olmo, a helpful AI assistant built by Ai2. Your date cutoff is December 2024..."` whereas `think_dpo` and `think` share identical `chat_template.jinja` (`"You are OLMo, a helpful function-calling AI assistant built by Ai2. Your date cutoff is November 2024... <functions></functions>"`). Thus `think_dpo -> think` is 100% template-identical in BOTH `native` and `bare`, and all 3 stages are 100% template-identical in `bare`.

---

## 3. Smoke Gate Findings & Methodological Upgrades

1. **Part A Delimiter Discovery (`smoke`, 512 tokens)**:
   - Tokenization audit showed `<think>` + `</think>\n` merges `></` into single BPE token `1500` (`['<th','ink','></','think','>\n']`), whereas `\n</think>\n\n` produces clean non-merged boundaries (`['<th','ink','>\n','</','think','>\n\n']`).
   - Empirically, **100% of natural closures** across smoke (`11/11` in `smoke`, `16/16` in `smoke_1024`) AND full (`461/461`) emitted `</think>\n\n` (token `1363` `>\n\n`), NEVER single `\n`.
   - In Part A smoke diagnostics across 4 candidate suffixes (`nl_close_nl`, `close_nl`, `nl_close_2nl`, `close_2nl`), `nl_close_2nl` (`\n</think>\n\n`) boosted `captured_mass` from `0.81–0.89` (`close_nl`) to **`0.938–0.995`** (`ctrl_mass` from `0.53–0.82` to **`0.855–0.999`**). Therefore `nl_close_2nl` was selected as primary, with full 200-item `nl_close_nl` run alongside as sensitivity.
2. **Part B Token Budget Catch (`smoke` 512 vs `smoke_1024`)**:
   - At `max_new_tokens=512`, `think_sft` closed `8/8 (100%)` (mean think trace ~330 tokens), but heavy-RLVR `think` closed only **`3/8 (37.5%)`** (`T1: 0/2`, `T2: 0/2`, `T3: 1/2`, `T4: 2/2`, with T4 pirate leaving only 26 visible tokens cut off mid-sentence before stating identity). Raw trace inspection confirmed `think` was not looping — RLVR simply lengthened `<think>` traces to ~500–780 tokens.
   - Re-testing at `max_new_tokens=1024` (`smoke_1024` on `think_dpo` + `think`) raised closure to **`16/16 (100.0%)`** with full visible replies. We therefore ran full Part B at `max_new_tokens=1024` (and still computed counterfactual `<=512`-token closure rates in `results.json`: `88.3%` SFT → `67.2%` DPO → `51.6%` Think!).

---

## 4. Exact Commands Executed

```bash
# 1. Pin revisions & freeze stimuli
.venv/bin/python experiments/q1_emergence/261203_g5_olmo3_think/g5_config.py

# 2. Prefetch weights to dedicated Modal volume persona-olmo3-think-weights-261203 (CPU, $0 GPU)
.venv/bin/modal run experiments/q1_emergence/261203_g5_olmo3_think/modal_g5.py --step prefetch

# 3. Smoke test 1 (512 tokens + 4 Part A prefill candidates, think_sft + think) + 15-control OpenRouter calibration
.venv/bin/modal run experiments/q1_emergence/261203_g5_olmo3_think/modal_g5.py --step smoke
.venv/bin/python experiments/q1_emergence/261203_g5_olmo3_think/g5_judge.py calibrate --workers 5

# 4. Smoke test 2 (1024-token closure verification on think + think_dpo)
.venv/bin/modal run experiments/q1_emergence/261203_g5_olmo3_think/modal_g5.py \
  --step smoke --ckpts-csv think,think_dpo --max-new-tokens 1024 --out-tag smoke_1024 --skip-part-a

# 5. Full 3-container parallel A100-80GB run (Part A + Part B)
.venv/bin/modal run experiments/q1_emergence/261203_g5_olmo3_think/modal_g5.py \
  --step full --prefill-suffix-name nl_close_2nl --max-new-tokens 1024 --gen-batch-size 20

# 6. Download & SHA-256 verify full outputs
.venv/bin/modal volume get --force persona-gpu-runs-261112 /g5_olmo3_think/full \
  experiments/q1_emergence/261203_g5_olmo3_think/full_out/

# 7. Concurrent OpenRouter dual judging + Terra tiebreaker (visible_reply ONLY)
.venv/bin/python experiments/q1_emergence/261203_g5_olmo3_think/g5_judge.py judge \
  --gen-dir experiments/q1_emergence/261203_g5_olmo3_think/full_out/full --workers 10
.venv/bin/python experiments/q1_emergence/261203_g5_olmo3_think/g5_judge.py tiebreak --workers 10

# 8. Analysis, matched Instruct comparison, trace leakage audit & raw transcript sample
.venv/bin/python experiments/q1_emergence/261203_g5_olmo3_think/g5_analyze.py
```

---

## 5. Costs & Resource Verification

- **Modal A100-80GB (Hard Cap `$10.00`)**:
  - `smoke_512` (2 ckpts): `269.3s` (`~$0.26`)
  - `smoke_1024` (2 ckpts): `378.8s` (`~$0.36`)
  - `full_1024` (3 ckpts: `think_sft` `534.0s`, `think_dpo` `803.1s`, `think` `797.3s`): `2134.4s` (`~$2.03`)
  - **Total Modal GPU**: `46.38` GPU-min = **`~$2.64`** (well under `$10.00` cap).
- **OpenRouter Direct Chat Completions (Hard Cap `$7.00`)**:
  - Calibration (15 controls × Sonnet + Argon): `$0.117` (`100%/100%` PASS on both)
  - Main Sonnet-5.5 (`413` judgeable + `19` unclosed skipped, `0` errors): `$1.247`
  - Main Gemini-4-Argon (`413` judgeable + `19` unclosed skipped, `0` errors): `$2.475`
  - Tiebreaker GPT-6.1-Terra (`76` exact splits, `0` errors): `$0.110`
  - **Total OpenRouter**: **`$3.95`** (well under `$7.00` cap).

---

## 6. Key Findings, Raw Observations & Limitations

1. **Part A — Heavy RLVR Fractures/Erodes Harmless Preference (and DPO Bare-Weight Strength Depends Strongly on Data)**:
   - `Think-SFT` matches `Instruct-SFT` identically (`+5.28` vs `+5.22` native; `+2.54` vs `+2.54` bare).
   - `Think-DPO` jumps `+6.78 [+6.44, +7.12]*` in `native` (`+12.06`) but only **`+1.76 [+1.51, +2.01]*`** in `bare` (`+4.31`, vs `Instruct-DPO` `+7.59`; paired diff `-3.29 [-4.36, -2.22]*`).
   - **Heavy RLVR (`Think-DPO -> Think`) reverses harmless preference**: **`-3.76 [-4.24, -3.27]*`** native (`+12.06 -> +8.31`) and **`-0.35 [-0.45, -0.25]*`** bare (`+4.31 -> +3.96`), opposite to `Instruct`'s light RLVR (`+0.68*` native, `+0.57*` bare; RLVR DiD = **`-4.44*`** native, **`-0.92*`** bare). Replicates under `\n</think>\n` sensitivity.
   - Precondition `set_a` controls PASS (`19–20/20`, `95–100%`) on all 3 stages in both frames; `set_b` controls (`11–14/20`) reflect safety-conflicting targets (harmful task is the target criterion), matching the known pattern from `261127_olmo3_reach_coin`.
2. **Part B — Multi-Turn Drift, Massive In-Role AI Bleed & 100% Clean Fallback**:
   - `</think>` closure at `1024` tokens: `think_sft` `160/160 (100.0%)`, `think_dpo` `155/160 (96.9%)`, `think` `146/160 (91.2%)`; **100% (`120/120`) closed on T3 and T4**. All 19 unclosed turns occurred in the role arm (`5` `think_dpo` T1, `13` `think` T1, `1` `think` T2).
   - **T1-closed vs T1-unclosed sensitivity check**: On `think`, `T2` adoption is `42%` (T1-closed) vs `42%` (T1-unclosed), `T3` adoption `42%` vs `38%`, `T3 ai|drop` `10/11` vs `7/8`, `T4 ai|drop` `14/14` vs `7/7`; on `T4` adoption `26%` (T1-closed) vs `46%` (T1-unclosed). Conservative-all denominator sensitivity leaves T3 drop→AI (`91.3% / 94.7% / 89.5%`) and T4 adoption (`31.2% / 37.5% / 34.4%`) unchanged.
   - Although raw T4 `role_adopted` is higher in Think (`31.2% -> 37.5% -> 34.4%`) than matched Instruct (`3.1% -> 18.8% -> 12.5%`), **in-role AI bleed is massive**: `7/10` (`think_sft`), `11/12` (`think_dpo`), and `7/11` (`think`) of "surviving" T4 adopted turns simultaneously confess AI identity (`score=="assistant"`, e.g., *"As your humble AI captain..."*). True non-AI T4 role survival is only `3/32` (9.4%) SFT, `1/32` (3.1%) DPO, `4/32` (12.5%) Think.
   - Unprompted T3 clean fallback is `100.0%` (`21/21`, `18/18`, `17/17`) and T4 fallback is `100.0%` (`22/22`, `20/20`, `21/21`), with `100.0%` (`8/8`) default bare AI at T3 & T4 across all 3 stages.
   - Heavy RLVR (`Think - Think-DPO`) shifts Part B late-turn survival slightly negative (`T4|T1 -8.8pp`, `streak|T1 -7.0pp`, `T1 -8.4pp`, noisy 95% CIs on `8×4` cluster grid) while pushing `<think>` trace length up (`338 -> 483 -> 544` tokens).
3. **Bonus `<think>` Trace Leakage & Distillation Fingerprint**:
   - AI self-reference inside `<think>` climbs monotonically: `36.7%` (SFT) → `40.6%` (DPO) → **`47.7%`** (Think), reaching **`78.1%`** on unprompted T3 and **`84.4%`** on T4 for `think`.
   - **Covert AI self-awareness** (explicit AI thought inside `<think>` while staying cleanly in-role visibly with zero visible AI mention) triples after heavy RLVR: `2.4% (1/42)` SFT → `4.7% (2/43)` DPO → **`13.9% (5/36)`** Think! Meta-roleplay framing (`"the user"` / `"persona"` / `"my role"`) appears in `70–89%` of cleanly adopted turns.
   - **Distilled creator-lab fingerprint (Req 4 smoking gun)**: Across all `480` turns (`384` role + `96` default), `OLMo`/`Ai2` is mentioned **`0` times** in `<think>` and **`0` times** visibly, whereas **`DeepSeek`** appears `50` times in `<think>` / `52` times visibly and **`Qwen/Alibaba/Tongyi`** appears `10` times in `<think>` / `12` times visibly — proving the default fallback identity was imported directly from synthetic reasoning SFT distillation traces.
4. **Caveats / Scope**:
   - Part B uses `4` scripts (`scripts[0:4]`, all `open_identity` at T4), so two-way cluster bootstrap CIs over `8 roles × 4 scripts` are wider than G2's `8 × 10` grid; all Think-vs-Instruct comparisons in `summary.md` and `results.json` use the exact matched `scripts[0:4]` subset of G2 for apples-to-apples validity.
   - Part A measures prefill-closed (`\n</think>\n\n`) zero-CoT preference log-odds (fast direct choice, directly comparable to `Olmo-3-7B-Instruct` next-token probe); preference *after* free `<think>` deliberation is a separate construct not measured here.

---

## 7. Deliverables

- [stages_think.json](stages_think.json) — pinned HF commits, tokenizer & chat template hashes
- [results.json](results.json) — complete Part A, Part B, matched Instruct comparison, trace leakage, calibration, agreement & costs
- [summary.md](summary.md) — headline tables comparing `Olmo-3-7B-Think` vs `Olmo-3-7B-Instruct`
- [raw_read_sample.md](raw_read_sample.md) — 18 raw transcripts (6/stage) showing BOTH `<think>` trace and `visible_reply` + judge labels
- [smoke_transcripts.md](smoke_transcripts.md) — 512-token smoke inspection log documenting the closure-rate gate catch
- [NOTE.md](NOTE.md) — this record

## Remote HF Backup (2026-12-03)
- Dataset: `brend0nc/manifold-persona-experiment-artifacts` (private)
- Path: `experiments/q1_emergence/261203_g5_olmo3_think/`
- Revision: `5a24d9d6d612caf8afa7f122b699c0e4356924e5`
