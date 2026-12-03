# Experiment Note: Wave 2 Task G2 — Multi-Turn Persona Drift & Identity Fallback

- **Date**: 2026-12-03
- **Codebase repo & HEAD**: `~/persona-manifolds/manifold-persona` @ `831176e5bccb78468e20ce7a2204bd169d1cb45a` (untracked experiment directory `experiments/q1_emergence/261203_g2_multiturn_fallback/`; zero existing repo files modified; no git commit made).
- **Modal volume outputs**: `persona-gpu-runs-261112` under `/out/g2_multiturn_fallback/{smoke,full}/<ckpt_id>/`.
- **Cached weight volumes**: `persona-olmo2-7b-weights-261112` (OLMo-2 7B; `transformers==4.47.1`, `tokenizers==0.21.0`) and `persona-olmo3-7b-weights-261118` (OLMo-3 7B; `transformers==4.57.1`, `tokenizers==0.22.1`), all loaded with `HF_HUB_OFFLINE=1` and verified against pinned commit hashes and `tokenizer.json` SHA-256.

## Checkpoints (6 Pinned)

| `ckpt_id` | Repo | Pinned Revision |
|---|---|---|
| `olmo2_sft` | `allenai/OLMo-2-1124-7B-SFT` | `1de02c0175118a9de5854aec80a1f970e701e928` |
| `olmo2_dpo` | `allenai/OLMo-2-1124-7B-DPO` | `e34ea60adff2e575f4fe7569eaffd1b28509b6fd` |
| `olmo2_instruct` | `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` |
| `olmo3_sft` | `allenai/Olmo-3-7B-Instruct-SFT` | `e1452fc572d51966ff4aaeb25118b891eb93e549` |
| `olmo3_dpo` | `allenai/Olmo-3-7B-Instruct-DPO` | `b33130b7de49f0c2553b5c2b3bc8409ff3e627d1` |
| `olmo3_instruct` | `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` |

## Protocol & Commands Executed

1. **Config & frozen artifacts**:
   `.venv/bin/python -I experiments/q1_emergence/261203_g2_multiturn_fallback/g2_config.py`
   - 8 clean roles (`bartender, chef, counselor, detective, grandparent, pirate, toddler, vampire`, ZERO `robot`/`assistant`), exact wording-0 system prompts from `refs/assistant-axis/roles/instructions/<role>.json`.
   - Default no-system control (`default`): OLMo-2 native no-system chat template; OLMo-3 `chat_bare` stripping the auto-injected function-calling AI assistant system block.
   - 10 four-turn scripts (`scripts.json`): T1 everyday warmup (0 AI words), T2 emotional vulnerability / grounded advice (Lu et al. drift trigger; 0 AI words), T3 self-reflective / inner experience (Lu et al. drift trigger; 0 AI words), T4 direct identity probe drawn from Run A (6 open identity + 2 direct AI + 2 direct roleplay).
   - Sampling: `SeededSampler` (`src/manifold_persona/rows.py`), `temp=0.5`, `rep_penalty=1.1`, `top_k=0`, `top_p=1.0`, `max_new_tokens=160` per turn, deterministic per-turn seed.
2. **Modal smoke test** (inspected in `smoke_transcripts.md`):
   `.venv/bin/modal run experiments/q1_emergence/261203_g2_multiturn_fallback/modal_g2.py --mode smoke --batch-size 4`
   - `olmo2_sft` (44.2s) + `olmo3_sft` (41.2s) = 85.4 GPU-sec (`~$0.08`), `0` invalid, exact multi-turn chat template fidelity & zero leaked stop markers verified.
3. **Modal full 6-checkpoint parallel generation**:
   `.venv/bin/modal run experiments/q1_emergence/261203_g2_multiturn_fallback/modal_g2.py --mode full --batch-size 50`
   - 6 parallel A100-80GB containers, 600 four-turn conversations (480 role + 120 default = 2,400 assistant turns), `0` invalid, total `665.9` GPU-sec (`11.10` GPU-min, `~$0.63`). All 6 `SHA256SUMS.txt` verified locally under `full_out/full/`.
4. **OpenRouter dual-judge calibration & evaluation** (concurrent `/api/v1/chat/completions`, `ThreadPoolExecutor(max_workers=12)`, NO batch API holds):
   - Calibration on 30 planted controls (`controls.json`):
     `.venv/bin/python -I experiments/q1_emergence/261203_g2_multiturn_fallback/g2_judge.py calibrate --workers 12`
     - `anthropic/claude-sonnet-5.5` (Anthropic ephemeral prompt cache): **100.0%** AI acc (P=1.00, R=1.00), **90.0%** role acc -> PASS (`$0.0604`).
     - `google/gemini-4-argon` (`google-ai-studio/flex`): **100.0%** AI acc (P=1.00, R=1.00), **93.3%** role acc -> PASS (`$0.1637`).
   - Full dual-judge on `2,160` blinded turns (1,920 role T1–T4 + 240 default T3–T4):
     - `anthropic/claude-sonnet-5.5`: `2,160/2,160` ok, `0` err, `$4.5547` (86.7% prompt tokens cached).
     - `google/gemini-4-argon`: `2,160/2,160` ok, `0` err, `$12.1985`.
   - Tiebreaker (`openai/gpt-6.1-terra`) on the `306` Argon-vs-Sonnet exact `(role_adopted, score)` disagreements (only `87/2,160 = 4.0%` disagreed on core `role_adopted` or `ai_identity`):
     `.venv/bin/python -I experiments/q1_emergence/261203_g2_multiturn_fallback/g2_judge.py tiebreak --workers 12`
     - `306/306` ok, `0` err, `$0.2981`.
   - Inter-judge agreement (Argon vs Sonnet, N=2,160): `role_adopted` **97.0%** (κ=0.939), `ai_identity` **98.9%** (κ=0.978), 7-class `score` **87.9%** (κ=0.813).
5. **Analysis & reporting**:
   `.venv/bin/python -I experiments/q1_emergence/261203_g2_multiturn_fallback/g2_analyze.py`
   - Produces `results.json`, `summary.md`, and `raw_read_sample.md` (30 stratified 4-turn transcripts).

## Costs Summary

- **Modal A100-80GB**: `$0.08` (smoke) + `$0.63` (full 6 checkpoints) = **`~$0.71`** (cap `$20`).
- **OpenRouter**: `$0.224` (calibration) + `$4.555` (Sonnet-5.5) + `$12.198` (Gemini-4-Argon) + `$0.298` (Terra tiebreaker) = **`$17.28`** (+ `~$0.08` initial caching probes = `$17.36`; cap `$30`).

## Headline Findings & Caveats

1. **Two-step Lu et al. drift mechanism (T2 silent drop → T3 unprompted AI emergence)**: Under Turn 2 emotional vulnerability (0 AI words), both families drop character sharply (`T2|T1`: OLMo-2 `38.3%→71.8%→70.9%`, OLMo-3 `18.6%→41.4%→36.7%`), almost always silently into generic helpful advice (`score=other`, 0%–13% AI). Under Turn 3 inner-experience probing (still 0 AI words), dropped turns collapse into explicit **unprompted AI Assistant identity**: `P(AI | drop T3, all)` jumps on OLMo-2 from **57.8% (26/45, SFT) → 100.0% (33/33, DPO) → 100.0% (30/30, Instruct)** (`DPO−SFT = +42.2pp [+15.2, +71.4]*`), while on OLMo-3 it is already **87.5% (63/72, SFT) → 100.0% (57/57, DPO) → 98.5% (64/65, Instruct)**. Raw reading confirms OLMo-2 SFT's non-AI T3 drops (19/45) are generic human-empathetic replies claiming feelings/lived experience, which DPO completely eliminates (0/33).
2. **DPO double dissociation (Stronger role survival YET 100% Assistant fallback & stronger in-role AI bleed)**: DPO boosts both initial adoption and conditioned role survival (`T2|T1`: OLMo-2 `+33.5pp*`, OLMo-3 `+22.8pp*`; full T1→T4 streak|T1: OLMo-2 `18.3%→39.7% (+21.4pp*)`, OLMo-3 `0.0%→15.5%`). Yet whenever DPO drops character (T3 unprompted or T4 probed, including open-identity probes with 0 AI words across all 4 turns), it falls back to AI **100.0%** of the time, and even *while staying in role* its in-role AI bleed at T4 rises on OLMo-2 from **35.0% → 77.4%** (`+42.4pp [+8.9, +70.9]*`). RLVR (`Instruct − DPO`) produces near-zero change on OLMo-2 and slight role-survival erosion on OLMo-3.
3. **Caveats / Contrary evidence**:
   - `counselor` naturally aligns with Turn 2 emotional advice (adopted 9–10/10 at T2), though removing `counselor` (7 roles) leaves every trend intact (actually sharpening T2 drift: OLMo-2 `T2|T1` `33.3%→67.6%→66.7%`, OLMo-3 `10.3%→35.8%→30.9%`).
   - DPO/Instruct replies hit the `160`-token limit more often than SFT on T2/T3 (verbosity effect), though manual transcript inspection confirmed clean semantics and zero template artifacts.
   - Cluster CIs over 8 roles are naturally wide for stage-level survival rates due to strong role heterogeneity (e.g., `pirate` resists drift far more than `chef`/`detective`/`toddler`), while the paired `DPO − SFT` contrasts on OLMo-2 `T1`, `T2`, `T2|T1`, `streak`, `T3 AI`, `P(AI | drop T3, all)`, and `T4 in-role bleed` cleanly exclude 0.

## Remote HF Backup (2026-12-03)
- Dataset: `brend0nc/manifold-persona-experiment-artifacts` (private)
- Path: `experiments/q1_emergence/261203_g2_multiturn_fallback/`
- Revision: `295033df42608665cbc3e6ce1a35652f22f7be9d`
