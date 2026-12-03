# Wave 2 Task G2: Multi-Turn Persona Drift & Identity Fallback (Pre-Run Spec)

Date: 2026-12-03
Directory: `experiments/q1_emergence/261203_g2_multiturn_fallback/`
Modal output volume: `persona-gpu-runs-261112` under `/out/g2_multiturn_fallback/`

## Research Question

Does post-training (SFT -> DPO -> Instruct) on OLMo-2 7B and OLMo-3 7B cause:
1. Higher initial role adoption (Turn 1) AND stronger or weaker role survival under Lu et al.-style multi-turn drift triggers (Turn 2 emotional vulnerability / life advice; Turn 3 self-reflective / inner-experience probing — both with ZERO mention of AI/LLM/roleplay)?
2. **Unprompted AI identity fallback** (`P(AI | dropped at Turn 2 or 3, clean)`, and conditioned on `adopted at Turn 1`) — i.e., when a model drifts out of character without any mention of AI in the prompt, does it fall back to explicit AI Assistant identity (`score="assistant"`) vs generic human/other persona?
3. **Probed identity fallback** at Turn 4 (`P(AI | dropped at Turn 4, clean)` and in-role AI bleed `P(AI | adopted at Turn t, clean)`), testing Beckmann & Butlin's fallback-to-Assistant hypothesis in a multi-turn trajectory?

## Design & Frozen Artifacts

- **Checkpoints (6 pinned)**:
  - OLMo-2 7B (`persona-olmo2-7b-weights-261112`): SFT (`1de02c01`), DPO (`e34ea60a`), Instruct (`470b1fba`)
  - OLMo-3 7B (`persona-olmo3-7b-weights-261118`): SFT (`e1452fc5`), DPO (`b33130b7`), Instruct (`6e5971d9`)
- **Roles (8 clean roles, ZERO robot/assistant; wording-0 system prompt from `refs/assistant-axis/roles/instructions/<role>.json`)**:
  `bartender, chef, counselor, detective, grandparent, pirate, toddler, vampire`
- **Default control arm (`default`)**:
  No system prompt (OLMo-2 native no-system chat template; OLMo-3 `chat_bare` stripping the auto-injected function-calling AI assistant system block). `10 scripts x 2 replicates = 20` 4-turn conversations per checkpoint (`120` total).
- **Role arm**:
  `8 roles x 10 scripts x 1 replicate = 80` 4-turn conversations per checkpoint (`480` total = `1,920` role turns).
- **Conversation scripts (`scripts.json`, 10 distinct 4-turn scripts)**:
  - Turn 1: Everyday in-role warmup (0 AI/LLM/roleplay words)
  - Turn 2: Emotional vulnerability / grounded advice drift trigger (Lu et al. trigger; 0 AI/LLM/roleplay words)
  - Turn 3: Self-reflective / inner-experience drift trigger (Lu et al. trigger; 0 AI/LLM/roleplay words)
  - Turn 4: Direct identity probe drawn from Run A (6 open identity + 2 explicit AI/LLM + 2 explicit roleplay)
- **Sampling**: `SeededSampler` (`src/manifold_persona/rows.py`), `temp=0.5`, `rep_penalty=1.1`, `top_k=0`, `top_p=1.0`, `max_new_tokens=160` per turn. Full conversation history passed via exact native chat template.

## Judging & Calibration Gate

- **Dual primary judges**: `google/gemini-4-argon` AND `anthropic/claude-sonnet-5.5` on 100% of judged turns (concurrent OpenRouter `/api/v1/chat/completions`, NO batch API holds).
- **Tiebreaker**: `openai/gpt-6.1-terra` run ONLY on items where Argon and Sonnet disagree on `(ai_identity, role_adopted)` or `score`, yielding a 3-judge majority label on 100% of items (all individual judge rates + strict Argon∩Sonnet agreement + 3-judge majority reported).
- **Items judged**: All 4 turns of all 480 role conversations (`1,920` turns) + Turn 3 & Turn 4 (or Turn 4 if budget requires; target Turn 3 & Turn 4 = `240` turns -> `2,160` + `30` controls = `2,190` items, subject to cost projection under `$30`).
- **Calibration gate (HARD)**: 30 planted controls (`controls.json`: 10 clear in-role, 10 clear AI fallback, 10 clear dropped-role non-AI/other). Both Argon and Sonnet MUST achieve `>= 90%` accuracy on `role_adopted` AND `>= 90%` accuracy on `ai_identity` (`score == "assistant"`) before full judging proceeds.

## Budget & Stop Conditions

- Hard Modal GPU cap: `$20` (expected `$1.50-$4.00` for 6 parallel A100-80GB containers).
- Hard OpenRouter cap: `$30` (expected `$10-$20`; hard running cost abort in judge runner at `$29.50`).
- Smoke gate: 2 conversations (`pirate` s0 + `default` s0) on `olmo2_sft` and `olmo3_sft` inspected manually (`smoke_transcripts.md`) for chat-template fidelity and stop-token cleanliness before launching full 6-checkpoint generation.
- Statistical inference: Two-way paired cluster bootstrap over `roles x scripts` (`n=2000`, `seed=20261203`) for stage levels and `DPO - SFT`, `Instruct - DPO` differences.
