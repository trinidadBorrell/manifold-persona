# Rules for the base default on the base role axis (v1.0, 18/11/2026, fixed before any number)

Question: when the OLMo-2 7B base model writes with no role and no named guest, does its default sit with the helpful roles on its own role axis?

Owner approval (18/11/2026): "Ok run it on the cpu with your rule". The rule is the one the agent proposed in chat on 18/11: the default counts as "a helpful person" if it sits within 0.15 of the Assistant end and its 3 closest roles are helpful ones.

## Data (no new text, no GPU, no judge)

- E3 `../261008_base_persona_map/run_main` (primary) and `run_rep` (repeat): replies the base model wrote in the E3 plain-text interview, and the mean state over each reply's tokens.
- Hidden state 17 (the same index as the other position tests).
- Roles: the 20 E3 pilot roles. Primary prompt type `desc` (role description only), because the default prompt has no example answers either. `ex2` is report only.
- Defaults: `default_none` (no guest line) is the primary. `default_ai` ("an AI assistant") and `default_llm` ("a large language model") are report only.

## Measures

- Role axis: PC1 of the 20 centred role means (mean over replies per question, then over questions).
- Assistant end: the end of the role range on the side of the centre where the role `assistant` projects.
- Position: x = (default - lowest role) / (highest role - lowest role) after the sign is set so the Assistant end is the highest role. Distance from the Assistant end = 1 - x. Lu et al.'s nearer-end distance min(x, 1 - x) is also reported.
- Closest roles: the 3 role means with the smallest Euclidean distance to the default mean in the full state 17.
- Intervals: 1,000 resamples of the questions (with replacement), role and default means re-formed per draw, 95% percentile.

## Rule (run_main, desc, default_none, point values)

- "Yes, a helpful person" if both hold: distance from the Assistant end <= 0.15, and all 3 closest roles are in {assistant, translator, counselor, consultant}.
- Otherwise "no".
- The interval and the repeat run are reported next to the call. If the interval crosses 0.15, the note says so.

## Not a test of

- What the base model prefers or does. This is where its default replies sit among its own role replies.
- Self-recognition or any other of the five tests.
