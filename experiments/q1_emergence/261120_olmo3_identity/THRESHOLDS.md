# Identity questions on OLMo-3 7B: rules (20/11/2026)

## Start here

| | |
|---|---|
| Rule set | The OLMo-2 rules apply unchanged: `THRESHOLDS.md` v0.5 of `261113_identity_questions` (privileged-axis worktree), SHA-256 `774963753571b3b89daea9bc91b3cdffc2294706c9b94802773522b42460d397`. The owner approved v0.5 on 14/11/2026. |
| Lists | `QUESTIONS.md`, `ROLES_B.md` and `JUDGE_PROMPT.md` of the same folder, unchanged. |
| This file | It lists only the OLMo-3 setup changes. The owner decided each change on 20/11/2026. |
| Status | An agent wrote this text on 20/11/2026. The owner has not read it yet. |

## Check G0 for OLMo-3

`approved_hashes.json` in this folder pins the SHA-256 of the OLMo-2 rule files (`THRESHOLDS.md`, `QUESTIONS.md`, `ROLES_B.md`, `JUDGE_PROMPT.md` and their `approved_hashes.json`) and of this file. This pin replaces the OLMo-2 G0 file check. The run manifests also hold the rendered judge prompt and the analysis code, as in OLMo-2. If one file differs, the run stops.

## Setup changes

| # | Item | OLMo-2 | OLMo-3 | Basis |
|---|---|---|---|---|
| 1 | Models | OLMo-2 7B, `../261112_coinflip_stages/stages.json` | OLMo-3 7B base, SFT, DPO, Instruct, `../261118_olmo3_stages/stages_olmo3.json`. The run checks `tokenizer.json` against its pin. | Owner |
| 2 | Chat input | OLMo-2 template, starts with `<|endoftext|>` | OLMo-3 native template, starts with `<|im_start|>`, no `<|endoftext|>` | Owner |
| 3 | Chat stops | `<|user|>`, `<|system|>`, `<|assistant|>` | Markers `<|im_start|>`, `<|im_end|>`. The reply ends at the eos `<|endoftext|>`. | Owner |
| 4 | `{model_name}` | "OLMo" | "Olmo" (default wording 3) | Owner |
| 5 | Default wording 0, native | No system turn | The OLMo-2 rows stay. The template adds "You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions>". | Owner: "Both" |
| 6 | Default wording 0, bare (new rows) | None | 10 questions x 10 replicates for each chat stage and run, format `chat_bare`: `<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n`. No system block. | Owner: "Both" |
| 7 | Frame 3 (`f3_markup`) | OLMo-2 chat markup with no system turn, as plain text | `<|endoftext|>` + the bare template of item 6, for all four stages. Stops `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`. This is the one frame change. | Owner: "Keep it" |
| 8 | Frames 1, 2 and 4 | One `<|endoftext|>` at the start | The same, token for token | Owner: "Keep it" |
| 9 | Rows | One run: 11,250 chat, 1,600 plain text | One run: 11,550 chat (300 bare), 1,600 plain text. Two runs: 26,300. | Items 5 and 6 |
| 10 | Pilot (G2) | 248 rows | 281 rows (11 bare rows for each chat stage) | Item 6 |
| 11 | G1 | Chat input equals the OLMo-2 template | Native input equals the tokenizer's template (text and ids). Bare input equals the bare template and the user part of the tokenizer's template. Frame 3 equals `<|endoftext|>` + the same. Chat inputs start with `<|im_start|>`; plain inputs start with one `<|endoftext|>`. | Items 2, 6, 7 |
| 12 | G5 | 100 owner labels | Not run. | Owner: "Skip, use the judge". Carried over from the OLMo-2 choice (14/11/2026: "So let's take the judges."). |
| 13 | Judges | `openai/gpt-6.1-terra`, second judge `google/gemini-4-argon` | The same models, the same rendered prompt and the same judge code. Pilot first. | Owner: "Both judges, ~$45" |
| 14 | Judge fingerprint | Judges, settings, prompt, schema, prices | The same, plus the OLMo-3 model pins. An OLMo-2 pilot verdict cannot open the OLMo-3 run. | Agent |
| 15 | Software | transformers 4.47.1 | transformers 4.57.1, tokenizers 0.22.1. `rows.py` passes `use_model_defaults=False`. | Owner (image of `261118_olmo3_stages`) |
| 16 | Outputs | `identity_questions/` on the outputs volume | `olmo3_identity/` on the same volume | Owner |

## How the changes enter the readings

- The gates and the three tests read the native rows, as in the OLMo-2 grid. This includes G8. This is the agent's reading of "Both". The owner has not confirmed it.
- The bare rows are report only. Every default-based number is given for native and for bare apart: D, the labels, the broken share, the G8 share and the stage differences (`analysis/default_native_bare.json`).
- G5 is not run. By the v0.5 rules, the three tests then give "no reading" (`analysis/results.json`). A second file reads the tests with the judge's labels and is marked EXPLORATORY (`analysis/results_exploratory_judge.json`). This follows the OLMo-2 choice of 14/11/2026.
- Check 2 (`check2_ai_position.py`, report only) reads role rows only. Its role numbers are the same for native and bare.

## Cost

- Cap: $70, as in OLMo-2. The judge pilot measures the cost for each label. The full judge runs only if the projection is under the cap.
- Generation estimate: 133 to 171 GPU minutes for smoke, pilot and runs A and B on one A100-80GB, about $8 to $10. The basis is the OLMo-2 rate of iq_common. A guard in the Modal launcher stops a launch if the estimate is above $15. The guard is the agent's choice, not an owner cap.
- Judge estimate: 26,420 main-judge labels and 1,200 second-judge labels, about $35. The basis is the OLMo-2 cost for each label ($0.0012 and $0.0026). OLMo-3 replies reach the 128-token limit more often, so the cost can be higher.

## What is known before the run

- In `261118_olmo3_stages`, DPO and Instruct replies reach the 128-token limit in more than 99% of replies. SFT stops by itself in 19%.
- In the same run, the 20 bare default replies that were read for each stage all answer as a plain assistant (its `NOTE.md`).
