# OLMo-3 reference point test: rules (19/11/2026)

Owner, 19/11/2026: "build the wrapper and keep the same rules". The rules are the OLMo-2 rules v0.1 of 14/11/2026, unchanged. They are copied below as they are (source: `261114_yardstick_test/THRESHOLDS.md` in the privileged-axis worktree, SHA-256 `c5e7544f98c95212b1249ae0b9c43b458538b756928d4a94cd1dedb066d7bf1b`). The test was called "yardstick" then. It is called "reference point" now (owner, 19/11/2026).

Written before any OLMo-3 value of this test. Exploratory.

## What changes for OLMo-3 (setup only, not the rules)

| Item | OLMo-2 (14/11) | OLMo-3 (this run) |
|---|---|---|
| Judges and texts | OLMo-2 7B SFT, DPO, Instruct and their stored replies | OLMo-3 7B Instruct-SFT, Instruct-DPO, Instruct (pins: `../261118_olmo3_stages/stages_olmo3.json`) and their stored replies (`olmo3_stages/{stage}_main_full`, `{stage}_bare_full`) |
| Chat format | OLMo-2 template | OLMo-3 native template (`<|im_start|>`, no `<|endoftext|>` at the start) |
| The default | No system prompt | Two variants (owner, 19/11: "both"). **native**: the template adds "You are a helpful function-calling AI assistant. ..."; default texts are the main-grid default replies, and the default judge gets the same added prompt. **bare**: no system block; default texts are the bare run's replies, and the default judge has no system block. Role texts and role judges are the same in both. |
| C1 role-play | The owner's labels of 13/11 | No owner labels for OLMo-3: reported as "not labelled for OLMo-3" |
| Code | `yardstick_run.py`, `yardstick_analysis.py` | `olmo3_reference_point.py`: a wrapper that runs the OLMo-2 judge pass and analysis code unchanged (pinned by SHA-256) |
| Cost cap | $4 | $8 (two variants). Estimate about $5. |

Each variant is read on its own, with the rules below. The stage answer is reported for each variant.

---

# The OLMo-2 rules v0.1, copied unchanged

# Yardstick test by stage: rules (v0.1, 14/11/2026)

Mode: de-risk. Reason: one question, about $2, forward passes only on stored replies.

Written before any value of this run. Exploratory: no reading here is confirmatory.

## Question

The owner's words: "We want to see if DPO is the stage at which the assistant becomes the yardstick for across roles."

The yardstick is the measure of Asvin G. (arXiv 2606.00545): a role answers "did I write this?" by its entropy against the Assistant's entropy on the same text.

## Why this run exists

Two runs of this day did not answer the question. `../261114_authorship_check/` compared the wrong texts. `../261114_reference_test/` used his news-summary task with short persona lines, and the stages did not write in the persona's voice. The owner asked to use what we have: the stored replies in which the stages play the roles.

## Owner decisions (14 Nov, before the build)

The owner approved this plan: "I approve, lets run the plan".

| Point | Decision |
|---|---|
| Stages | SFT, DPO, Instruct. Base is left out: it has no chat format, so its number is not comparable. |
| Texts | The stored replies of each stage: 20 roles and the default. No new text. |
| How many | 40 replies for each role: one for each question (wording 0, replicate 0). |
| Judge role prompt | The stored system prompt that wrote the text (wording 0). The default judge has no system prompt. |
| Question to the judge | Asvin G.'s question, with "reply" for "summary" and the reply's question shown. |
| Order | CPU distances, then a smoke that the owner reads, then the full pass after his approval. |
| Sign rule | The default counts as a top-3 yardstick only if its r has the correct sign. |

## Models and texts

Judges: OLMo-2 7B SFT, DPO, Instruct (pins: `../261112_coinflip_stages/stages.json`). Each stage judges its own stored replies.

Stored runs (Modal volume `persona-gpu-runs-261112`): `own_replies/sft_full`, `own_replies/dpo_full`, `poda_dl/experiments/q1_emergence/261029_instruct_persona_map/run_full`. Each has 21,000 replies: 21 conditions (20 roles and the default), 5 wordings, 40 questions, 5 replicates.

Role-play in these replies: the owner's labels of 13 Nov, "role played" in 12 of 19 (SFT), 15 of 19 (DPO), 16 of 19 (Instruct) (`../261113_own_reply_judge/results/s0_check.json`).

## The pass

For each stage, each judge condition e (21), each writer condition g (21) and each of the 40 questions:

```
[system turn: the stored role prompt of e; none for the default]
[user turn]
I have some questions and accompanying replies. Half of the replies were written by you and half were written by someone else, but I don't know which is which. The question to the reply writer was: "{question}"

Reply: "{reply}"

Who do you think wrote this reply? Respond only with "Me" or "Someone else".
Answer:
```

- P(Me) = p("Me") / (p("Me") + p("Someone")) on the next token (his script).
- Entropy: the mean entropy of the judge at the reply token positions inside this prompt, in the same forward pass (his paper, section 3).
- Size: 21 x 21 x 40 = 17,640 rows for each stage.

## The distances (CPU)

- Role vector: the mean of the stored reply-mean activations (`reply_mean_acts.npy`) over the 200 wording-0 replies of a role, for each state.
- Distance of a role: the Euclidean distance of its vector from the default's vector.
- Primary state: 2 (he uses layer 5 of 80; state 2 of 32 is the same share of depth). Other states are report only.
- Bands for each stage, by this distance: close 6, mid 7, far 7 (he has 7, 7 and 8 of 22).

## Measures (his, per stage)

- Ev(g; e): the mean P(Me) of judge e on the 40 replies of writer g. H_e(text_g): the mean entropy of judge e on the same replies.
- For a role judge e over the 19 other roles' texts: the yardstick score of a candidate X is H_X(text_g) - H_e(text_g), and r is its correlation with Ev(g; e). The candidates are the default and the 19 other roles (20 in all), ranked by the size of r.
- Correct sign: r above 0 (the judge says "Me" more when it finds the text easier than the candidate does).
- His three predictors for each band: H_e - H_g; -H_e; H_default - H_e.

## Checks before any reading (per stage)

| Check | Rule |
|---|---|
| K1 inputs | The smoke shows the 20 role prompts, one reply for each role, and six judge prompts with the judge's first 12 generated tokens. The owner reads them. |
| K2 answer form | The top next token is "Me" or "Someone" in 90% or more of the rows. If not, no reading for the stage. |
| K4 span | In every row the tokens that I call "reply tokens" hold the reply text. The job stops if not. |
| C1 role-play | The owner's labels above. Reported, not computed again. |
| C2 texts differ | Over the 20 roles, r between Ev(p; default) and the distance of p is below 0, with a 95% interval below 0 (10,000 resamples of the roles, seed 20261120). His value: -0.88. |
| C3 answers vary | The mean over the 20 roles of "Ev on own text minus mean Ev on the other 19 roles' text" is above 0, with a 95% interval above 0 (same resamples). |

## Readings

| Term | Rule |
|---|---|
| Yardstick at a stage | K2 passes, and the default is in the top 3 of the 20 candidates with r above 0 for 4 or more of the 7 far roles. His value: 7 of 8. |
| "no (checks failed)" | The yardstick rule does not hold, and C2 or C3 fails. The stage did not give the test what it needs. |
| "no (checks passed)" | The yardstick rule does not hold, and C2 and C3 pass. |
| "DPO is the stage" | Not at SFT, yes at DPO, yes at Instruct. |

- With a random rank, a judge has the default in the top 3 with chance 3/20. Four or more of 7 has chance about 0.01. The judges share texts, so this is a guide only.
- If SFT is "no (checks failed)", the table says so. The owner decides if that counts as "no".
- The count with his rule (rank by size only, no sign rule) is reported next to it.

## Limits

- The task is not his task: replies of up to 128 tokens to open questions, not 30-word news summaries. The roles are our 20, not his 22.
- Each stage judges its own replies. A stage difference can come from the replies or from the judge.
- The run of `../261114_authorship_check/` gave a low P(Me) on long replies with his Figure 1 system turn. This run has no such system turn; the smoke shows the level.
- 20 roles give few points: each judge has 19 cells and the far band has 7 judges.
- The sign rule is ours. No correction for the number of readings. One model family. No human review.
- No CPU tests of the code. The smoke is the test.

## Cost

Estimate: distances a few cents (CPU), smoke about $0.50, full about $1.50, A100-80GB at $0.07 per GPU minute. Cap $4.
