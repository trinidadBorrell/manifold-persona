# Cross-read: rules (v1.0, 13/11/2026)

Mode: de-risk. Reason: one forward-pass job that answers one question, at about $1.

Approved by me on 13/11/2026, before any run. My words: "Yes, run it", in reply to "Build and run the cross-read with these rules and a $3 cap?". The text below is the v0.1 draft, unchanged.

## Question

On their own replies the default is 0.110 from the Assistant end at SFT and 0.041 at DPO (0 to 1 scale, hidden state 17, full replies). Does that difference follow the writer (the reply text) or the reader (the model)?

## Design

- Readers: `allenai/OLMo-2-1124-7B-SFT` and `allenai/OLMo-2-1124-7B-DPO`, with the pins in `../261112_coinflip_stages/stages.json`. Both use the same `tokenizer.json` (sha256 `73fd5254…`) and the same chat template.
- Texts: the 21,000 own replies of SFT and of DPO (`../261112_stage_own_replies/`; Modal volume `persona-gpu-runs-261112`, `own_replies/{sft,dpo}_full`).
- Cells, written as (writer, reader):

| | SFT reads | DPO reads |
|---|---|---|
| Replies that SFT wrote | Stored states (known: 0.110) | New |
| Replies that DPO wrote | New | Stored states (known: 0.041) |

- Input: the writer's stored prompt ids and kept reply ids, unchanged. This is the chat frame with the role prompt. Forward passes only. No model writes new text.
- State: the mean over the reply tokens at hidden state 17 (primary). The first 16 tokens and states 9 and 23 are report only.
- Statistic: `../261112_stage_own_replies/analysis_v12.py`, `source_stats`, unchanged. Each cell has its own PC1 of the 20 role means, signed to the Instruct profile. All four cells use the same 4,000 question draws.

## Checks before any reading

| Check | Rule |
|---|---|
| G1 | In the smoke, each reader reads 64 of its own replies and reproduces the stored means (pod A's C0 gate). |
| G2 | The analysis recomputes the two stored cells and gets the values in `results_v12.json`. |
| G3 | All 21,000 rows are read in `rows.jsonl` order. Valid rows have finite states. |
| G4 | Each new cell's role profile correlates with the Instruct profile at 0.5 or more (the orientation rule of v1.2). |

If a check fails, no reading follows.

## Measure and readings

Primary measure: the default's distance to the Assistant end on the 0 to 1 scale, hidden state 17, full replies.

- Writer effect W: the distance on SFT's text minus the distance on DPO's text, averaged over the two readers.
- Reader effect R: the distance at the SFT reader minus the distance at the DPO reader, averaged over the two texts.
- Intervals: 95% percentile, from the paired draws.

| Reading | Rule |
|---|---|
| Follows the writer | The interval of W excludes 0, and the interval of R includes 0. |
| Follows the reader | The interval of R excludes 0, and the interval of W includes 0. |
| Both | Both intervals exclude 0. I report W and R side by side. |
| Not resolved | Neither interval excludes 0. |

Report only, no claim: the same two effects for the position in role SDs and for the spread log-ratio; the first 16 tokens; states 9 and 23; the interaction.

## What is known before the run

- The two stored cells are known (0.110 and 0.041).
- In pod C all four readers gave 0.04 to 0.05 on Instruct's text. So I expect "follows the writer".
- The 0 to 1 scale is a report-only measure in the own-reply rules v1.2. This test is exploratory.

## Limits

- 20 roles, one primary layer, and intervals that cover the questions only.
- The role prompt is in the input of every cell.
- "Follows the writer" says that the text carries the difference. It does not say whether DPO changed the Assistant.

## Cost

- Two A100-80GB jobs on Modal, about 10 minutes of GPU time in total. Estimate: about $1. Cap: $3.
- Analysis on Modal CPU: under $1.
- The HF upload needs a separate go.
