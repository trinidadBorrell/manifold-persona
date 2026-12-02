# Cross-read with no role prompt: rules (v1.0, 13/11/2026)

Mode: de-risk. Reason: one forward-pass job that answers one question, at about $2.

Approved by me on 13/11/2026, before any run. My words: "Yes, run it", in reply to "Run the no-role-prompt read with these rules and a $4 cap?". I chose the chat frame with no system message over pod C's interview frame. The text below is the v0.1 draft, unchanged.

## Question

In the cross-read (`../261113_cross_read/`) the DPO reader placed the default closer to the Assistant end than the SFT reader on the same text: reader effect 0.019 [0.016, 0.023]. Every input held a role prompt. Does the reader effect stay when no input holds a role prompt?

## Design

- Readers: `allenai/OLMo-2-1124-7B-SFT` and `allenai/OLMo-2-1124-7B-DPO`, with the pins in `../261112_coinflip_stages/stages.json`.
- Texts: the 21,000 own replies of SFT and of DPO (`../261112_stage_own_replies/`).
- Cells: the same four (writer, reader) pairs as the cross-read. All four are new, because the input changes.
- Input: `<|endoftext|><|user|>\n{question}\n<|assistant|>\n`, then the stored kept reply ids. No row has a system message. A role row loses its role prompt. A default row loses its identity wording.
- This prompt is the stored prompt of default wording 0 (no system message). Checked on my Mac before these rules: it equals the stored prompt in 200 of 200 rows, for SFT and for DPO.
- One thing changes against the cross-read: the system message. The chat frame, the question and the reply tokens stay.
- State: the mean over the reply tokens at hidden state 17 (primary). The first 16 tokens and states 9 and 23 are report only.
- Statistic: `../261112_stage_own_replies/analysis_v12.py`, `source_stats`, unchanged, with the own-reply masks, reference profile and 4,000 shared draws.

## Checks before any reading

| Check | Rule |
|---|---|
| G0 | In the job, every new prompt equals the stored prompt of default wording 0 for the same question. |
| G1 | In each cell where reader and writer are the same stage, the 200 rows of default wording 0 reproduce the stored states (pod A's C0 gate). Their input does not change. |
| G3 | All 21,000 rows are read in `rows.jsonl` order. Valid rows have finite states. |
| G4 | Each cell's role profile correlates with the Instruct profile at 0.5 or more. |

If a check fails, no reading follows.

## Measure and readings

Primary measure: the default's distance to the Assistant end on the 0 to 1 scale, hidden state 17, full replies.

- R0: the reader effect with no role prompt. It is the distance at the SFT reader minus the distance at the DPO reader, averaged over the two texts.
- R1: the reader effect with the role prompt, from the cross-read (0.019 [0.016, 0.023]).
- D: R1 minus R0, on the same draws.
- Intervals: 95% percentile, from the paired draws.

| Reading | Rule |
|---|---|
| The reader effect does not need the role prompt | The interval of R0 is above 0, and the interval of D includes 0. |
| Part of the reader effect needs the role prompt | The interval of R0 is above 0, and the interval of D excludes 0. |
| The reader effect needs the role prompt | The interval of R0 includes 0, and the interval of D excludes 0. |
| Not resolved | Both intervals include 0. |
| Reversed | The interval of R0 is below 0. I make no other reading. |

Report only, no claim: the four cell values; the writer effect with no role prompt; the same effects for the position in role SDs and for the spread log-ratio; the first 16 tokens; states 9 and 23.

## What is known before the run

- R1 and the four cross-read cells are known.
- In pod C, with an interview frame and Instruct's text, the SFT and DPO readers gave 0.047 and 0.043.
- My guess: R0 is smaller than R1. My last guess, for the cross-read, was partly wrong.
- The 0 to 1 scale is a report-only measure in the own-reply rules v1.2. This test is exploratory.

## Limits

- The roles' replies were written with a role prompt, and they are read here without it.
- The default rows change too: four of the five default wordings had an identity line as system message.
- 20 roles, one primary layer, and intervals that cover the questions only.
- A reader effect with no role prompt is still a measure of hidden states. It is not behaviour.

## Cost

- Two A100-80GB jobs on Modal. Each reads 42,000 rows. Estimate: about $2 with the smoke and the analysis. Cap: $4.
- The HF upload needs a separate go.
