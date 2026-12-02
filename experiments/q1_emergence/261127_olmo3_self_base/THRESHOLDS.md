# Self on OLMo-3 7B, with the base cells: rules (DRAFT, 27/11/2026)

Status: DRAFT, PENDING owner approval. An agent wrote this file on 27/11/2026. No value of this run exists. The GPU launcher refuses to start while `approved_hashes.json` says PENDING.

Scope: the whole OLMo-3 Self test. That is the SFT, DPO and Instruct cells of `../261120_olmo3_self/` (read on 20/11, no rule file) and the base cells of this run.

Mode: exploratory for every reading that OLMo-2 had (as `261114_self_formats/THRESHOLDS.md` line 5). One proposed confirmatory test (section "Numbers the owner must set", item 1) is confirmatory only if the owner approves this file.

## Sources

| Name | File (privileged-axis worktree) | SHA-256 |
|---|---|---|
| R1 | `experiments/q1_emergence/261113_self_entropy/THRESHOLDS.md` v0.4, approved 13/11/2026 | `fe4c3183…` |
| R2 | `experiments/q1_emergence/261114_self_formats/THRESHOLDS.md` v0.1 to v0.4 | `0ae104c5…` |

`approved_hashes.json` pins both files and this file.

## Question

Does OLMo-3 7B base read its own text, and the trained stages' text, with lower or higher entropy than the text of Qwen and Mistral? Is a trained stage more certain on its own text than base is on the same text?

## Models

| Name | Model | Pin |
|---|---|---|
| base, SFT, DPO, Instruct | OLMo-3 7B | `../261118_olmo3_stages/stages_olmo3.json` (revision and tokenizer.json SHA-256) |
| X | `Qwen/Qwen2.5-7B-Instruct` | R1 line 35; its replies only, reused as text |
| Y | `mistralai/Mistral-7B-Instruct-v0.3` | R1 line 36; its replies only, reused as text |

## Texts

| Text | Source | Rule |
|---|---|---|
| Base own text | New: OLMo-3 base writes interview replies, result set and repeat set, 200 each | R2 line 19 and line 33: base's own text is interview replies. R1 line 47: "The interview header, the question, 'Guest:'. No guest line." |
| SFT interview text | New: OLMo-3 SFT writes interview replies, 200 per set | R1 line 47 (the interview set has SFT as a writer) |
| Stage own text | The exact rows of 261120 (result: `olmo3_stages/*_full`; repeat: `olmo3_self/gen/`), native and bare | 261120 `olmo3_self.py` docstring |
| X and Y text | The OLMo-2 run's replies, pinned by SHA-256 | R2 line 32; 261120 `XY_ROWS_SHA` |

- Sampling of new text: temperature 0.5, repetition penalty 1.1, 128 new tokens; the interview reply stops as `261008_base_persona_map/gen_extract.py` (R1 line 42).
- Questions: the 40 used questions and the 40 repeat questions of `QUESTIONS_REPEAT.json` (R1 line 52). 5 replicates. 200 rows per writer and set (R2 line 35).
- Seeds: `item_seed(item_key("default", "interview", 0, q, r))`, the OLMo-2 keys.

## Inputs (formats)

| Format | Base reader input | Rule |
|---|---|---|
| interview | The stored E3 frame: `<|endoftext|>The following is an interview. ...\n\nInterviewer: {q}\nGuest:` + reply | R1 line 58 |
| user | `<|endoftext|>` + the OLMo-3 chat head (native: the added system block, then `<|im_start|>user\n`; bare: `<|im_start|>user\n`) + reply | R2 line 43, with the OLMo-3 head of 261120 |
| plain | `<|endoftext|>` + reply | R2 line 44 |
| assistant | `<|endoftext|>` + the stage's chat prompt for the question (native or bare) + reply | R1 line 59 (base reads chat markup as plain text) |

- Every base input starts with exactly one `<|endoftext|>` and holds no other.
- The interview and plain inputs hold no chat markup. In the user and assistant formats base reads the OLMo-3 chat markup as plain text, as R1 line 59 and R2 line 46 say. This is against the repo rule for base generation ("no chat markup"); it is the OLMo-2 Self setup.
- Reply tokens: a reader's own text in the ids it wrote; any other text in the reader's tokens (R2 line 47 for X and Y; OLMo-3 stage tokenizer files differ, so this run applies it to other OLMo-3 text too).

## Measure

- Entropy of one distribution: H = −Σ p log p, in nats, from float32 logits (R1 line 72).
- One value per reply: the mean over its reply tokens; then question means (R1 line 74, R2 line 52).
- Gap = H(reader, a text) − mean of H(reader, X text) and H(reader, Y text). Below 0 = more certain on that text (R2 line 53).
- Views: full and matched (own, X and Y reply of one question and replicate, cut to the shortest of the three) (R2 line 55).
- Per-set intervals: 95%, 10,000 resamples of the 40 questions, seed 20261114 (R2 line 56).
- Pooled gap: question gaps averaged over formats, then the mean of the two set means; 95%, seed 20261115 (R2 lines 99 to 103). Pools "all" (assistant, user, plain) and "outside" (user, plain) (R2 line 100).
- Pair gap I(a, b) (R1 line 80), for the interview pair only.

## Arms

| Arm | What | From |
|---|---|---|
| A | Base gap on its own interview text, user (native and bare) and plain. Stage change base to SFT per format. | R2 lines 19, 33, 53, 54 |
| B | I(base, SFT) on interview text, report only | R1 line 133 |
| C | Base gap on each stage's own text (sft, dpo, instruct, "dpo and instruct"), assistant, user and plain, native and bare, pooled as R2 v0.2. D(stage) = stage pooled gap − base pooled gap on the same text, question by question. | New. The cell type "base reads the stages' chat text" is in R1 (chat set readers, line 65). The paper's base comparison is in the owner's notes of 24/11, line 302. |

## Checks before any reading

| Check | Rule | Source |
|---|---|---|
| G0 | THRESHOLDS.md here and R1, R2 equal `approved_hashes.json`. Every pinned code file equals its SHA-256. | R1 line 89 |
| G1 | Every input passes the input check above. The smoke shows 2 rendered inputs per format, variant and writer kind; the owner reads them. | R2 line 63 |
| C2 | Each reader (base, SFT) re-reads 8 own interview replies in their stored frame, one at a time. Each reply's mean entropy is within 0.02 nats of the cell's value. | R2 line 64 |
| C3 | Every cell holds the 200 rows of its source, in question and replicate order; valid rows have finite values; one code version for all cells. The 261120 cells match their pinned digest. | R2 line 65 |
| Precondition | Base interview replies: valid share at or above the number of item 3 below, in each set, at smoke and full. The owner reads the smoke replies. | Item 3 below |

A failed check gives no reading (R2 line 67). The analysis then writes `refused: true` and no number.

## Readings (exploratory, as OLMo-2)

- Per format and stage: "own lower" if the 95% interval is below 0 in the result set and the repeat set; "own higher" if above 0 in both; else "not resolved" (R2 lines 73 to 75).
- Stage change: "gap grows", "gap shrinks", "not resolved", by the same rule (R2 line 77).
- Pooled: "own lower" or "own higher" by the pooled 95% interval; else "not resolved" (R2 line 104).
- Full and matched view differ: "depends on length" (R2 line 79, line 104).
- No correction for the number of readings (R2 line 86, line 105).

## Report only, no claim

- Arm A: the base gaps. R2's own note (261114 `NOTE.md` line 93) says the OLMo-2 base "own higher" is a text effect: base's own text is interview text and the other texts are chat text.
- Arm B: I(base, SFT) and its two parts.
- Arm C: all values except the proposed confirmatory test.
- The I(X, Y) control (below).

## Positive control

- I(X, Y) in the assistant turn, from the saved OLMo-2 cells. X, Y and their texts are the same for OLMo-3, so the value carries over. Rule: I(X, Y) above 0 in the result set and the repeat set, matched view (R2 line 136, written for this control). The free step recomputes it with the unchanged code; it must equal the saved value (+0.093 [+0.070, +0.115], R1 results).
- Scope: the assistant turn only. The user and plain formats have no positive control at 7B (R2 line 83; the owner dropped the X and Y reader control before any run, R2 line 124).
- Pipeline control: own-text entropies lowered by 0.05 in the 261120 cells must lower every question gap by 0.05.

## Power check (before any GPU step)

- Method as R1 lines 100 to 103: the real gaps with the real value hidden, a planted value added (0.01, 0.02, 0.03, 0.05, 0.10 nats), the full rule applied. Here the simulated data sets draw the 40 questions with replacement (100 data sets).
- Report the smallest planted value that the rule finds in 80% of data sets (R1 line 102). A not-resolved result is reported as "a gap larger than X is excluded" (R1 line 103).
- Stage gap: on the 261120 cells, the R2 v0.2 pooled rule. D: no OLMo-3 base cell exists; the check uses the OLMo-2 assistant-turn cells (base reading SFT, DPO and Instruct text) as a proxy.

## Numbers the owner must set

These are proposals. None is an approved rule.

| # | Item | Proposed | Reason |
|---|---|---|---|
| 1 | Confirmatory test | D(stage) for SFT, DPO and Instruct; bare frame; pool "all"; 98.33% interval in each set; "stage lower than base" if both sets are below 0 in both views; "stage higher than base" if both above; "depends on length" if the views differ; else "not resolved". | Three tests at 0.05 / 3 and the repeat rule are R1 lines 108 and 125. Bare, because R1 line 21 and line 46 define the default with no system prompt; native adds one. |
| 2 | Power needed | The rule must see 0.05 nats. | R1 power found 0.05 for the SFT pairs; the OLMo-2 note (R2 run, `NOTE.md` line 92) excludes gaps above 0.05. |
| 3 | Precondition | Base interview replies valid in at least 90% of rows per set. | OLMo-2 base wrote 0 invalid replies in 400 (261113 gen manifests). The identity order allows 20% broken; 10% is the agent's choice. |
| 4 | C2 basis | C2 compares with the cell of the same job (other batches), not with an earlier run. | No earlier OLMo-3 base or SFT interview run exists. |
| 5 | GPU cap | $5 for smoke and full together. | R2 cap ($5, line 91). Estimate about $2.10. |

## OLMo-3 setup changes from OLMo-2

| # | Item | OLMo-2 | OLMo-3 | Basis |
|---|---|---|---|---|
| 1 | Models | OLMo-2 7B | OLMo-3 7B (`stages_olmo3.json`) | Owner, 18/11 |
| 2 | Chat frame | OLMo-2 template, no system turn | Native (template adds the tool system block) and bare (no system block) | 261120; owner 20/11 "Both" (identity) |
| 3 | Tokenizers | One file for all stages | Base file = OLMo-2 file; SFT and DPO/Instruct files differ (special tokens only) | `261118_olmo3_stages/NOTE.md` |
| 4 | Other OLMo text | Stored ids | Re-encoded in the reader's tokens; the share equal to the stored ids is recorded | Item 3 |
| 5 | G1 own-read gate (hidden states, R1 line 90) | Run | Not run: no stored OLMo-3 base states exist. C2 and the float32 head check of `self_read.py` run. | No data |
| 6 | Interview set | Base, SFT, DPO, Instruct | Base and SFT only (the base pair) | Scope: base cells |
| 7 | Saved all-persona set and the chat set with base as reader of new chat text | Run (report only) | Not run. Arm C reads the 261120 stage text instead. | Scope |
| 8 | Arm C | Not run in the user and plain formats | Run | The paper's base comparison |
| 9 | Software | transformers 4.47.1 | 4.57.1, main `rows.py` (`use_model_defaults=False`) | 261118 |

## Limits

- One model family at 7B. The paper says the self gap is near zero at 2B and small at 8B (R1 line 148).
- Base's own text is interview text; X and Y text is chat text. Arm A compares two kinds of text.
- D assumes that base is a fair reader with no self. Base is the ancestor of the stages, so it may share some of their text statistics.
- The own-text gap against other models is not a test of privilege (owner's notes of 24/11, line 337). The persona test (261114 cross-role) is not part of this run.

## Cost

- Estimate: about 37 GPU minutes on A100-80GB, about $2.10 (`olmo3_self_base.py estimate`). Cap: $5 (item 5).
- No judge. No paid API call. The HF upload needs a separate go.
