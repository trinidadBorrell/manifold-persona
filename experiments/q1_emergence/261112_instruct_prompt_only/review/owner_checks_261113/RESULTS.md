# Owner-review checks: results (13/11/2026)

Rules: `RULES.md` (written 15:41 SAST, before any number; sha256 `7b5fadb2…`). Code: `checks.py` (`3c002ad3…`). Output: `results.json` (`5083688f…`), `run.log`. Command, from this folder: `.venv/bin/python -I checks.py` (2,000 draws, 50 halves). CPU on the Mac, $0. Exploratory, report-only, agent analysis. HF copy and vault log: 13/11/2026 (owner: "Yes, both"); the HF revision is in `NOTE.md`, section 4, and in `hf_receipt_owner_checks_261113.json`.

Sanity check: the run reproduces the main analysis (reply with reply 0.901 [0.797, 0.939]; reply with prompt-only 0.706 [0.541, 0.825]).

## Agreement between maps (state 17 unless stated)

| Maps | Agreement |
|---|---|
| Reply with reply (R, R) | 0.901 [0.797, 0.939] |
| Prompt-only with prompt-only (P, P) | 0.905 [0.829, 0.936] |
| Word counts with word counts (T, T) | 0.842 [0.659, 0.901] |
| State 0 with state 0 (E0, E0) | 0.879 [0.730, 0.932] |
| Reply with prompt-only (R, P) | 0.706 [0.541, 0.825] |
| Reply with word counts (R, T) | 0.828 [0.654, 0.890] |
| Reply with state 0 (R, E0) | 0.795 [0.551, 0.880] |
| Prompt-only with word counts (P, T) | 0.624 [0.449, 0.759] |
| Prompt-only with state 0 (P, E0) | 0.461 [0.229, 0.656] |
| Word counts with state 0 (T, E0) | 0.781 [0.568, 0.868] |

## Paired differences

| Difference | Value | Reading by the rules |
|---|---|---|
| (R, R) - (R, T) | 0.073 [0.039, 0.171] | Above 0: "the reply map holds structure that word counts do not carry" |
| (R, R) - (R, E0) | 0.105 [0.041, 0.290] | Above 0: "the reply map holds structure that state 0 does not carry" |
| (R, R) - (R, P) | 0.195 [0.066, 0.315] | The main result, reproduced |
| (R, T) - (R, P) | 0.122 [-0.056, 0.239] | Includes 0 |
| (R, E0) - (R, P) | 0.090 [-0.183, 0.250] | Includes 0 |

## Check 3: judge naming scores (reason 2)

| Measure | Spearman | p | Roles | Predicted sign |
|---|---|---|---|---|
| hit@5 with move | -0.023 | 0.928 | 20 | below 0 |
| hit@5 with toward-assistant shift | +0.373 | 0.114 | 19 | above 0 |

Reading by the rules: "no evidence for reason 2 here". The power is low with 20 roles.

## Notes that the rules did not fix (post hoc)

- The word-count map repeats less well (0.842) than the reply map (0.901). This noise alone lowers the agreement of R with T. A rough ceiling is sqrt(0.901 x 0.842) = 0.871; R with T is 0.828, which is 95% of it. The same ratio is 89% for state 0 and 78% for the prompt-only map. So most of the 0.073 gap may be noise in the word-count map.
- TF-IDF used all 20,000 role replies and reached the 20,000-feature limit.
- Reason 3 (the fixed neutral reply does not fit the role) is not tested. It needs a GPU run.

## Result 4 view (added 13/11/2026 17:19 SAST, after the checks; not in RULES.md)

A count behind the main paired difference D2 - M2. It adds no new measure. Code: `result4_view.py`. Output: `result4_view.json`. Command, from the repo root: `.venv/bin/python -I <this folder>/result4_view.py <this folder>`. The run reproduces the three reported values.

| State | D2 - M2 | Resamples at or below 0 | Splits with D2 above M2 | Smallest split gap |
|---|---|---|---|---|
| 17 | 0.195 [0.066, 0.315] | 0 of 2,000 | 50 of 50 | 0.156 |
| 9 | 0.375 [0.157, 0.552] | 0 of 2,000 | 50 of 50 | 0.306 |
| 23 | 0.151 [0.053, 0.243] | 0 of 2,000 | 50 of 50 | 0.124 |

## Result 5 transcript (added 13/11/2026 17:27 SAST; owner: "Prove this to me with an actual transcript")

One decoder split of the 50 (split 0, state 17), with the exact text behind each guess. It adds no new measure. Code: `result5_transcript.py`. Output: `result5_transcript.json` (counts), `result5_transcript.md` (the text of 7 test prompts, a fixed-seed sample, seed 20261113). Command, from the repo root: `.venv/bin/python -I <this folder>/result5_transcript.py`.
