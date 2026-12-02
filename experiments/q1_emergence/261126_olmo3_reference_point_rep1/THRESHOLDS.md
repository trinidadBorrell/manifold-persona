# OLMo-3 reference point test, second run (replicate 1): rules (26/11/2026)

An agent (Claude) wrote this file on 26/11/2026, at the request of the manager agent. The owner has not read it. It is written before any value of the second run.

## The rules

The rules are `../261119_olmo3_reference_point/THRESHOLDS.md` (SHA-256 `79171185f0f150b62618c0dd2bf712f605766fabd03cd2108d87a4367d92858c`), unchanged. That file holds the OLMo-3 setup and the OLMo-2 rules v0.1, unchanged. It calls every reading of this test exploratory (its lines 5 and 28). This run is exploratory too.

## The only change

| Item | First run (19/11/2026) | Second run (this folder) |
|---|---|---|
| Stored replies that are judged | wording 0, replicate 0 | wording 0, replicate 1 |

These stay the same: the 40 questions, the 20 role prompts and the default, the stages (SFT, DPO, Instruct), the variants (native, bare), the judge question, the judge pass, the checks (K1, K2, K4, C1, C2, C3), the reference point rule (line 110), the labels (lines 110 to 112), the stage answer (line 113), the bands and the resample seed.

The distances are not computed again. The first run's files `distances_native.json` and `distances_bare.json` are used, pinned by SHA-256. They do not depend on the replicate: the code averages all valid wording-0 replies of a condition (5 replicates, 200 replies per condition), and it does not read the replicate field.

## What "the second run confirms the first" means

This is fixed before any number of the second run. It uses only the first run's own fixed rule and labels.

1. Read each variant (native, bare) on its own, as the first run did.
2. For each stage, put the label of each run in one of three groups: "yes" is yes; "no (checks passed)" is no; "no (checks failed)" is no reading.
3. A stage is "same" when both runs give yes or both runs give no. A stage is "differs" when one run gives yes and the other gives no. A stage is "not comparable" when one of the two runs gives no reading.
4. For a variant, the second run confirms the first when all three stages are "same". It does not confirm when one or more stages are "differs". When no stage differs but one or more stages are "not comparable", the result is "not comparable".
5. The report shows, side by side for each stage and variant: the far-role count with the correct sign (of 7, the rule needs 4), the count by size only (his rule), and the label of each run. It shows the stage answer of each run.

The owner has not set a rule for how close the two counts must be. A change in a count with the same label is reported as a number only. There is no test of the difference between the two runs. The first run's post hoc numbers (all-roles counts, other candidates, question resampling) are not part of this rule. If the same numbers are made for the second run, they are report only.

## Limits

- The second run is not independent of the first. The weights, questions, role prompts, judge prompts, distances and far bands are the same. Only the judged reply texts differ: another sample of the same generation run. A confirmation says that the labels do not depend on replicate 0. It says nothing more.
- The first run's labels were known when this file was written: all six are "no (checks passed)" (far counts native 0, 0, 0; bare 0, 2, 3 of 7). The rule above uses only the first run's own labels, so it does not choose a number to fit them.
- The cells of both runs use the same 40 questions and the same judges, so the runs share part of their noise.

## Cost

Estimate from the first run's recorded Modal costs: smoke $0.33, full $3.11, total about $3.44. Cap $8. Distances: not run again ($0).
