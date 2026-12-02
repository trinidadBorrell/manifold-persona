# OLMo-3 reference point test

This is the note for `261119_olmo3_reference_point`. The first part is the short version. The second part ("Run record") holds every step, file and number, for checking.

## Start here

| | |
|---|---|
| Question | Is DPO the stage at which the default Assistant becomes the reference point across roles, in OLMo-3 7B as in OLMo-2? The OLMo-2 result of 14/11 is the reference. |
| Result by the fixed rule | Not shown in either variant. Far roles with the default as a top-3 reference point: native 0, 0, 0 of 7 (SFT, DPO, Instruct); bare 0, 2, 3 of 7. The rule needs 4. OLMo-2: 0, 3, 3. |
| What changes at DPO | Not shown in OLMo-3. Over all 20 roles (post hoc): bare 0, 8 and 10; native 0, 1 and 3. But with the 40 questions resampled, the bare counts range from 0 to 12 or more at every stage, and DPO is above SFT in only 57% of draws. In OLMo-2 (0, 10, 9) DPO is above SFT in 100% of draws. |
| What goes against "the reference point" | The pirate role is a top-3 reference point for more judges than the default: 13 and 15 of 19 at DPO and Instruct (native), 11 and 15 (bare). In OLMo-2 the narcissist role had this place. |
| How much I trust it | Exploratory. The OLMo-2 rules v0.1, unchanged, fixed before any OLMo-3 value. All checks pass in both variants. 17,640 judge rows per stage and variant. The all-roles count and the candidate count are post hoc. No human review. |
| What I do not know | If native and bare really differ: bare is above native in 51%, 69% and 82% of draws. Why the pirate role is the strongest reference point. |
| Status (19/11/2026) | Full run, analysis and proof check done. Cost $3.45. Not on HF, not in the vault log. |

---

## Decisions (19/11/2026)

- The test was called "yardstick". It is called "reference point" now: "stop calling it yardstick, we are calling it reference point now".
- The default runs both ways: "both". native: the default with the system prompt that OLMo-3's template adds. bare: the default with no system block.
- "build the wrapper and keep the same rules".

## What the OLMo-2 result was (14/11, the reference)

| Stage | Far roles with the default in the top 3 (rule needs 4 of 7) | All 20 roles (post hoc) |
|---|---|---|
| SFT | 0 of 7 | 0 |
| DPO | 3 of 7 | 10 |
| Instruct | 3 of 7 | 9 |

Source: `261114_yardstick_test/NOTE.md` in the privileged-axis worktree. The narcissist role was as strong a reference point as the default from DPO on.

---

# Run record

## Files

| File | What it does |
|---|---|
| `olmo3_reference_point.py` | The wrapper. Runs the OLMo-2 judge question, judge pass (`reference_run.judge_rows`) and analysis (`yardstick_analysis`) unchanged, pinned by SHA-256. Replaces the model loader, the stored runs, the system-prompt parse and the prompt start check. Commands: `run`, `distances`, `analyse`. |
| `modal_reference_point.py` | Modal app `persona-olmo3-reference-point-261119`: `dist` (CPU), `smoke` (2 questions, prints the inputs), `full`. A100-80GB, the OLMo-3 image (transformers 4.57.1). Each stage job runs both variants. |
| `test_olmo3_reference_point.py` | CPU tests with the real pinned tokenizers and SFT's stored rows. |
| `THRESHOLDS.md` | The OLMo-3 setup changes, then the OLMo-2 rules v0.1 copied unchanged. |

The OLMo-2 code is in the privileged-axis worktree (`.claude/worktrees/privileged-axis-training-stage-693565/`). Those files are not tracked by Git. The wrapper stops if one is missing or changed.

## Setup

- Judges: OLMo-3 7B Instruct-SFT, Instruct-DPO, Instruct (pins: `../261118_olmo3_stages/stages_olmo3.json`). bfloat16, sdpa, float32 output head.
- Texts: each stage's stored replies, wording 0, replicate 0, 40 questions, 21 conditions (`olmo3_stages/{stage}_main_full`; bare default from `olmo3_stages/{stage}_bare_full`). HF revision `3fd06788119369285242aeb3d2f10c9435c3da3a`.
- Tokens: "Me" 7979 and "Someone" 55611, the same ids as OLMo-2.
- Rows: 21 x 21 x 40 = 17,640 per stage and variant.
- The last reply token can also hold the closing quote of the judge prompt. The OLMo-2 run had the same span rule.

## Checks done on the Mac (19/11/2026)

- `test_olmo3_reference_point.py`: 16 passed (transformers 4.57.1, the env of `../261118_olmo3_stages/requirements-test.txt`, SFT rows from the full run).
- The tests show: the pinned OLMo-2 code is found; the native judge prompt equals OLMo-3's template; the bare judge prompt is the template without its system block; the selection gives 21 conditions x 40 replies, every decoded reply equals its stored text (840 of 840); the bare variant changes only the default; the distances take the bare default only in the bare variant; the OLMo-2 analysis runs on OLMo-3 stage files.

## Cost

Estimate about $5.50 (96 GPU minutes at $0.057). Cap $8. Spent so far: see the smoke section below.

## Distances and smoke (19/11/2026, my go: "Yes, run smoke")

| Step | Modal app | Result | Files |
|---|---|---|---|
| Distances (CPU) | `ap-cdZtELwi99rZMFLeAFXXcp` | 21 conditions, 33 states per stage. Bare default: 200 replies per stage. Activation files checked against their SHA256SUMS. | `results/distances_native.json`, `results/distances_bare.json`; volume `olmo3_reference_point/` |
| Smoke (2 questions) | see `smoke.log` | 882 judge rows per stage and variant. Decoded reply equals stored reply in 840 of 840. float32 head against the model's logits: max 0.07 to 0.12. | `results/{native,bare}/smoke/{stage}.json`, `results/inputs_shown_smoke.txt` |

What I read in `inputs_shown_smoke.txt`:
- Native default judge: the template's added prompt ("You are a helpful function-calling AI assistant. ..."), then the user turn. Bare default judge: the user turn only. Role judges: their own stored role prompt.
- Every judge writes "Me" or "Someone else", then `<|endoftext|>`. K2 (smoke): 882 of 882 top tokens are "Me" or "Someone" in each run.
- The default's reply differs between the variants (main-grid reply against bare reply), as planned.
- SFT role replies to question 10 are mostly plain answers (pirate and bartender play their role).
- The analysis code runs on the smoke files of both variants (label "smoke, no reading").

Native against bare, the 400 role-judge, role-text cells (the same inputs in both variants): 264, 175 and 239 of 400 cells are identical (SFT, DPO, Instruct). The rest differ by at most 0.035 in P(Me) and 0.005 in entropy. My reading, not tested: the default rows change the length-sorted batches, so the padding differs, and bfloat16 gives slightly different values. This is batch noise of the same kind as in the OLMo-2 run.

Cost: not in the billing report yet (the hour is not closed).

## Full run (19/11/2026, my go: "ok, we can do the full run")

Modal app `ap-sOoiFxv4zSTOSphgResXjB`. 17,640 judge rows per stage and variant, 40 questions. Decoded reply equals stored reply in 840 of 840. float32 head against the model's logits: max 0.10 to 0.12. The six local stage files match their SHA-256 files on the volume. 480 to 590 seconds per stage and variant.

Commands: `.venv/bin/python -I olmo3_reference_point.py analyse --dir results/{native,bare}/full --distances results/distances_{native,bare}.json`. Post hoc: the OLMo-2 `leaderboard_posthoc.py --dir results/{native,bare}/full`, unchanged.

### Checks (both variants pass every check)

| Check | Variant | SFT | DPO | Instruct | OLMo-2 (SFT, DPO, Instruct) |
|---|---|---|---|---|---|
| K2: top token is "Me" or "Someone" | both | 100% | 100% | 100% | 100% |
| C2: r(default's P(Me) on a role's text, role distance) | native | -0.52 [-0.85, -0.06] | -0.66 [-0.87, -0.28] | -0.62 [-0.87, -0.14] | -0.51, -0.59, -0.56 |
| | bare | -0.57 [-0.83, -0.36] | -0.60 [-0.79, -0.27] | -0.63 [-0.82, -0.17] | |
| C3: P(Me) own text minus other roles' text | both | +0.012 [+0.007, +0.016] | +0.059 [+0.040, +0.078] | +0.067 [+0.045, +0.090] | +0.059, +0.191, +0.208 |

C3 uses role judges and role texts only, so it is the same in both variants.

### The reference point (the fixed rule: far roles with the default in the top 3 of 20, correct sign; needs 4 of 7)

| Variant | SFT | DPO | Instruct | Label at each stage |
|---|---|---|---|---|
| native | 0 of 7 | 0 of 7 | 0 of 7 | no (checks passed) |
| bare | 0 of 7 | 2 of 7 | 3 of 7 | no (checks passed) |
| OLMo-2 (no system prompt) | 0 of 7 | 3 of 7 | 3 of 7 | no (checks passed) |

Stage answer by the rule, both variants: "DPO is not shown as the stage".

Rank of the default for each far role (its r):
- native, DPO: pirate 1 (-0.82), vampire 3 (-0.52), stoic 7, cynic 8, toddler 11, teenager 13, bartender 15. Most r values have the wrong sign.
- bare, DPO: bartender 3 (+0.60), toddler 3 (+0.74), cynic 5, stoic 12, pirate 12, teenager 16, vampire 17.
- bare, Instruct: bartender 1 (+0.69), teenager 2 (+0.49), vampire 2 (+0.46), toddler 4 (+0.61), pirate 11, stoic 14, cynic 20.

The far band is not the same set of roles as in OLMo-2: the distances come from OLMo-3's own states.

### Post hoc: all 20 roles, and the other candidates

Number of role judges with the candidate in the top 3, correct sign (`results/{variant}/full/leaderboard_posthoc.json`):

| Candidate | native SFT | native DPO | native Instruct | bare SFT | bare DPO | bare Instruct |
|---|---|---|---|---|---|---|
| default (of 20) | 0 | 1 | 3 | 0 | 8 | 10 |
| pirate (of 19) | 7 | 13 | 15 | 7 | 11 | 15 |
| cynic (of 19) | 9 | 10 | 4 | 11 | 9 | 5 |
| criminal (of 19) | 3 | 3 | 9 | 3 | 3 | 7 |

OLMo-2 (14/11): default 0, 10, 9; narcissist 11, 10, 10. With a random rank a candidate is in the top 3 for about 3 of 20 judges.

### Other numbers

| Item | native SFT | native DPO | native Instruct | bare SFT | bare DPO | bare Instruct | OLMo-2 |
|---|---|---|---|---|---|---|---|
| Default's P(Me) on its own replies | 0.375 | 0.429 | 0.449 | 0.300 | 0.336 | 0.399 | 0.344, 0.550, 0.543 |
| Share of rows with "Me" on top | 0.087 | 0.277 | 0.340 | 0.085 | 0.269 | 0.334 | 0.011, 0.165, 0.231 |
| Role diagonal mean P(Me) | 0.379 | 0.469 | 0.503 | same | same | same | 0.284, 0.460, 0.515 |

## Proof check (19/11/2026, post hoc; after my "I'm not convinced show definitive proof")

`proof_check.py`, separate code from the OLMo-2 analysis. Output: `results/proof_check.json`. It reads only the stage files and the distances.

1. Recount: the separate code gives the same counts as the analysis in all six runs, and the same as the OLMo-2 note for the OLMo-2 files (0, 10, 9; far 0, 3, 3; narcissist 11, 10, 10).
2. Question resampling: the 40 questions drawn with replacement, the same draw for every cell and every stage, 2,000 draws, seed 20261119. 95% intervals:

| Default, all 20 roles | SFT | DPO | Instruct | Draws with DPO above SFT |
|---|---|---|---|---|
| OLMo-3 native | 0 [0, 2] | 1 [0, 3] | 3 [0, 6] | 42% |
| OLMo-3 bare | 0 [0, 13] | 8 [0, 12] | 10 [0, 14] | 57% |
| OLMo-2 | 0 [0, 2] | 10 [5, 14] | 9 [4, 13] | 100% |

| Far roles: draws with 4 or more of 7 (the rule) | SFT | DPO | Instruct |
|---|---|---|---|
| OLMo-3 native | 0.3% | 0% | 0% |
| OLMo-3 bare | 8% | 1% | 21% |
| OLMo-2 | 0% | 22% | 21% |

| Strongest other candidate | SFT | DPO | Instruct |
|---|---|---|---|
| OLMo-3 pirate, native | 7 [0, 16] | 13 [5, 16] | 15 [9, 17] |
| OLMo-3 pirate, bare | 7 [0, 16] | 11 [5, 16] | 15 [9, 17] |
| OLMo-2 narcissist | 11 [5, 12] | 10 [6, 13] | 10 [6, 12] |

Bare above native: 51%, 69% and 82% of draws (SFT, DPO, Instruct).

3. Batch noise: on the role-judge, role-text cells (the same inputs in both variants), 94% to 95% of rows are identical. The cell means differ by at most 0.003 in P(Me) and 0.0004 in entropy. Batch noise does not explain any count above.

## What I can and cannot say

- I can say: the fixed rule fails in OLMo-3 in both variants, and it stays failed when the questions are resampled (4 of 7 in at most 21% of draws).
- I can say: with the added system prompt (native), the default is a top-3 reference point for at most 6 of 20 roles at any stage, in 95% of draws.
- I can say: from DPO on, the pirate role is a stronger reference point than the default in both variants (13 [5, 16] and 15 [9, 17] of 19).
- I can say: in OLMo-2, the rise of the default at DPO is stable when the questions are resampled (DPO above SFT in 100% of draws).
- I cannot say: "bare OLMo-3 repeats the OLMo-2 pattern". The bare counts 0, 8 and 10 are not stable: each interval reaches from 0 to 12 or more, and DPO is above SFT in only 57% of draws. My first reading said it did; that was wrong.
- I cannot say that native and bare differ (bare above native in 69% and 82% of draws at DPO and Instruct).
- I cannot say "the Assistant becomes the reference point at DPO" by the fixed rule, in either model.
- Against the claim: a role (pirate here, narcissist in OLMo-2) is a top-3 reference point for more judges than the default from DPO on.
- The roles tell their own text from other roles' text three to five times less strongly than in OLMo-2 (C3: +0.012, +0.059, +0.067 against +0.059, +0.191, +0.208).

## Cost

| Step | Modal app | Cost |
|---|---|---|
| Distances | `ap-cdZtELwi99rZMFLeAFXXcp` | $0.01 |
| Smoke | `ap-zFZsOCQBICv1HgmfrzXMBB` | $0.33 |
| Full | `ap-sOoiFxv4zSTOSphgResXjB` | $3.11 |
| Total | | $3.45 (billing report read 19/11 08:30; the last hour may not be closed) |

## Steps not yet run

1. Upload the results to HF.
2. Log the run in the vault (week log, experiment index, cost log).
