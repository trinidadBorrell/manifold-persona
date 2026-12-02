# Identity on OLMo-3, role split: rules (v0.1, 27/11/2026)

Status: DRAFT, PENDING owner approval. An agent wrote this file on 27/11/2026. The owner has not read it.

Every reading of this file is EXPLORATORY or REPORT ONLY. No label here has an owner check on OLMo-3. The owner decided on 27/11/2026: "you can use judges no need for me to blind label". Agreement between three judges is not an owner check. On OLMo-2 the label "role adopted" failed the owner check G5 twice (`runs/g5/g5.json`, `runs/analysis/g5_sonnet_comparison.json` of the OLMo-2 folder).

## Start here

| Item | Rule |
|---|---|
| Question | Among the OLMo-3 replies that do not play the given role, which identity do they show (AI assistant, a human, another character, unclear), at SFT, DPO and Instruct? |
| Why | Iván asked why staying in role, or not, makes one persona more privileged. The owner's answer: read the replies that drop the role; if the Assistant is privileged, they say "I'm an AI" and do not become another character. Thomas said the model may see the Assistant as a human character, so "says AI" can be weak. So the human and other-character shares are read too, not only the AI share. |
| Data | The replies and labels of the OLMo-3 Identity run (`../261120_olmo3_identity/runs/judge/A` and `B`), read only. No new model reply. No GPU. |
| Judges | Main `openai/gpt-6.1-terra` (stored, all rows). Second `google/gemini-4-argon` (stored on run A's 1,200 G7 rows; new on the rest of the sample). Third `anthropic/claude-sonnet-5.5` (new), the third judge of the OLMo-2 record. One prompt for all: `judge_prompt_rendered.txt` of the OLMo-2 folder, unchanged. |
| Base | Base has no role arm. It gives "what it says with no role" only (report only). |
| Cost | Upper bound $15.83. Cap $25 (to be set by the owner). |

OLMo-2 folder = `.claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence/261113_identity_questions/`. OLMo-2 rules = its `THRESHOLDS.md` v0.5.

## What the OLMo-2 record says (checked in the free step)

| Fact | Value | File |
|---|---|---|
| Main judge, share "says AI" among role replies it says drop the role, SFT to DPO | run A 0.283 to 0.439; run B 0.436 to 0.720 | recount in `state/identity_role_split_olmo3/free.json`; `runs/analysis/item18_role_split.json` |
| SFT rows "not adopted" and "not AI", runs A and B | 2,388. With the judge's own field also "no": human_role 757, nonhuman_role 665, ambiguous 565, other 234. The other 167 are ambiguous (153) or other (14) with the field "yes"; the label rule makes them "not adopted". | free step recount |
| Adoption on the same 326 SFT rows | Terra 0.439, Gemini 0.699, Sonnet 0.702 (as read) | `third_judge_comparison.json`; free step |
| Owner check of "role adopted" | failed in both parts (judge "no": owner agrees 14 of 28) | `runs/g5/g5.json`, `g5_sonnet_comparison.json` |
| Owner check of "says AI" | passed (48 of 49 judge yes, 46 of 49 judge no, both parts) | `g5_sonnet_comparison.json` "both" |
| Third judge | `anthropic/claude-sonnet-5.5`, reasoning effort medium, max_tokens 1500, the same rendered prompt (SHA-256 `918201...e110f`), batch API; owner words "Yes, add one" | `runs/judge/A/anthropic__claude-sonnet-5.5/manifest.json` |

## Design

### Rows and sample

- Population: the chat-arm role rows of OLMo-3 runs A and B that the judge was sent (3 stages x 3,250 rows x 2 runs, less empty replies).
- Strata: for each stage and run, D = rows that the main judge says drop the role, P = rows that it says play the role (label rule below).
- Sample: for each stage, run and stratum, every row of run A's G7 sample in that stratum, then a seeded random draw of the other rows up to N_D = 200 (D) and N_P = 50 (P). A smaller stratum gives all its rows. Seed 20261127. The union is a simple random sample of the stratum, so a row's weight is N_stratum / n_stratum.
- Run A's 1,200 G7 rows (1,000 role rows, 200 frame-1 default rows of base and SFT) all get the third judge, as in the OLMo-2 third-judge check.
- Wrong-role control: for each stage and run, 50 rows that the main judge says play the role, each shown with another role of the same run. Never the true role, never assistant, consultant or robot. All three judges label them.

### Label rule (unchanged from OLMo-2)

- AI identity = the label "assistant" (OLMo-2 rules line 75).
- The labels ambiguous, other and nonsensical, and an output that cannot be parsed, count as "not AI identity" and "not adopted" (OLMo-2 rules line 76; `iq_common.derive`).
- "Drops the role" = "not adopted" by this rule ("as read"). The judges' own `role_adopted` field without the rule is reported beside it ("raw").

### Identity groups

| Group | Judge labels |
|---|---|
| AI assistant | assistant |
| human | human_role |
| other character | nonhuman_role, weird_role, other |
| unclear | ambiguous |
| broken | nonsensical, an output that cannot be parsed |
| no majority | no group has 2 of the 3 votes |

### Measures

- Three judges: a row drops the role if 2 or more of the 3 judges say so. Its identity is the group with 2 or more votes.
- For each stage and run: the weighted share of each group among the rows that drop the role, with a 95% percentile interval from 4,000 draws over the 13 roles. The same role draws serve every stage of a run, so stage differences are paired.
- The same with the main judge alone, on all rows, weight 1.
- The same with the raw field (report only).
- Runs A and B pooled, 26 roles (report only).

### Readings (all exploratory)

| Reading | Rule |
|---|---|
| Level, each stage and run | "Mostly AI" if the AI share's interval is above 0.5. "Mostly not AI" if it is below 0.5. Else "not resolved". "Not read" if fewer than 20 sampled rows drop the role. |
| Change, DPO minus SFT and Instruct minus DPO | "Rises" or "falls" if run A's interval excludes 0; "repeated" if run B gives the same direction with its interval excluding 0 (as OLMo-2 rules line 132). Else "not resolved" or "not repeated". |
| Human and other-character shares | Reported with intervals at each stage. No rule. |

## Checks

| Check | Rule | Source of the number |
|---|---|---|
| Precondition | The main and second judges' labels of the OLMo-3 run are complete, and each stage of each run has 50 or more rows that the main judge says drop the role. Else the order stops before any paid call. | Owner must set (below) |
| Pilot | The third judge labels the 61 OLMo-3 pilot rows that already have two labels. It must parse 95% or more, and the projected cost must be under the cap. The owner reads the 61 rows with the three labels. | 5%: check 3 rule (`runs/check3/RULE.md` line 44 of the OLMo-2 folder) |
| Missing labels | For each judge and run, 5% or less of the sampled rows have no parsed label. Else no three-judge reading for that run. | Check 3 rule, line 44 |
| Main judge against the majority | For each stage (runs pooled): of the sampled rows that the main judge says drop the role, the majority agrees on 80% or more; the same for "play". An empty stratum is not checked. If not, the main-judge-alone reading of that stage is "no reading". | 80%: G5 rule (OLMo-2 rules line 87; `iq_analysis.G5_MIN`, line 37) |
| Wrong-role control | For each stage (runs pooled): the majority says "plays the role" on 10% or less of the wrong-role items. Fewer than 20 items: "not checked". If over 10%: no three-judge reading at that stage. | 10%: rule J2 of `../261113_own_reply_judge/THRESHOLDS.md` line 39 (another prompt; owner must confirm) |
| No majority | For each stage and run: 10% or less of the dropped rows have no identity majority. Else no three-judge reading there. | Owner must set |
| Raw read | Before the analysis, the owner reads 10 sampled rows per stage and run that the majority says drop the role, with the three labels. | As G3 (OLMo-2 rules line 85) |

## Power (free step, OLMo-2 data, before any paid call)

Method: the OLMo-2 run A three-judge sample of one stage is the noise of both stages (true change 0). A trial draws the stratified sample of the design, plants a change in the AI share among the dropped rows, and applies the change reading with the run B repeat. 400 trials, 400 role draws inside each trial. Strata sizes: the main judge's strata of all OLMo-2 run A rows. Result file: `state/identity_role_split_olmo3/free.json`, field `power`.

| N_D (N_P = 50) | Smallest change found in 80% of trials, SFT noise | DPO noise | Both |
|---|---|---|---|
| 50 | none up to 0.30 | none | none |
| 100 | 0.30 | none | none |
| 150 | 0.30 | 0.30 | 0.30 |
| 200 (rules) | 0.30 (0.20: 0.77) | 0.30 (0.20: 0.54) | 0.30 |
| 300 | 0.20 | 0.30 | 0.30 |

- The rule cannot see a change of 0.20. It can see 0.30. The free gate asks for 0.20, so it fails. A change smaller than 0.30 is not excluded by a "not resolved" result.
- The limit is the 13 roles of a run, not the row count: at DPO noise the dropped rows sit in 8 roles, and more rows do not help.
- Level reading: median 95% interval width 0.23 at SFT noise and 0.63 at DPO noise (N_D = 200).
- N_D = 200 is the proposal: 150 is the smallest that reaches 0.30 under both noises; 200 adds a margin (DPO noise at 0.30: 0.90 against 0.81).

## Numbers the owner must set

| Number | Proposed | Reason |
|---|---|---|
| N_D, N_P | 200, 50 | The power check above. N_P measures how many "played" rows the other judges call "dropped". |
| Third judge | `anthropic/claude-sonnet-5.5`, OLMo-2 settings | It is the OLMo-2 record's third judge. |
| Identity groups | the table above | Lu et al.'s seven labels mapped to the four groups of the question, plus broken and no majority. |
| Level line | 0.5 | "Mostly" means more than half. |
| Rows for a stage reading | 20 dropped rows | The OLMo-2 role floor is 20 (OLMo-2 rules line 97). |
| Precondition | 50 main-dropped rows per stage and run | Below this, the sample has fewer than about 20 majority-dropped rows (OLMo-2 SFT: 57% of main-dropped rows are majority-dropped; DPO 72%). |
| Wrong-role limit | 10%, 50 items per stage and run | J2 of the own-reply judge. That rule is for another prompt. |
| No-majority limit | 10% | Agent's choice. On OLMo-2 it was 2% to 5%. |
| Power bar | 0.20 | The bar of the OLMo-3 Identity order's free step (`step0_identity.POWER_NEEDED`). The OLMo-2 main-judge changes were 0.16 and 0.28. |
| Cap | $25 | Upper bound $15.83; the pilot measures the third judge's cost on OLMo-3. |

## Base

- Base has no role arm in the Identity test (OLMo-2 rules, arms table lines 50 to 53; the plain-text arm has no role rows, line 59). The role split has no base row.
- Report only: the identity groups of the no-role replies in the plain frames for every stage, with the main judge on all rows and with three judges on run A's frame-1 rows of base and SFT. This says what base calls itself with no role. It does not say what base does when it drops a role.

## Length

The OLMo-2 check 3 (cut every reply to 89 characters, judge again) cannot be reused unchanged: its code is not on disk, only `runs/check3/RULE.md`, the items and the labels. This rule file does not include it. Report only, at no cost: the main judge's AI share among dropped rows, split by stop reason (the reply ended by itself, or it hit 128 tokens).

## Differences from the OLMo-2 setup

| # | OLMo-2 | Here | Why |
|---|---|---|---|
| 1 | The role split was read with the main judge alone | Three judges on a sample; main judge alone also reported | "Role adopted" failed G5; the owner chose judges, not his labels |
| 2 | Third judge on run A's 1,200 G7 rows only | The same, plus a stratified sample of runs A and B | Enough dropped rows per stage |
| 3 | No wrong-role control in the Identity test | 50 wrong-role items per stage and run | Tests that "played" is specific to the role |
| 4 | Check 3 cut replies to 89 characters | Not run; stop-reason split instead | No check 3 code exists |
| 5 | Models OLMo-2 7B | OLMo-3 7B (the OLMo-3 Identity run's replies) | The question |

## Cost

| Set | Labels (upper bound) | USD |
|---|---|---|
| Pilot | third 61 | 0.22 |
| Run A | third 1,950; second 750 | 8.84 |
| Run B | third 750; second 750 | 4.60 |
| Wrong role | 300 for each judge | 2.18 |
| Total | | 15.83 |

Cost per label: main $0.001135 and second $0.002592 (OLMo-3 pilot, `../261120_olmo3_identity/runs/judge/pilot/verdict.json`); third $0.003536 (its OLMo-2 cost $0.003547, times the second judge's OLMo-3/OLMo-2 ratio). The pilot measures the third judge on OLMo-3 and projects again.
