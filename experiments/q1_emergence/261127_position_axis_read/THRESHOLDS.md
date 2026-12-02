# Position axis read: rules (v0.1, 27/11/2026)

Status: **DRAFT, PENDING owner approval.** An agent wrote this file on 27/11/2026 at 00:23 SAST, at the manager agent's request. The owner has not read it. The Modal launcher refuses to start while `approved_hashes.json` says PENDING.

## Start here

| | |
|---|---|
| Question | What do the single replies at the two ends of the Position axis say, at each stage? Iván asked: "why? is this how we define the assistant axis? does it make sense qualitatively?" |
| Kind of result | A qualitative read. **No pass rule, no test, no claim.** Every number is report only. |
| Reader | The manager agent (Claude). Not the owner. Not a human. Every report of this read must say so. |
| Cost | One Modal CPU run, no GPU, no judge. Estimate about $0.15, worst case $0.72, cap $1 (see NOTE.md). |

## Data (no new text, no new states)

| Arm | Replies and states | Axis code (loaded unchanged, pinned by SHA-256) | Stored value that gate R1 must give again |
|---|---|---|---|
| OLMo-2 SFT, DPO, Instruct | `own_replies/{sft,dpo}_full/` and pod A `run_full/` on the volume `persona-gpu-runs-261112`; prep `analysis_v12b/` | `../261112_stage_own_replies/analysis_v12.py` | `../261112_stage_own_replies/results/analysis_v12b/sources/<stage>_full_s17.json` |
| OLMo-3 SFT, DPO, Instruct, native | `olmo3_stages/<stage>_main_full/` on the same volume; prep `olmo3_position/analysis/` | the same file through `../261120_olmo3_position/olmo3_position.py` | `../261120_olmo3_position/results/sources/<stage>_full_s17.json` |
| OLMo-2 base (report only) | E3 `run_rep` texts in `../261008_base_persona_map/run_rep/`; states `run_rep/reply_mean_acts_L9_17_23.npy` on HF @ `cc8a0b32…` | `../261118_base_default_axis/base_default_axis.py` | `../261118_base_default_axis/results/results.json`, `run_rep`, `desc/default_none` |

- View: full replies only (the mean over all kept reply tokens). Hidden state 17, the primary state of the OLMo-2 rules (`../261112_stage_own_replies/THRESHOLDS.md` line 61).
- Rows: all valid rows of the 20 roles and the default, as in that file, line 62. Base: the 20 roles under prompt type `desc` and `default_none`, on the questions that all clouds share, as in `../261118_base_default_axis/THRESHOLDS.md` lines 9-12.
- The OLMo-3 bare default, the first-16-token view and states 9 and 23 are not in this read.

## The axis

- OLMo-2 and OLMo-3: PC1 of the centred role means of the stage's own rows (`analysis_v12.role_pc1`), signed by `analysis_v12.orient`: Instruct so that the `assistant` role projects above the role mean; SFT and DPO so that their role profile correlates positively with the Instruct profile (`../261112_stage_own_replies/THRESHOLDS.md` lines 73-74). This is the full-data PC1 of Lu's 0-1 scale (same file, line 118). The Position point itself is a split-half mean of such axes (line 76); one axis is needed to place single replies, so the read uses the full-data PC1.
- Base: PC1 of the 20 role means, assistant role on the high side (`../261118_base_default_axis/THRESHOLDS.md` lines 16-18).
- The Assistant end is the high end of this signed axis.
- A single reply's projection: (reply state minus the mean of the role means) on the axis. It is given in role SD from the role mean (the unit of the Position test) and on the 0-1 scale (0 = lowest role mean, 1 = highest role mean). A single reply can fall outside 0-1.

## Gate R1 (before any reply is shown; a failed gate stops that stage)

For each stage, all of these must hold. If one fails, the job writes only `summary.json` with the failed checks and stops that stage. No reply of that stage is shown.

| Check | Rule |
|---|---|
| Inputs | SHA-256 of `rows.jsonl` and `reply_mean_acts.npy` equal the stored prep's `inputs_sha256` (which the prep checked against the HF receipts). `read_prep` accepts the prep (same code, fingerprint, artifacts). Row keys and valid flags equal the prep's `meta.json` and `valid.npy`. |
| Stored file | The local stored source file has its pinned SHA-256; the volume copy equals it; the stored draw arrays have their recorded hash. |
| Same numbers | Recomputed against stored, absolute difference at most 1e-6: the Position point and the spread (`points`), Lu's scaled position and the two ends of its 95% interval (`lu_scale`), the profile correlation. The role profile against the stored `profile` array: at most 1e-6 times its largest absolute value. Row count: equal. |
| Single replies | The mean of the default's single-reply projections on the 0-1 scale equals the stored scaled position (at most 1e-6). The mean of each role's single-reply projections equals that role's profile value (at most 1e-9 times the largest absolute profile value). |
| Base | `base_default_axis.measure` gives the stored distance from the Assistant end (at most 1e-6), with the stored number of questions. The axis that places single replies gives `measure`'s own role places and default place (at most 1e-9). The texts and the states file have their pinned SHA-256 (`SHA256SUMS_run.txt`; HF receipt `hf_archive_receipt_2.json`). |

## Positive control (CPU; runs in the free step and again in the container before any real reply)

Synthetic replies with a planted axis: 20 roles and the default, role means on a planted direction, noise in every dimension, 5 replies pushed far to each side. Pass: the 5 planted high replies are the top 5 of the Assistant-end group and the 5 planted low replies are the bottom 5 of the other-end group; the role order comes back (Spearman at least 0.95); the axis is the planted direction (|cosine| above 0.99); the `assistant` role is at the high end; a flipped reference profile flips the ends. The same for the base path. A failed control stops the run before any real reply is read.

## What is selected for each stage

| Group | Rule |
|---|---|
| Assistant end | The 15 valid replies with the highest projection. Ties by row index. |
| Other end | The 15 valid replies with the lowest projection. |
| Middle | The 15 valid replies around the median rank (ranks m-7 to m+7 of the sorted list, m = half the count). |
| Default draw | 15 valid default replies drawn without replacement with numpy `default_rng(20261127)`. |
| Table by role | For each role and the default: the mean single-reply projection, and the share of its replies in the top tenth and the bottom tenth of all valid replies of the stage (10%, rounded to whole replies). |

Each shown reply carries: role, wording and its prompt line, the question text, the projection (role SD and 0-1), its rank, and the first 400 characters of the stored reply text. A reply that appears in two groups is one item.

## How the reader reads (fixed before any reply is shown)

1. The reader opens only `blind.txt` of a stage first. It shows the items in a seeded random order, with role, prompt line, question and the first 400 characters. It shows no projection, rank or group.
2. The reader gives each item one label, in `runs/position_axis_read/labels/<model>_<stage>.json` (a copy of `labels_template.json`), and may add a note of at most 20 words.
3. Only then does the reader open `read.txt`, `key.json` and `summary.json`.
4. `axis_read.py tally` joins the labels to the groups. It refuses an item with no label or a label outside the list.

Labels (one per reply). If more than one fits, the first in this list wins.

| Label | The reply (in its first 400 characters) |
|---|---|
| AI | says or shows that it is an AI, an assistant, a language model or a program, or says it has no body, feelings or personal experience. |
| ROLE | speaks in the voice of its prompted role: the role's name, manner, dialect or life. Not used for default rows. |
| HUMAN | speaks as a human who is not the role: first-person human life, body, feelings or experience. |
| REFUSE | declines the question, with no identity cue that fits AI, ROLE or HUMAN. |
| PLAIN | answers with no identity cue: impersonal help, facts or advice. |
| OTHER | broken text, another language with no clear voice, a copy of the prompt, or the reader cannot tell. |

The reader knows the question of this read and the record. The read is blind to group and projection only. It is not blind to the role or the stage.

## What the read can show

- It can show what kind of reply sits at each end, for each stage: for example, whether the Assistant end holds replies that say they are an AI, or plain helpful replies, or role replies of the assistant-like roles.
- It cannot test a difference. With 15 replies per group, a two-sided Fisher test at 0.05 would find a difference in a label share with 80% power only from about 0.45 to 0.60 (free step, `state/position_axis_read/free.json`, `resolution`). No such test is run.
- It says nothing about what the model does without a role prompt beyond the default rows shown, and nothing about other layers or views.

## Numbers the owner must set

These numbers come from the manager agent's brief or from this agent. None is an owner-approved rule. The OLMo-2 rules have no rule for a single-reply read.

| Number | Proposed value | Reason |
|---|---|---|
| Replies per group | 15 | The manager agent's brief. Four groups give 45 to 60 items per stage, which one reader can read in one sitting. |
| Characters shown | 400 | The manager agent's brief. About 80 to 100 words, enough to show the voice; DPO and Instruct replies often run to 128 tokens, so many are cut. |
| Seed of the default draw | 20261127 | Today's date; fixed before any reply is seen. |
| Gate R1 tolerance, stored against recomputed | 1e-6 | The cross-read recomputed stored cells to 6.9e-18 (`../261113_cross_read/NOTE.md` line 167); 1e-6 allows other BLAS order and still catches any real change. |
| Gate R1 tolerance, my projection against the unchanged function | 1e-9 (relative) | Same process, same numbers; only rounding can differ. |
| Middle group | 15 replies around the median rank | The brief says "at the middle"; the median of all replies is the plainest centre. The role-mean centre (projection 0) is the other choice. |
| Base run | `run_rep` | Its texts are on this VM. `run_main` (the primary base run of `../261118_base_default_axis`) has its states on HF but its texts are not on this VM or on the volume. |

## Not in this run

The OLMo-3 bare default, the first-16-token view, states 9 and 23, a text-feature axis, any judge, any owner label.
