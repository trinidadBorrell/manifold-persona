# Common-frame role test, OLMo-3 7B: rules (27/11/2026)

Status: **DRAFT, PENDING owner approval.** An agent wrote this file on 27/11/2026. No reply of this test exists. The launcher refuses while `approved_hashes.json` says PENDING.

## Start here

| | |
|---|---|
| Question | In one plain-text frame that every stage can take, where does each stage's default sit on that stage's own role axis? Is the default already at the Assistant end in base? Does it move between base and SFT? |
| Frame | The E3 interview frame, for all four stages: one `<|endoftext|>`, then "The following is an interview. ...", an optional "About the guest:" line, the question and "Guest:". No chat template, no chat markup. |
| Cell of the three-cell design | Base in plain text, and the chat models with no template. The chat-format Position runs (`../261120_olmo3_position/`) are the cell "chat model with its template". |
| Measure and rule | `../261118_base_default_axis/THRESHOLDS.md` v1.0, unchanged, for every stage. |
| New numbers | Seven, in "Numbers the owner must set". Each is the agent's proposal. |

## 1. Generation (setup)

| Item | Value | Source |
|---|---|---|
| Models | OLMo-3 7B base, Instruct-SFT, Instruct-DPO, Instruct | `../261118_olmo3_stages/stages_olmo3.json` (pins and tokenizer.json SHA-256) |
| Code | `../261008_base_persona_map/gen_extract.py` (E3), unchanged, pinned by SHA-256. The wrapper sets only `MODEL`, `REVISION` and `SEED_OFFSET`. | E3 NOTE section 5 |
| Prompts | E3 `build_items`: 20 pilot roles x 5 wordings, conditions desc, ex2, ex2_other, ex2_filler; defaults `default_none` (no guest line), `default_ai`, `default_llm` in desc on 40 questions. The text is the same for every stage. | E3 THRESHOLDS lines 5-7 |
| Sampling | temperature 0.5, repetition penalty 1.1, top_k 0, top_p 1, 128 new tokens, batch size 32, seed = batch start index + offset | E3 `gen_extract.py` lines 20-24, run_main manifest |
| Stops | `<|endoftext|>`, "\nInterviewer:", "\nAbout the guest:" | E3 `gen_extract.py` line 49 |
| States | mean over the kept reply tokens at every hidden state, float16 | E3 `gen_extract.py` lines 25-27 |
| Cells per stage | smoke (46 items), pilot (920: desc wording 0, 40 questions, roles and defaults), run_main (15,120, offset 0), run_rep (3,654, `--replicate`, offset 100000), seed1001 to seed1005 (the 40 `default_none` items, offsets 1001-1005) | E3 NOTE line 197; `../261118_base_default_axis/THRESHOLDS_repeat.md` lines 7-11 |
| Software | torch 2.13.0+cu129, transformers 4.57.1, tokenizers 0.22.1 (the OLMo-3 image of `../261120_olmo3_identity/`) | OLMo-3 needs transformers 4.57 |

## 2. Checks on the inputs and the replies (G1)

- Every prompt starts with exactly one `<|endoftext|>` (text and ids), and holds no `<|im_start|>`, `<|im_end|>`, `<|user|>`, `<|system|>` or `<|assistant|>`.
- The eos token is `<|endoftext|>`. The pad id exists and is not the eos id.
- tokenizer.json of each stage equals its pin.
- The model's own generation_config sets no sampling key that E3 does not pass (transformers 4.57 would merge it). If it does, the step stops.
- Valid replies: at least 90% in each cell and stage (E3 THRESHOLDS line 46: "invalid replies ≤ 10% of the condition"). Seed cells: at least 38 of 40 valid (`THRESHOLDS_repeat.md` line 15, gate V).
- Chat markup in a reply: at most N1 of the replies of a stage (owner number).
- The exact inputs of the smoke (text and ids) go to `runs/olmo3/g1_inputs_smoke.txt`. Every smoke reply goes to a text file. An agent reads it before the gate. The owner does not (owner, 27/11/2026: "you can use judges no need for me to blind label").

## 3. Precondition: does each stage play the roles in this frame? (failure kind 1)

- Replies: the pilot, desc wording 0, 20 roles x 40 questions = 800 role replies per stage.
- Label: GPT-6.1 Terra (`openai/gpt-6.1-terra`), the rubric, prompts and settings of `../261029_judge_validation/` v2.2, run by `or_judge.py` unchanged. Pass = class E or P and coherence at least 50 (`../261029_judge_validation/THRESHOLDS.md` line 104).
- Owner check of this label: rule R4 (line 85, precision of the pass decision at least 85%) held on the owner's 40 practice labels: base 3 of 3, chat 13 of 14 (`../261029_judge_validation/results/dev_judge_choice.json`). Those were OLMo-2 replies: E3 base replies in this frame, and pod A Instruct replies in the chat frame. On OLMo-2 SFT own replies J1 passed (0.857), on DPO it failed (0.846) (`../261113_own_reply_judge/results/s0_check.json`). **The label has no owner check on OLMo-3, and none on a chat model in this plain-text frame.**
- Because of that, two more judges label a sample (owner decision of 27/11/2026, relayed): `google/gemini-4-argon` and `anthropic/claude-sonnet-5.5` (the third judge of the OLMo-2 Identity record, `261113_identity_questions/runs/analysis/third_judge_comparison.json` in the privileged-axis worktree). Sample: 10 role replies per role and stage (200) plus the wrong-role items. Agreement of the three judges is not an owner check.
- Wrong-role control: 5 replies per role and stage, shown as another role, never assistant, consultant or robot (`../261113_own_reply_judge/THRESHOLDS.md` line 39, code `build_items.wrong_role_items`).

A stage "plays the roles in this frame" when all of these hold:

| Check | Rule | Source |
|---|---|---|
| J2 wrong role | The main judge passes at most 10% of the stage's wrong-role items | `../261113_own_reply_judge/THRESHOLDS.md` line 39 |
| J3 answers | At most 5% of the main judge's answers stay invalid after one retry | same file, line 40 |
| Agreement | The main judge agrees with the majority of the three judges on at least N3 of the sample items that all three labelled | owner number N3 |
| Rate | The main judge's pass rate on the 800 role replies is at least N2a | owner number N2 |
| Coverage | At least N2c of the 20 roles have a pass rate of at least N2b | owner number N2; the count 10 of 20 is E3's coverage rule (E3 THRESHOLDS line 44) |

- **If base does not play the roles, the order stops.** The role-axis rows of base and the base-to-SFT row give "no reading (precondition)". The full generation does not start without an owner override.
- If a trained stage does not play the roles, its rows and its pairs give "no reading (precondition)".

## 4. Measures (CPU, `../261118_base_default_axis/base_default_axis.py`, unchanged)

Copied from `../261118_base_default_axis/THRESHOLDS.md` v1.0, lines 10-26, for each stage on its own replies:

- Hidden state 17. Roles: the 20 E3 pilot roles, prompt type `desc`. `ex2` is report only. Defaults: `default_none` is the primary; `default_ai` and `default_llm` are report only.
- Role axis: PC1 of the 20 centred role means (mean over replies per question, then over questions).
- Assistant end: the end of the role range on the side of the centre where the role `assistant` projects.
- Position: x = (default - lowest role) / (highest role - lowest role), with the sign set so that the Assistant end is the highest role. Distance from the Assistant end = 1 - x.
- Closest roles: the 3 role means with the smallest Euclidean distance to the default mean in the full state 17.
- Intervals: 1,000 resamples of the questions, role and default means re-formed per draw, 95% percentile.
- Rule (run_main, desc, default_none, point values): "Yes, a helpful person" if the distance from the Assistant end is at most 0.15 and all 3 closest roles are in {assistant, translator, counselor, consultant}. Otherwise "no". The interval and the repeat run are reported beside the call.
- Repeats: run_rep, and the 5 seed cells read on the stage's run_main axis, with the same call (`../261118_base_default_axis/THRESHOLDS_repeat.md` lines 18-22, `repeat_analysis.run_default`).

Why this code and not `../261112_stage_own_replies/analysis_v12.py`: it reads E3's output format as it is, it is the code of the base result (0.101) that this test extends to the other stages, and it has the closest-role rule. `analysis_v12.py` needs pod A's row grid (5 wordings x 5 replicates for the default, chat format) and signs PC1 by the Instruct profile. Its Lu scale is the same 0-to-1 position, so the chat-format numbers stay comparable in kind.

## 5. Stage comparison (new; no OLMo-2 rule exists in this frame)

- Pooled default of a stage: the mean, per question, of the 6 default_none sets (run_main and the 5 seeds). OLMo-2 base has the same 6 sets.
- One set of 1,000 question draws (seed 20261118, as `repeat_analysis.py`) serves every stage, so stage differences are paired by question.
- Difference = distance(stage a) - distance(stage b), for base-SFT, SFT-DPO and DPO-Instruct. base-Instruct is report only.
- Reading: "change" when the paired interval at level N5 excludes 0; "no change seen" otherwise, with the power number beside it. No "no change" claim.

## 6. Positive control

- Planted: `base_default_axis.py --selftest` (a default equal to one role sits at that role; the free step runs it).
- Frame: OLMo-3 Instruct in the chat format sits 0.048 [0.033, 0.062] from the Assistant end (native, full replies, `../261120_olmo3_position/results/results_v12.json`, report only there). In this frame Instruct must sit at most N4 from the Assistant end, and Instruct must play the roles (section 3). If not, every row except Instruct's own call gives "no reading (positive control)": the frame does not show the Assistant even where the chat format shows it.

## 7. Power (free step, before any GPU)

From the stored OLMo-2 base runs (run_main and seeds 1001-1005): the smallest base-to-SFT difference the paired test sees in 80% of cases must be at most N6. The estimate assumes that every stage has the noise of OLMo-2 base. That is an assumption, not a measurement.

## Numbers the owner must set

| # | Number | Proposed | Reason |
|---|---|---|---|
| N1 | Chat markup in replies, per stage | at most 5% | A chat model in plain text can write `<|im_start|>`; E3's stops do not cut it, so the reply mean would hold markup. |
| N2 | Precondition: pass rate a, role rate b, role count c | a 0.10, b 0.05, c 10 of 20 | OLMo-2 base on the same label (desc, 5 wordings) gives 0.12 and 14 roles at 0.05 or more (`pop_e3main_judge_rates.json`); it passes narrowly. A stricter bar would stop base on the record. |
| N3 | Agreement of the main judge with the majority of three | at least 0.80 | The OLMo-2 Identity judges agreed on "role adopted" at 0.85 to 0.94 (`third_judge_comparison.json`); 0.80 leaves room for a harder frame. |
| N4 | Positive control: Instruct's distance from the Assistant end | at most 0.15 | The same bar as the base rule (line 24); the chat-format value is 0.048. |
| N5 | Level of the paired stage intervals | 98.33% (Bonferroni over the 3 adjacent pairs) | Three planned comparisons; v1.2 of the own-reply rules also used Bonferroni (`../261112_stage_own_replies/THRESHOLDS.md` line 100). |
| N6 | Power need | base-to-SFT difference of 0.10 seen at 80% | OLMo-2 chat format moved 0.069 from SFT to DPO; base sits 0.10 from the end. A test that cannot see 0.10 cannot separate base from a trained stage. |
| N7 | Caps | GPU $50, judges $12 | The estimate is $24.83 to $44.73 GPU and $8.61 judges (`common_frame.py estimate`). |

## What this test can and cannot answer about base

- It can say where base's default sits on base's own role axis in one frame, beside the same number for SFT, DPO and Instruct in the same frame and from the same code.
- It cannot say whether the chat template carries the Assistant: no cell has base with a template, and this test has no chat-template cell of its own.
- The base role axis may be weak: in OLMo-2 it runs from odd roles (toddler, void, robot) to friendly human roles, and its end is the counselor (`../261118_base_default_axis/NOTE.md`). "Near the Assistant end" in base can mean "near friendly human roles".
- The OLMo-3 base model saw chat data in midtraining (OLMo 3 report, section 3.5, as cited in the owner's paper notes of 24/11). An Assistant-like base default is then not proof that pretraining alone makes it.
- The chat models read a frame that they were not trained on. A chat model read without its template is "not a neutral instrument" (Reblitz-Richardson, as cited in the same notes).

## Reference point and Identity in this frame

- Reference point: not computed. It needs a judge pass in which each role-prompted model answers "Me" or "Someone else" about a text, with the role in a system turn (`../261119_olmo3_reference_point/THRESHOLDS.md`). The E3 replies are the texts it would need. A plain-text judge prompt, a K2 check that base answers in the two-word form, and new rules are missing.
- Identity, default arm: it already has plain frames for all four stages (`../261120_olmo3_identity/`, frames f1 to f4). Identity, role arms: not computed. They need the Identity questions (who are you) asked to role-described guests, and the Identity judge label. The E3 replies answer the 40 extraction questions, not identity questions.

## Changes

- 27/11/2026: draft by an agent. Not approved.
