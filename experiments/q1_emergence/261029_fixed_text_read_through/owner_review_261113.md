# Owner review of pod C (13/11/2026)

Guide: Claude session 50e0b48e (agent). The agent showed evidence and checked numbers. **Only the owner's own lines below count as human review.** No old file was changed.

## Start here

| | |
|---|---|
| State | All four results and the five ledger corrections have an owner decision. The draft decisions are open. |
| Done by the owner | He saw the frames (F0, F1, F3). He saw results 1 to 4 with their limits and figures 1, 1b, 2, 3 and 4. He accepted all four with the narrow wording. |
| Not done by the owner | The draft decisions. |
| Agent work he asked for | A `/challenge-result` run on all four results, with figures: `review/owner_review_261113/challenge_261113.md` and `review/owner_review_261113/figures/`. |

---

## 1. Owner's words (exact)

| Date | Owner's words | Effect |
|---|---|---|
| 13/11/2026 | "What does this mean in short simple terms ?" | Asked after the frames. The agent gave the design again in plain words. |
| 13/11/2026 | "1." | His choice of "Clear. Show me the first result." |
| 13/11/2026 | "HOw about we run /challenge-result on all the results you're about to show me and show me figures too" | The agent ran the challenge on results 1 to 4 and made five figures. |
| 13/11/2026 | "Accept result 1" | His answer to "Do you accept result 1 with the narrow wording?". Result 1 is accepted with the wording in section 3. |
| 13/11/2026 | "Accept result 2" | His answer to "Do you accept result 2 with the 'neither a change nor no change' wording?". Result 2 is accepted with the wording in section 4. |
| 13/11/2026 | "From now one respond as follows: Answer the user's query using exactly  short, simple, and plainspoken sentences. Do not include any filler, introductory text, or multiple clauses. Now rewrite that in this format" | The agent gave result 3 again in short sentences. No number changed. |
| 13/11/2026 | "Accept result 3" | His answer to "Do you accept result 3?". Result 3 is accepted with the wording in section 5. |
| 13/11/2026 | "Accept result 4" | His answer to "Do you accept result 4 as an exploratory result with the new wording?". Result 4 is accepted as exploratory with the wording in section 6. |
| 13/11/2026 | "Accept corrections" | His answer to "Do you accept the five ledger corrections?". The five corrections in section 7 are accepted. |

---

## 2. What the owner saw first: the frames

One pirate row, decoded from `frames_full/frames.npz` (sha256 `7cbfb4a3…`, equal to `SHA256SUMS.txt`) with the pinned OLMo-2 tokenizer.

| Frame | Text each reader got | Use |
|---|---|---|
| F0 | The pod A chat text, with the role prompt. | Check only. |
| F1 | Interview header, the question, `Guest:`, then the reply. No role prompt. | Main frame. |
| F3 | F1 with one fixed neutral reply for every role. | Control with no role in it. |

Facts shown with the frames:

- F1 keeps the question and the interview header. The correct words are "no role prompt", not "no prompt".
- 59% of the replies stop at the 128-token limit. Reply length differs by role (toddler median 56 tokens; consultant cut 94% of the time).
- The replies show the role in their words. Translator replies are in Russian or French.

---

## 3. Result 1: base and Instruct maps agree (accepted, narrow)

**Owner decision (13/11/2026): "Accept result 1".**

| Item | Value | Source |
|---|---|---|
| Base map vs Instruct map | r = 0.896 [0.767, 0.932], p = 0.0001 | `records_full/analysis_full_v2/results_full_v2.json`, `pod_a.D1` |
| Rule D1 | Lower bound ≥ 0.5, p < 0.01, both reliability lower bounds ≥ 0.5: passed | `THRESHOLDS.md` D1 |
| Base map vs itself | 0.900 [0.772, 0.937] | same file, `pod_a.D1.reliability` |
| Instruct map vs itself | 0.899 [0.774, 0.933] | same file, `pod_a.D1.reliability` |
| Noise-corrected value | 0.996 [0.991, 0.999] | same file, `pod_a.D2.per_stage.base` |
| Equal-map control for the corrected value | 1.027 [1.012, 1.039] | same file, `g5.equal_map_wording_case_recorded` |
| Character n-gram map vs Instruct map | 0.846 [0.696, 0.902]; corrected 0.960 [0.912, 0.982] | same file, `pod_a.D1.text_anchors.text_char`, `pod_a.D1.anchor_r_norm.text_char` |

Wording he accepted (ledger row 1 in `review/owner_review_261113/challenge_261113.md`):

> When OLMo-2-7B base and Instruct read the same 20,000 Instruct-written role replies (question kept, role prompt removed, hidden state 17), their 20-role maps agree at r = 0.896 [0.767, 0.932]. Each map agrees with itself at 0.90. A map from character n-grams of the same replies agrees with the Instruct map at 0.846 [0.696, 0.902].

Limits that go with it:

- Do not write "agree up to noise". Give 0.996 only with the control value 1.027.
- The reply text alone gives most of this map (0.846).
- This is not new. Lu et al. 2026 (arXiv 2601.10387, App. B.3) did this test on Gemma 2 27B.
- The result is about how a stage reads Instruct's text. It is not about what a stage writes.
- Missing: a reader from another model family, and a subset of replies that a judge passed.

Agent checks (not human review): a second build of the map code gives 0.8958955504 (file: 0.8958955504). The intervals and the p-value were not rebuilt.

---

## 4. Result 2: stage-to-stage changes (accepted, narrowed)

**Owner decision (13/11/2026): "Accept result 2".**

Change = 1 minus the noise-corrected match between two neighbouring stages. 0 means no change.

| Item | Value | Source |
|---|---|---|
| Base to SFT | 0.0032 [0.0010, 0.0077] | `records_full/analysis_full_v2/results_full_v2.json`, `pod_a.stage_change` |
| SFT to DPO | 0.0009 [0.0004, 0.0018] | same |
| DPO to Instruct | 0.0000 [−0.0000, 0.0000] | same |
| Made-up data, no change | −0.027 [−0.039, −0.012] | same file, `g5.equal_map_wording_case_recorded` |
| Made-up data, all roles moved | 0.071 [0.022, 0.145] | same file, `g5.planted_change_recorded` |
| Made-up data, 2 of 20 roles moved | 0.156 [−0.006, 0.340], not detected | same |

Wording he accepted (ledger row 2 in `review/owner_review_261113/challenge_261113.md`):

> On fixed Instruct text, the measured change in the role map between neighbouring stages is 0.003 or less (base to SFT 0.0032 [0.0010, 0.0077]). The design has no calibrated test for a stage change. A synthetic control with equal maps gives a false value of size 0.027, and a synthetic move of 2 of 20 roles is not detected. I claim neither a change nor no change.

Limits that go with it:

- The old wording "below the control's bias, so no stage change" is too strong. Do not use it.
- The 0.027 comes from made-up data (48 dimensions, a wording strength set by hand, no noise). It is not the error on the real data.
- All stages sit at the ceiling (raw r 0.896 to 0.899; a map against itself is 0.90). The measure has little room to show a change.
- Two real intervals are above 0 (base to SFT, SFT to DPO).
- Missing: a calibrated test for a change, a test for "no change", and a planted change with the real data's noise.

---

## 5. Result 3: words against states for the role (accepted)

**Owner decision (13/11/2026): "Accept result 3".**

A linear classifier guesses which of the 20 roles wrote a reply. It is tested on questions and wordings it never saw (50 splits). Chance is 0.05.

| Reader | Correct | Source |
|---|---|---|
| Word n-grams of the replies | 0.797 [0.693, 0.888] | `records_full/analysis_full_v2/results_full_v2.json`, `pod_a.decoding.base.accuracy.text_word` |
| Character n-grams of the replies | 0.774 | same, `text_char` |
| Base, state 17 | 0.762 | same, `states` |
| Token embeddings (state 0) | 0.757 | same, `text_state0` |
| Instruct, state 17 | 0.755 | `pod_a.decoding.instruct.accuracy.states` |
| Sentence embedding | 0.543 | `pod_a.decoding.base.accuracy.text_embed` |
| States minus best text reader, base | −0.036 [−0.070, 0.000] | `pod_a.decoding.base.gain_over_best_text` |
| States minus best text reader, Instruct | −0.043 [−0.078, −0.006] | `pod_a.decoding.instruct.gain_over_best_text` |

Wording he accepted (ledger row 3 in `review/owner_review_261113/challenge_261113.md`):

> A linear classifier on word n-grams of the replies names the role at 0.80 (chance 0.05). The same classifier on the mean state-17 activation reaches 0.76 at base and 0.75 at Instruct. The states do not beat the words (base −0.036 [−0.070, 0.000]). At the map level the states agree with the Instruct map a little more than the best text map (0.037 [0.013, 0.081]).

Limits that go with it:

- The state is one readout: the mean over the reply tokens at state 17, with a linear classifier. States 9 and 23 are stored but not decoded.
- At the map level the states are a little ahead of the best text map: 0.037 [0.013, 0.081] (`pod_a.D1.minus_best_anchor_normalized`).
- One related pair goes the other way: for counselor against consultant the states lead the word n-grams by about 0.05 (`pod_a.related_pairs`).
- The roles differ in surface text by design (translator replies in Russian or French; toddler replies are short).

Agent checks (not human review): no leak found in the code (the TF-IDF vocabulary and the scaler are fitted on training rows only). A rerun of 3 of the 50 splits gives states 0.746 and words 0.796 (`review/owner_review_261113/decode_check.json`).

---

## 6. Result 4: position of the default (accepted, exploratory)

**Owner decision (13/11/2026): "Accept result 4".**

The default is a reply with no role prompt. Readers: base, SFT, DPO, Instruct, all on the same Instruct replies (frame F1, state 17). Folder: `../261112_free_checks/`.

| Item | Base | SFT | DPO | Instruct | Reply words alone | Source |
|---|---|---|---|---|---|---|
| Distance to the nearer end of the main role line (0 to 1) | 0.049 [0.030, 0.073] | 0.047 [0.030, 0.071] | 0.043 [0.025, 0.066] | 0.044 [0.026, 0.067] | 0.085 [0.055, 0.105] | `results/check3_lu_scale.json`, `readers.*` |
| Outside the role range | no | no | no | no | no | same, `outside_role_range` |
| Distance from the role mean, in role SDs | 1.08 | 1.08 | 1.08 | 1.08 | 1.00 | `results/check2_readers.json`, `results.*.point.position_abs` |
| Spread log-ratio | 0.120 | 0.122 | 0.111 | 0.111 | 0.583 | same, `results.*.point.spread_log_ratio.all` |

Wording he accepted (ledger row 4 in `review/owner_review_261113/challenge_261113.md`):

> When base, SFT, DPO and Instruct read the same Instruct-written replies with the role prompt removed, the default's replies sit inside the range of the 20 roles at every reader, near the assistant-like end (0.04 to 0.05 from that end on a 0 to 1 scale; the reply words alone give 0.085). The four readers do not differ. This is exploratory. It is about reading Instruct's text, not about what each stage writes.

Limits that go with it:

- Exploratory: check 3 was written on 13/11, after the numbers of check 2 were seen. The rules of check 2 were fixed on 12/11 before its numbers.
- The old wording "no reader sets the default apart" hides that the default is near one end at every reader. Do not use it alone.
- The scale depends on the 20 chosen roles (toddler is one end). The intervals cover the questions only, not the choice of roles.
- Default replies came from identity prompts, and 81% stop at the 128-token limit.
- At 20 roles, a position change below about 0.85 role SD between two stages is not detectable (check 1).
- Each stage's own replies are not tested here.

Agent checks (not human review): the numbers above equal the two JSON files. The agent did not run checks 2 and 3 again.

---

## 7. Agent challenge of 30/10 and proof-ledger corrections

Shown to the owner on 13/11/2026. **Owner decision (13/11/2026): "Accept corrections".**

Codex corrections in `../261029_stage_persona_plan/review/proof_ledger_261112.md` (agent review), each checked in the files by the agent:

| # | Row | Correction | Check | Result |
|---|---|---|---|---|
| 1 | C5 | The old number (0.0027) is the change in agreement with Instruct. The direct base to SFT change is 0.0032 [0.0010, 0.0077]. | `pod_a.stage_change["base->sft"].change` | confirmed |
| 2 | C4 | The 21,000 replies include 1,000 default replies. The maps use 20,000. | `THRESHOLDS.md`; the frames file | confirmed |
| 3 | C4 | F1 keeps the question and an interview header. "No prompt" is false; the correct words are "no role prompt". | decoded F1 rows | confirmed |
| 4 | C4 | "Agree up to noise" is too strong. The equal-map control gives 1.027. | `g5.equal_map_wording_case_recorded.r_norm` | confirmed |
| 5 | C4 | Lu et al. (App. B.3) did the base-reads-Instruct test on Gemma 2 27B first. | the paper text | confirmed |

One ledger wording is now behind the owner's decision. The ledger says for C5: "the observed differences (at most 0.003) are smaller than the bias the control shows with equal maps (0.027)". The owner accepted the narrower wording in section 4, which claims neither a change nor no change.

Other findings in `review/challenge_261030.md` (agent review) that are not part of results 1 to 4:

| Finding | Value | Agent status |
|---|---|---|
| Other frames and layers give the same match (same data, not new evidence) | F2 0.889, state 9 0.888, state 23 0.889, F4 0.871 | candidate for human review |
| Base-written E3 text | `ex2` 0.942 [0.753, 0.940]; `desc` 0.653 [0.187, 0.693], too noisy to read | narrowed |
| Related role pairs | counselor against consultant: states lead by 0.05; chef against bartender: words lead | narrowed |
| Components for 70% of the role variance | 4 at all 10 checkpoints | candidate for human review |

---

## 8. Draft decisions

Owner decision: none yet.

State of the draft on 13/11/2026 (agent check): `../261029_stage_persona_plan/draft_post_thomas_v6_261113.md` (saved 18:01 by another session) already holds the four accepted wordings and the five corrections. This session did not edit the draft.

| Result | Place in draft v6 | Same as the accepted wording | Figure in v6 |
|---|---|---|---|
| 1. Base and Instruct maps agree | Q2, "Role maps on the same text" (support line) | yes; 0.996 is not given | figures 1 and 1b, marked optional |
| 2. Stage-to-stage changes | Q2, "Role maps on the same text" (support line); DPO to Instruct line in the RLVR part | yes | figure 2, marked optional |
| 3. Words against states | Q1, "All stages reading the same Instruct replies" | yes, with the map-level line (0.037) | figure 3 |
| 4. Position of the default | Q2 heading and main line, marked exploratory; TLDR position line | yes | figure 4 |

| Correction | In draft v6 |
|---|---|
| Direct change 0.0032, not 0.0027 | yes |
| 20,000 role replies in the maps | yes |
| "No role prompt", not "no prompt" | yes |
| No "agree up to noise" | yes |
| Lu et al. App. B.3 named as prior work | yes |

Not in draft v6 (agent note): the two missing checks for result 1 (a reader from another model family; a subset of replies that a judge passed).
