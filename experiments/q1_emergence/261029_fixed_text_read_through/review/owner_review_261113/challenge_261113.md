# Challenge of the four pod C results for the owner review (13/11/2026)

Reviewer: Claude session 50e0b48e (agent), in the owner review of pod C. **This is an agent review. It is not a human review.** Human review: none yet. The owner asked for it on 13/11: "HOw about we run /challenge-result on all the results you're about to show me and show me figures too".

Method: `/challenge-result`. I read `NOTE.md`, `THRESHOLDS.md` v1.7, `maps.py`, `analysis.py`, `frames_full/`, `review/challenge_261030.md`, `../261029_stage_persona_plan/review/proof_ledger_261112.md` and `../261112_free_checks/`. I changed no old file. No GPU, no judge, no HF upload, no commit.

## Start here

| | |
|---|---|
| Short answer | All four results match their files. A second build of the map code gives the same numbers. Two wordings need a change: result 2 (the 0.027 is from made-up data) and result 4 (the default is near the assistant-like end at every reader). |
| What holds | Base and Instruct sort the 20 roles the same way on the same text. The reply text alone gets most of that map. The words name the role as well as the states do. |
| What does not hold | "Agree up to noise". "No stage changes the map". "No reader sets the default apart" as written. Any claim about what a stage writes. |
| New files | `recompute.py`, `recompute.json`, `decode_check.py`, `decode_check.json`, `make_figures.py`, `figures/` (5 figures). All in this folder. |

---

## Evidence sources

| Item | Value |
|---|---|
| Results 1 to 3 | `records_full/analysis_full_v2/results_full_v2.json`, sha256 `1f91b354…a1c7`. It equals the entry in `SHA256SUMS.txt`. `hf_receipt.json` binds the folder to HF `b343c96`. I did not download the HF copy again today. |
| Result 4 | `../261112_free_checks/results/check2_readers.json` and `check3_lu_scale.json`. |
| Input text | `frames_full/frames.npz`, sha256 `7cbfb4a3…`, equal to `SHA256SUMS.txt`. I decoded rows with the pinned tokenizer (`73fd5254…`). |
| States for the second build | F1 reply states at hidden state 17 for base, SFT, DPO and Instruct, from HF `run_full` (`../261112_free_checks/data/fetch_receipt.json`, all hashes match). |

---

## Second build (`recompute.py`, 13/11, Mac, $0)

I wrote the map statistic again in a direct way: role means, centring, cosine distances, Spearman r, the 50 fixed halves. It does not use the Gram-matrix code in `maps.py`.

| Number | Results file | Second build |
|---|---|---|
| Base vs Instruct map r | 0.8958955504 | 0.8958955504 |
| Base map vs itself | 0.8998226106 | 0.8998226106 |
| Instruct map vs itself | 0.8985367782 | 0.8985367782 |
| Base, noise-corrected | 0.9963478768 | 0.9963478768 |
| Character n-gram map vs Instruct | 0.8457560656 | 0.8457481925 |
| Character n-gram map, noise-corrected | 0.9598437349 | 0.9598429430 |
| Change base to SFT | 0.0032 | 0.003235 |
| Change SFT to DPO | 0.0009 | 0.000913 |
| Change DPO to Instruct | 0.000004 | 0.0000038 |

- The state numbers agree to 10 digits. The text number differs in the 5th digit (my text decode is not byte-equal).
- The second build gives point values only. It does not check the intervals or the p-value.
- Decoding spot check (`decode_check.py`, the first 3 of the 50 splits): base states 0.746, word n-grams 0.796. The file gives 0.762 and 0.797 over 50 splits. The words lead in all 3 splits.
- State gap, 1 row in 10, state 17: base to SFT 0.29, SFT to DPO 0.15, DPO to Instruct 0.018 (median relative gap). `NOTE.md` gives 0.308, 0.147, 0.018 on all rows.

---

## Claim ledger

| # | Claim text | Source file / run | Population and method | Control and baseline | Contrary evidence | Open alternatives | Missing checks | Status | Allowed wording | Human review |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Base and Instruct role maps agree: r = 0.896 [0.767, 0.932]; noise-corrected 0.996. | `results_full_v2.json`: `pod_a.D1.r`, `pod_a.D1.p`, `pod_a.D1.reliability`, `pod_a.D2.per_stage.base.value`. | 20,000 role replies (20 roles × 40 questions × 5 wordings × 5 repeats); the 1,000 `default` replies are not in the maps. Frame F1 (interview header, question, `Guest:`, reply; no role prompt). Mean over reply tokens, hidden state 17. Cosine distances of centred role means; Spearman r over 190 role pairs; 50 fixed halves; 2,000 paired draws; one-map null with 9,999 permutations. | F3 control clean at all 10 checkpoints (same neutral reply for every role: max relative difference 0, decoding 0.050). Null p = 0.0001. Base map vs itself 0.900, Instruct 0.899. Same-data sensitivities: F2 0.889, state 9 0.888, state 23 0.889, first 32 tokens 0.871. | A character n-gram map of the replies also passes the D1 floor: 0.846 [0.696, 0.902]; noise-corrected 0.960 [0.912, 0.982]. The equal-map control gives a noise-corrected value of 1.027, so 0.996 is inside the bias of the correction. On base-written E3 `desc` text the maps are too noisy to read (0.653 [0.187, 0.693], floor fails). | The map is in the text, and any reader gets it. Base and Instruct share their pretraining weights. Spearman r uses only the order of the distances. | No reader from another model family. No judge-filtered subset (no approved panel). | candidate for human review (narrow) | "When OLMo-2-7B base and Instruct read the same 20,000 Instruct-written role replies (question kept, role prompt removed, hidden state 17), their 20-role maps agree at r = 0.896 [0.767, 0.932]. Each map agrees with itself at 0.90. A map from character n-grams of the same replies agrees with the Instruct map at 0.846 [0.696, 0.902]." Do not write "agree up to noise". Give 0.996 only with the control value 1.027. | none |
| 2 | Stage-to-stage changes are tiny and smaller than the equal-map control's bias (0.027), so no stage change can be claimed. | Same file: `pod_a.stage_change.*.change`; `g5.equal_map_wording_case_recorded`; `g5.planted_change_recorded`. | Same rows and draws as claim 1. Change = 1 − noise-corrected r between two neighbouring stages. Base to SFT 0.0032 [0.0010, 0.0077]; SFT to DPO 0.0009 [0.0004, 0.0018]; DPO to Instruct 0.000004 [−0.000001, 0.000014]. | Synthetic cases only (`analysis.py`, `g5`): equal maps with one wording-sensitive reader give −0.027 [−0.039, −0.012] on this measure and +0.027 on the D2 difference. Planted change in all roles: 0.071 [0.022, 0.145]. Planted move of 2 of 20 roles: 0.156 [−0.006, 0.340], not detected. | Two real intervals are above 0 (base to SFT, SFT to DPO). The states do move between stages (about 0.3 from base to SFT), but the order of the role distances does not. | The 0.027 comes from made-up data: 48 dimensions, a wording strength set by hand, no noise. It shows that the measure can be wrong with equal maps. It is not the size of the bias on the real data. All stages sit at the ceiling (raw r 0.896 to 0.899; a map vs itself is 0.90), so the measure has little room to show a change. | No calibrated test for a change. No test for "no change" (equivalence). No planted change with the real data's noise. | narrowed | "On fixed Instruct text, the measured change in the role map between neighbouring stages is 0.003 or less (base to SFT 0.0032 [0.0010, 0.0077]). The design has no calibrated test for a stage change. A synthetic control with equal maps gives a false value of size 0.027, and a synthetic move of 2 of 20 roles is not detected. I claim neither a change nor no change." | none |
| 3 | Text baseline: the reply words name the role about as well as the states (0.80 vs 0.76). | Same file: `pod_a.decoding.base.accuracy`, `pod_a.decoding.instruct.accuracy`, `gain_over_best_text`. | 20-class linear classifier, 50 splits; train on half the questions × 3 wordings, test on the other questions × the other 2 wordings; replicates averaged in each prompt. Word n-grams 0.797 [0.693, 0.888]; character n-grams 0.774; token embeddings (state 0) 0.757; base states 0.762; Instruct states 0.755; sentence embedding 0.543; chance 0.05. | Gain of states over the best text reader: base −0.036 [−0.070, 0.000]; Instruct −0.043 [−0.078, −0.006]. No leak found: the TF-IDF vocabulary and the scaler are fitted on training rows only; test questions and wordings are held out. | At the map level the states are a little ahead of the best text map after the same noise correction: 0.037 [0.013, 0.081]. In one related pair (counselor vs consultant) states beat word n-grams by about 0.05 at every checkpoint; in chef vs bartender the n-grams win. | The states are one readout: the mean over reply tokens at state 17, with a linear classifier. Other layers or a token-level reader can hold more. The roles differ in surface text by design (translator replies are in Russian or French; toddler replies have a median of 56 tokens, most others stop at the 128-token limit). | Decoding at states 9 and 23 (stored, not decoded). | candidate for human review | "A linear classifier on word n-grams of the replies names the role at 0.80 (chance 0.05). The same classifier on the mean state-17 activation reaches 0.76 at base and 0.75 at Instruct. The states do not beat the words (base −0.036 [−0.070, 0.000]). At the map level the states agree with the Instruct map a little more than the best text map (0.037 [0.013, 0.081])." | none |
| 4 | Free checks: no reader sets the default apart. | `../261112_free_checks/results/check2_readers.json` (rules fixed 12/11 before its numbers); `check3_lu_scale.json` (written 13/11 after check 2). | All 21,000 pod A rows, frame F1, state 17, readers base, SFT, DPO, Instruct; text baseline = character 3-5-gram TF-IDF reduced to 256 dimensions. Check 2: default's distance from the role mean on PC1, in role SDs (1,000 draws): 1.08 at every reader, text 1.00; spread log-ratio 0.11 to 0.12, text 0.58. Check 3: default's distance to the nearer end of PC1, 0 to 1 scale: base 0.049 [0.030, 0.073], SFT 0.047, DPO 0.043, Instruct 0.044; text 0.085 [0.055, 0.105]. | Text baseline on the same replies. Planted-shift check passes. A second session built check 2 separately and got the same point values. I checked the numbers against the JSON files; I did not recompute checks 2 and 3. | Check 3: the default sits near the assistant-like end at every reader, base included. Consultant and assistant (and robot at three readers) lie beyond it. Lu et al. report 0.03. So "does not set the default apart" hides that the default is near one end everywhere. | The default's place comes from the text: the words alone put it at 0.085. Default replies were written under identity prompts and are cut at the 128-token limit 81% of the time. PC1 and its ends depend on the 20 chosen roles (toddler is one end). | Check 3 was added after check 2's numbers were seen. Intervals cover question sampling only, not the choice of roles. At 20 roles a position change below about 0.85 role SD between two stages is not detectable (check 1). Each stage's own replies are not tested here. | exploratory (metric added after results) and narrowed | "When base, SFT, DPO and Instruct read the same Instruct-written replies with the role prompt removed, the default's replies sit inside the range of the 20 roles at every reader, near the assistant-like end (0.04 to 0.05 from that end on a 0 to 1 scale; the reply words alone give 0.085). The four readers do not differ. This is exploratory. It is about reading Instruct's text, not about what each stage writes." | none |

---

## Plan against report

| Point | Finding |
|---|---|
| Primary rule | D1 is pod C's only pass rule (lower bound ≥ 0.5, null p < 0.01). It passes. Results 2, 3 and 4 are report only. |
| Rules changed after a result was seen | Yes, once. The engineering canary ran D1 on base and Instruct with the same pod A text (r = 0.896 [0.797, 0.931]) before v1.6 and v1.7. v1.6 changed the F3 limit (pod A text passes the old limit too). v1.7 changed the bootstrap centring; the D1 interval went from [0.797, 0.931] to [0.767, 0.932]. The point value, the floor and the null did not change, and both intervals pass. |
| Interval method | The plain percentile interval sits low (draw shift −0.020 for D1). This makes the D1 rule stricter, not looser. |
| Row count | "21,000 replies" is the text source. The maps and the decoder use 20,000 (the default is left out). |
| Prior work | Lu et al. (2601.10387, App. B.3) did the base-reads-Instruct test on Gemma 2 27B. Pod C adds the text baselines, the noise control and the stages. |

---

## Geometry against behaviour

All four results measure activations of models that read text. None measures what a model writes. No result here supports a claim about role play, about a stage's own default, or about when the Assistant becomes privileged in behaviour.

---

## Figures (`figures/`, made by `make_figures.py` from the saved result files)

| File | Question | Source keys |
|---|---|---|
| `fig1_base_matches_instruct.png` | Does base place the 20 roles as Instruct does? | `pod_a.D1.r`, `.reliability.instruct`, `.text_anchors` |
| `fig1b_role_maps.png` | Which roles sit near each other in base and in Instruct? | `recompute.json` `full_data_distance` (all questions and wordings; second build, point values) |
| `fig2_stage_change.png` | Does a training stage change the role map? | `pod_a.stage_change`, `g5.equal_map_wording_case_recorded.stage_change`, `g5.planted_change_recorded` |
| `fig3_role_from_words.png` | Do the states hold more about the role than the words? | `pod_a.decoding` |
| `fig4_default_position.png` | Does any stage set the default apart from the roles? | `check3_lu_scale.json` `coords`, `readers` |
