# Instruct prompt-only control (12/11/2026)

This is the note for `261112_instruct_prompt_only`. The first part is the short version. The second part ("Run record") holds every step, file and number, for checking.

## Start here

| | |
|---|---|
| Question | In OLMo-2-7B Instruct, does one fixed neutral reply after the role prompt give the same role map as the roles' own replies? If it does, pod A's role map may be only a map of the prompts. |
| Result | The prompt alone gives a role map (r = 0.905 [0.829, 0.936]). It even decodes the role better than the replies do (0.991 against 0.918). But the reply map is not the prompt map. The two maps agree at 0.706, and the paired difference of 0.195 [0.066, 0.315] is above 0. So the replies add role structure beyond the prompt. |
| How much I trust it | The rules were fixed before the run. The environment check reproduced pod A's states (cosines 1.000). The recomputed reply map equals pod A's reported value (0.901). States 9 and 23 agree in direction. This is agent analysis and report only. I reviewed the inputs and each result myself on 13/11/2026 (see "Owner review"). No independent human has reviewed it. |
| What I do not know | Whether another neutral reply gives the same result. I used one fixed reply. The result is for Instruct only. Whether the added structure is more than the reply's words: a word-count map of the same replies agrees with the reply map at 0.83 (owner-review check). |
| Status (13/11/2026) | Done: the extraction on Modal (12/11), the analysis on my Mac (13/11), the HF copy (13/11) and my owner review (13/11). The owner-review check files are on HF and in the vault log (13/11). |

---

## What I did

1. The rules (THRESHOLDS v1.0) came first.
2. A smoke run of 32 prompts on Modal checked the environment against pod A's stored states.
3. The full run gave Instruct pod A's 4,200 prompts, each followed by the same fixed neutral reply. It took 41.7 s.
4. The analysis ran on my Mac on 13/11, with 2,000 bootstraps, 9,999 permutations and 50 halves.
5. The files went to HF and were checked.

---

## Results

All numbers use hidden state 17.

### The prompt alone gives a role map

| Map | Split-half r |
|---|---|
| Reply map (pod A's D2, recomputed) | 0.901 [0.797, 0.939] |
| Prompt-only map (M1) | 0.905 [0.829, 0.936], p 0.0001 |

- My rule for "the prompt alone gives a role map" is met.
- Role decoding from the prompt-only states is 0.991 [0.981, 0.998]. From the reply states it is 0.918 [0.879, 0.950].
- So the prompt alone carries the role strongly.

### The reply map is not the prompt map

| Measure | Value |
|---|---|
| Reply map against prompt-only map (M2) | 0.706 [0.541, 0.825] |
| D2 - M2, paired | 0.195 [0.066, 0.315] |

- The interval of D2 - M2 is above 0. By my rule that reads: "the replies add role structure beyond the prompt".
- States 9 and 23 agree in direction: 0.375 [0.157, 0.552] at state 9 and 0.151 [0.053, 0.243] at state 23.

---

## How much I trust this

- The environment check passed in the smoke and the full run: 8 pod A states were reproduced with cosines 1.000.
- The recomputed D2 reproduces pod A's reported 0.901.
- The control uses one fixed neutral reply.
- The C3 states have no sampling noise.
- All results are report only, and this is agent analysis. My own review of 13/11/2026 is in the next section. No independent human has reviewed it.

---

## Owner review (13/11/2026)

I went through the inputs and each result with an agent on 13/11/2026. The agent showed the evidence. The words in quotes and the decisions are mine. The files are in `review/owner_checks_261113/`.

### My decisions

| Step | What I saw | My words | Decision |
|---|---|---|---|
| Inputs | The exact text of 3 prompts with the fixed neutral reply, next to a real pod A reply | "I'm not understanding what is going on here." After a simpler explanation: "1" (go to the first result) | Seen |
| Result 1: the reply map repeats (0.901) | The recomputed value. The 50 splits run from 0.827 to 0.949. | "what are result 2, these ones you can explain fully but in simple plainspoken way (or as neel nanda)" | No explicit accept. I went on to result 2. |
| Result 2: the prompt-only map repeats (0.905) | The recomputed value. The 50 splits run from 0.839 to 0.946. One doubt: the wordings of a role share the role word. | "accept, go to result 3" | Accepted |
| Result 3: the two maps agree less (0.706) | The value, three open reasons, the related work and three free checks | "why is this the case?" and "I think it is important to know why if we are going to use it in our draft" | No explicit accept. I asked for the reason and for the checks below. |
| Result 4: the paired difference (0.195 [0.066, 0.315]) | The gap is above 0 in all 2,000 resamples and all 50 splits, at states 17, 9 and 23 | "Accept, go to 5", in reply to the question: Accept result 4 as "the gap is real, the cause is open"? | Accepted as "the gap is real, the cause is open" |
| Result 5: role decoding (0.991 against 0.918) | One decoder split, with the exact text of 7 test prompts and their real replies | "Prove this to me with an actual transcript", then "Accept, go on" | Accepted |
| The limit sentence in the draft | Draft v5, lines 95 and 102, and the open points | "1: add limit line" | Add one limit line on the word counts. Keep the rest. |

### The limit line for the draft

> A word-count map of the same replies agrees with the real-reply map at r = 0.83 [0.65, 0.89]. So the added structure may be only the reply's words.

This note does not change the draft. I chose the line against draft v5 (`../261029_stage_persona_plan/draft_post_thomas_v5_261113.md`). Draft v6 (`draft_post_thomas_v6_261113.md`, written later on 13/11 in the session that owns the draft) holds the line.

### The free checks I asked for ("Run free tests now")

The rules came before the numbers (`RULES.md`, 15:41 SAST). The checks ran on my Mac at $0. They are exploratory, report only and agent analysis.

| Check | Value | Reading by the rule |
|---|---|---|
| Word-count map against the reply map | 0.828 [0.654, 0.890] | The paired gap to 0.901 is 0.073 [0.039, 0.171], above 0: "the reply map holds structure that word counts do not carry" |
| State-0 map against the reply map | 0.795 [0.551, 0.880] | The paired gap is 0.105 [0.041, 0.290], above 0: the same reading for state 0 |
| Judge naming score against how far a role moves between the two maps | Spearman -0.023 (p 0.928) and +0.373 (p 0.114) | "no evidence for reason 2 here". The power is low with 20 roles. |

- The word-count map rebuilds most of the reply map: 0.83, against 0.90 for the reply map with itself and 0.71 for the prompt-only map.
- The word-count map repeats at 0.842 only. So most of the 0.073 gap may be noise in the word-count map (post hoc).
- The map describes the replies. It does not prove that the model holds a role inside. A causal test such as steering can do that.

### Still open

- Results 1 and 3 have no explicit accept from me.
- Another fixed neutral reply is not tested. A separate session started on 13/11 to plan that run. It needs my go before any GPU use.
- Draft v6 still says that the check files are not on HF. They went to HF and into the vault log on 13/11 (my words: "Yes, both").
- The related-work papers behind the literature answer were not read in full.
- No independent human has reviewed this.

---

## Words used here

| Word | Meaning |
|---|---|
| Pod A | My run `261029_instruct_persona_map`: OLMo-2-7B Instruct replies to role prompts, with their stored states. |
| Role map | The table of distances between the role vectors. |
| Reply map | The role map from the states of the roles' own replies (pod A). |
| Prompt-only map | The role map from the states of one fixed neutral reply after each role prompt. |
| C3 | The name of this control in pod B: the full prompt plus one fixed neutral text in place of the reply. |
| Split-half r | The correlation of a map from one half of the questions and wordings with the map from the other half. |
| D2 | Pod A's rule that the role map repeats. Here it also names the split-half r of the reply map. |
| M1 | The split-half r of the prompt-only map. |
| M2 | The agreement between the reply map from one half and the prompt-only map from the other half. |
| M3 | Role decoding: a linear decoder predicts the role from a state. |
| State 17 | Hidden state 17, pod A's primary state. |
| State 0 | Hidden state 0: the token embeddings before any layer. |
| Word-count map | The role map from TF-IDF word counts of the reply text. It uses no model state. |
| Environment check | Before the run, the code pools 8 of pod A's real replies again and compares them with the stored states. |
| HF | The private Hugging Face dataset `brend0nc/manifold-persona-experiment-artifacts` that keeps my run files. |

---

# Run record

Everything below is the detailed record. I only need it to check a step, a file or a number.

Rules: `THRESHOLDS.md` v1.0. Code: `extract_c3.py`, `analysis_c3.py`, tests `test_extract_c3.py` (5 pass).

## 1. Steps

| Step | Where | State |
|---|---|---|
| Smoke, 32 prompts | Modal A100, app `ap-5DURimmcAMRRVBAV6O6xMg` | Environment check: 8 pod A states reproduced, cosines 1.000 |
| Full, 4,200 prompts | Modal A100, app `ap-2wzS1GUdRmDRnBUYUZVGAM` | Done 12/11 in 41.7 s; cosines 1.000; states copied to `run_c3_full/` (checksums OK) |
| Analysis (M1-M3) | This Mac, `analysis_c3.py` (2,000 boots, 9,999 permutations, 50 halves) | Done 13/11: `results_full/c3_results.json`, log `analysis_full.log` |

## 2. HF copy (13/11/2026)

Uploaded from the Modal volume in one commit and checked (SHA-256 and size of all 57 files match): `brend0nc/manifold-persona-experiment-artifacts` revision `7e497190b03a56448f39306acd10b9550bdef9b7`. Receipt: `../261112_modal_gpu/hf_receipt_261113.json`. Uploader: `../261112_modal_gpu/hf_upload.py` (Modal secret `hf-write`).

Dataset folders: `experiments/q1_emergence/261112_instruct_prompt_only/run_c3_full/` and `run_c3_smoke/`.

## 3. Results (state 17; states 9 and 23 agree in direction)

Agent analysis, report-only. Owner review on 13/11/2026: section 4. No independent human review.

| Measure | Value | Rule outcome |
|---|---|---|
| D2, reply map split-half r (recomputed; pod A reported 0.901) | 0.901 [0.797, 0.939] | Check: reproduces pod A |
| M1, prompt-only (C3) map split-half r | 0.905 [0.829, 0.936], p 0.0001 | "The prompt alone gives a role map": yes |
| M2, reply map vs C3 map | 0.706 [0.541, 0.825] | |
| D2 - M2, paired | 0.195 [0.066, 0.315] | Above 0: "the replies add role structure beyond the prompt" |
| M3, role decoding from C3 states | 0.991 [0.981, 0.998] | |
| M3, role decoding from reply states | 0.918 [0.879, 0.950] | |

- State 9: M1 0.827, D2 0.890, M2 0.515, D2 - M2 0.375 [0.157, 0.552]. State 23: M1 0.885, D2 0.901, M2 0.750, D2 - M2 0.151 [0.053, 0.243].
- Reading for the draft limit ("this may be a map of the prompts"): the prompt alone carries the role strongly (it decodes the role better than the replies do), but the reply map is not the prompt map; the replies add role structure that the prompt-only map does not have.
- Limits: one fixed neutral reply; C3 states have no sampling noise; report-only; Instruct only.

## 4. Owner review record (13/11/2026)

Folder: `review/owner_checks_261113/`. The review session made no Git commit.

HF copy (13/11/2026, 19:02 SAST; my words: "Yes, both"): `brend0nc/manifold-persona-experiment-artifacts` revision `625e9cf3d19c2f545fc92d2b032ab0ebc36f39b3`, dataset folder `experiments/q1_emergence/261112_instruct_prompt_only/review/owner_checks_261113/`. One commit with 11 files (70,550 bytes). The SHA-256 and size of all 11 files match. Receipt: `hf_receipt_owner_checks_261113.json`. Uploader: `hf_upload.py` (the local HF login).

Vault log (13/11/2026): `Weeks/2026-W46.md`, section "Fri 13 Nov (session 00b31485, my review of the Instruct prompt-only control)", and one row in `Reference/Experiment index.md`. The lint shows 0 errors on both pages.

| File | What it holds |
|---|---|
| `RULES.md` | The rules for the three free checks, written at 15:41 SAST before any number |
| `checks.py`, `results.json`, `run.log` | The three checks (2,000 draws, 50 halves). Command, from that folder: `.venv/bin/python -I checks.py` |
| `RESULTS.md` | All check values, the post hoc notes, the result 4 counts and the result 5 transcript note |
| `result4_view.py`, `result4_view.json` | D2 - M2 for each resample and each split at states 17, 9 and 23 |
| `result5_transcript.py`, `result5_transcript.json`, `result5_transcript.md` | Decoder split 0 at state 17, with the exact text of 7 test prompts (fixed seed 20261113) |
| `hf_upload.py`, `hf_receipt_owner_checks_261113.json` | The HF upload with its check, and the receipt (the receipt is in Git only) |

Numbers shown in the review that section 3 does not hold:

- Inputs: the prompt ids of the 3 shown C3 examples equal pod A's. The text was decoded offline with the tokenizer of `allenai/OLMo-2-1124-7B-Instruct` at revision `470b1fba1ae01581f270116362ee4aa1b97f4c84`.
- Result 1: the 50 splits of D2 run from 0.827 to 0.949.
- Result 2: the 50 splits of M1 run from 0.839 to 0.946. The 99th percentile of the null is 0.200.
- Result 4: D2 - M2 is above 0 in 2,000 of 2,000 resamples and in 50 of 50 splits, at states 17, 9 and 23. The smallest split gaps are 0.156, 0.306 and 0.124.
- Result 5, split 0 of 50: prompt-only 0.993, reply 0.875 (the 50-split means are 0.991 and 0.918). Of 800 test prompts: both readers right 700; only the prompt-only reader right 94; only the reply reader right 0; both wrong 6. The reply reader is always right for toddler, grandparent, cynic, narcissist and pirate. It is weakest for counselor (0.60) and for consultant, chef, criminal and optimist (0.72 each).
- More map agreements from the checks: word counts with word counts 0.842 [0.659, 0.901]; state 0 with state 0 0.879 [0.730, 0.932]; prompt-only with word counts 0.624 [0.449, 0.759]; prompt-only with state 0 0.461 [0.229, 0.656]; word counts with state 0 0.781 [0.568, 0.868].

Related work shown for result 3. The agent read abstracts, key passages and a third of one paper, not the full papers:

- Rahman and Desai (arXiv 2607.26389): fixed tokens show about a third of the shift (r = 0.69); TF-IDF reaches AUC 0.98 against 0.93 for the projection.
- "A Formal Theory of Persona Selection" (ICLR 2027 submission), footnote: it uses the final prompt token "because response-averaged activations track the variants realized on that turn rather than the underlying belief".
- Chen et al. (persona vectors) and Lu et al. (Assistant Axis) filter or judge the replies before they average. They show roles inside the model with steering or activation capping, which are causal tests.
- Frising and Balcells (arXiv 2512.17639): the directions from prompt tokens and from generated tokens differ.
- My literature note of 5 Nov has the row "Q2 Role map from own replies against fixed text | Not found".

My words on 13/11/2026, in order:

1. "I'm not understanding what is going on here."
2. "1"
3. "what are result 2, these ones you can explain fully but in simple plainspoken way (or as neel nanda)"
4. "In one sentence what does this result mean and what is it saying?"
5. "accept, go to result 3"
6. "why is this the case?"
7. "I think it is important to know why if we are going to use it in our draft, what is our three reasons that are open ?"
8. "Before the free tests, do we have relate works or literatures already giving us our answers here?"
9. "Run free tests now"
10. "explain to me these results in a single sentence"
11. "IS this not contradictory to current related work literature: so it does not yet prove that the model holds a role inside.?"
12. "Why would this be helpful for the post ? if its not a casual test"
13. "3" (go to results 4 and 5 first, then decide about the post)
14. "Accept, go to 5"
15. "what does result 5 say?"
16. "Prove this to me with an actual transcript"
17. "Accept, go on"
18. "1: add limit line"
19. "Yes, both" (in reply to the question: Copy the check files to HF and log them in the vault?)
