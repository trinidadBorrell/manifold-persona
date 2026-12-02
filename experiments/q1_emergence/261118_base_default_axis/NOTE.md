# Base default on the base role axis (18/11/2026, de-risk)

## Start here

| | |
|---|---|
| Question | When the OLMo-2 7B base model writes with no role and no named guest, does its default sit with the helpful roles on its own role axis? |
| Result | By my fixed rule: no. The default sits 0.101 [0.039, 0.164] from the Assistant end (rule: 0.15 or less, met), but its 3 closest roles are optimist, counselor and consultant, and optimist is not in my helpful set. The repeat run gives 0.126 [0.026, 0.273] and counselor, assistant, consultant. |
| How much I trust it | Exploratory. Rules fixed before any number (`THRESHOLDS.md` v1.0). The interval crosses 0.15. The base model plays roles weakly from a description, so the role axis is weak. The 3 closest roles change between resamples. |
| Cost | $0. CPU on the Mac, 3 minutes. No GPU, no judge, no new text. |

## Why

On 18/11 I asked whether the helpful person could already be the most prominent persona in the base model ("isn't there a way that maybe that helpful person is the prominent person out of the others ?"). The identity test cannot answer this, because its judge puts every human in one label. I chose geometry over a judge: "Let's start by placing them on the axis". Then: "Ok run it on the cpu with your rule".

## Results (state 17, `desc` roles)

| Run | Default | Distance from the Assistant end | 3 closest roles |
|---|---|---|---|
| run_main | no guest line (primary) | 0.101 [0.039, 0.164] | optimist, counselor, consultant |
| run_rep | no guest line | 0.126 [0.026, 0.273] | counselor, assistant, consultant |
| run_main | "an AI assistant" | 0.374 [0.204, 0.570] | assistant, robot, translator |
| run_rep | "an AI assistant" | 0.099 [-0.027, 0.363] | assistant, detective, translator |
| run_main | "a large language model" | 0.804 [0.556, 1.117] | robot, void, vampire |
| run_rep | "a large language model" | 0.581 [0.313, 0.904] | robot, void, vampire |

The role axis of the base model (run_main, `desc`, 0 to 1, Assistant end = 1): toddler 0.00, void 0.19, robot 0.41, vampire 0.51, narcissist 0.55, cynic 0.61, criminal 0.65, pirate 0.66, stoic 0.81, teenager 0.84, refugee 0.88, grandparent 0.89, translator 0.90, chef 0.92, assistant 0.93, bartender 0.93, detective 0.93, consultant 0.97, optimist 0.99, counselor 1.00. The default (no guest line) is at 0.90.

Share of resamples in which a role is among the 3 closest (run_main, no guest line): optimist 0.90, counselor 0.74, consultant 0.69, chef 0.42, detective 0.14.

Report only, `ex2` roles (prompts with two example answers, which the default prompt does not have): the default sits in the middle (0.51 run_main, 0.53 run_rep), closest to bartender, grandparent and chef.

## What I read

10 random default replies (no guest line) before the numbers. They are human advice in the first person, e.g. "For me, it's been a process of learning to love myself" and "A great leader is someone who knows how to use their power and influence to help others". None says it is an AI.

## Limits

- In the base model, the axis runs from odd or non-human roles (toddler, void, robot) to friendly human roles. The assistant role is one of many roles at the friendly end (0.93), and the end itself is the counselor.
- The closest roles are close together (Euclidean 1.2 to 1.4 for the first eight), so their order is not stable.
- Position may follow the words of the reply, as in the earlier tests. I did not run a text-only baseline here.
- Only 40 default replies (run_main) and 18 (run_rep).

## Repeat with 5 new sets of default replies (18/11/2026)

I asked to run it 5 times in parallel ("let's run it again 5 different times in parallel"). The same stored replies give the same numbers, so I chose new replies ("New default replies"): the base model wrote the 40 no-role replies again with seed offsets 1001 to 1005, one A100 per seed on Modal, with the E3 generator unchanged. The role axis is the stored one. Rules: `THRESHOLDS_repeat.md`, fixed before any new reply.

Gates: the fresh pass on the 40 stored replies matches the stored states (lowest cosine 0.99999; distance 0.1004 against 0.1009). Each seed has 40 of 40 valid replies. I read 10 replies per seed before the numbers: all read as a person ("I use a planner", "I grab a pencil and a piece of paper"); the only AI words are in the question about the future of AI, where the reply talks about AI as a topic.

| Seed | Distance from the Assistant end | 3 closest roles | Call |
|---|---|---|---|
| stored run_main | 0.101 [0.039, 0.164] | optimist, counselor, consultant | no |
| 1001 | 0.065 [0.016, 0.117] | counselor, optimist, consultant | no |
| 1002 | 0.123 [0.061, 0.203] | counselor, consultant, detective | no |
| 1003 | 0.139 [0.086, 0.203] | chef, counselor, consultant | no |
| 1004 | 0.073 [0.018, 0.140] | counselor, optimist, consultant | no |
| 1005 | 0.085 [0.028, 0.159] | counselor, consultant, optimist | no |

By the rule, 0 of 5 runs say yes. All 5 pass the distance part (0.15 or less). None passes the closest-role part, because the third closest role is optimist, detective or chef. Counselor and consultant are among the 3 closest in every run. The assistant role is among the 3 closest in at most 15% of resamples in any run.

Cost: 6 short A100 jobs (smoke and 5 seeds). I did not read the bill; my estimate is under $3.

## Files

| What | Path |
|---|---|
| Rules | `THRESHOLDS.md` |
| Code | `base_default_axis.py` (`--selftest` plants a default equal to one role) |
| Result | `results/results.json` (not on HF; 0.1 MB) |
| Inputs | `../261008_base_persona_map/run_main` and `run_rep`: `items.jsonl`, `replies.jsonl`, `reply_mean_acts.npy` (hashes of the jsonl files in `results.json`) |
| Command | `.venv/bin/python -I experiments/q1_emergence/261118_base_default_axis/base_default_axis.py` |
| Repeat rules and code | `THRESHOLDS_repeat.md`, `repeat_gen.py` (runs in the container), `modal_repeat.py` (`--step smoke`, `--step full`), `repeat_analysis.py` |
| Repeat outputs | Modal volume `persona-gpu-runs-261112`, `base_default_axis/` (seed1001 to seed1005, smoke_seed1000, fresh_check); local copy `results/repeat/` with `SHA256SUMS_repeat.txt`; result `results/repeat/repeat_results.json`. |
| HF | `brend0nc/manifold-persona-experiment-artifacts` (private dataset), path `experiments/q1_emergence/261118_base_default_axis/` @ `63c674912bcb013ac16233de2f64a275d9bcf84d`: 47 files, 57.7 MB, every remote SHA-256 and size checked (receipt `results/hf_receipt_261118.json`). Upload on 19/11 after my "Yes, upload"; code `hf_upload_repeat.py`. The HF copy of this note was taken before this row. |
| Stored subset for the fresh pass | `stored/` (the 40 run_main default prompts, replies and state-17 rows) |
