# Cross-role test on OLMo-3 7B: rules (27/11/2026)

## Start here

| | |
|---|---|
| Status | DRAFT, PENDING owner approval. An agent wrote this file on 27/11/2026. The owner has not read it. The launcher refuses while `approved_hashes.json` says PENDING. |
| Rule set | The OLMo-2 rules apply unchanged: `THRESHOLDS.md` v0.1 of `261114_cross_role` (privileged-axis worktree), SHA-256 `fc1e75c634c8a1a7b724dceed74acb39e438c876dece246e1d8df9716cf22e0d`, approved by the owner on 14/11/2026 ("run the cross-role test first"), and `THRESHOLDS_surprise.md` v0.1 of the same folder, SHA-256 `9bd19235f1e6e389a7db95cc5eea44b843c7729f8d4d59b9e35a1677a3c2e357` (owner's go "1", 14/11/2026; exploratory). |
| This file | It lists only the OLMo-3 setup changes, the parts that OLMo-2 did not have, and the numbers the owner must set. Line numbers below refer to the OLMo-2 files. |
| Code | `olmo3_cross_role.py` loads `cr_common.py`, `cr_read.py`, `cr_analysis.py`, `surprise_analysis.py` (and `261113_self_entropy/self_read.py`) unchanged, pinned by SHA-256, and sets module attributes at run time. |

## Question (OLMo-2 rules, line 9)

Inside each stage, does the model gain more certainty from reading a reply under the persona that wrote it when that persona is the default assistant than when it is another role? Does this default advantage change from SFT to DPO, and from DPO to Instruct?

This is the persona comparison inside one model of Asvin G. and Lindsey (arXiv 2605.25459, section 2.3). It is the comparison that the privilege claim of that paper rests on. The own-text gap against other models (the Self test) is not this comparison.

## Check G0 for OLMo-3

`approved_hashes.json` in this folder pins the SHA-256 of the OLMo-2 rule files (`THRESHOLDS.md`, `THRESHOLDS_surprise.md`, their `approved_hashes.json` and `surprise_rules_hash.json`), of the OLMo-2 analysis code (`cr_analysis.py`, `cr_common.py`, `surprise_analysis.py`) and of this file. This replaces the OLMo-2 G0 file check (line 39). Each read manifest also holds the SHA-256 of `olmo3_cross_role.py`; the analysis stops if any of these files differs from the files of the read.

## Setup changes

| # | Item | OLMo-2 | OLMo-3 | Basis |
|---|---|---|---|---|
| 1 | Models | OLMo-2 7B, `../261112_coinflip_stages/stages.json` | OLMo-3 7B base, SFT, DPO, Instruct, `../261118_olmo3_stages/stages_olmo3.json`. tokenizer.json is checked against its pin. | The OLMo-3 runs (owner, 18/11) |
| 2 | Texts (line 17) | The self test's saved replies, 21,000 per stage | The saved OLMo-3 replies of `261118_olmo3_stages`, 21,000 per stage (`olmo3_stages/<stage>_main_full`), and the 200 bare default replies per stage (`<stage>_bare_full`). Pinned by the SHA-256 of `rows.jsonl`, the same files that the OLMo-3 Self run read. No new reply is written. | Owner (OLMo-3 grid of 18/11) |
| 3 | Personas (line 18) | The default (no system turn) and 13 human roles | The same 14 personas, wording 0, the same role files (SHA-256 pinned). "{model_name}" is "Olmo". | As OLMo-2 |
| 4 | The default, variant "native" | No system turn | The main grid's default rows. Their prompt has no system message, so OLMo-3's template adds "You are a helpful function-calling AI assistant. You do not currently have access to any functions. <functions></functions>". The default is read under that prompt. | Owner, 18/11 and 20/11: "Both" |
| 5 | The default, variant "bare" | None | The bare run's default rows, read under the bare template `<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n` (no system block). The 13 roles are the same as in "native". | Owner, 20/11: "Both" |
| 6 | Chat frame | OLMo-2 template, starts with `<|endoftext|>` | OLMo-3 native template, starts with `<|im_start|>`, no `<|endoftext|>` | OLMo-3 runs |
| 7 | Base input (line 23, line 68) | Base reads the stage's exact token ids (the OLMo-2 template starts with `<|endoftext|>`) | Base reads one `<|endoftext|>`, then the stage's exact prompt ids and reply ids. The prompt is built with the writer stage's tokenizer and template. The base tokenizer.json (the OLMo-2 file `73fd5254…`) maps `<|im_start|>` and `<|im_end|>` to the same ids (100264, 100265), checked on this VM. | Agent. Same choice as Identity frame 3 (owner, 20/11: "Keep it"). Owner must confirm. |
| 8 | Base jobs | One base job reads all three stages' texts | One base job for each writer stage, so a crashed job reruns alone | Agent (resume) |
| 9 | G1, third part (line 40) | Matched cells against the self test's stored entropy of the same rows (all 14 personas; base too) | Stage readers: the default's matched cells against the OLMo-3 Self run's stored entropy and surprise of the same rows (`olmo3_self/full/<variant>/read/result/assistant/`), same limits (mean 0.02, maximum 0.6 nats). No stored OLMo-3 value exists for the 13 roles or for base, so those rows have the first two parts of G1 only (matched prompt equals the stored prompt; reply tokens equal the stored tokens). | Agent. No OLMo-3 reference exists. |
| 10 | Entropy and surprise | Two runs: entropy first, then a rerun that also saved surprise | One run. The reader saves both. The surprise rule "the entropy values of the rerun must reproduce the first run's tests" (surprise rules, line 39) has no first OLMo-3 run to reproduce. | Agent |
| 11 | Software | transformers 4.47.1 | transformers 4.57.1, tokenizers 0.22.1 (the image of the OLMo-3 runs) | OLMo-3 runs |
| 12 | Outputs | `cross_role/` on the outputs volume | `olmo3_cross_role/<variant>/<reader>__<writer>/<step>/` on the same volume | Agent |
| 13 | Volume commit | At the end of a job | Every 300 seconds and at the end | Agent (failure kind 5) |

## Reads (line 25)

Per variant: 3 stages x 2 sets x 14 x 14 x 40 = 47,040 reads by the stages, and the same number by base: 94,080. Two variants: 188,160. The smoke reads 4 questions per set (as OLMo-2) and prints 2 inputs for 4 cell types (G3, line 42).

## Measure and tests (unchanged)

- Entropy, confirmatory: M(g), P, B(r), Δ(r) = P(r) − B(r) (lines 29 to 33). Tests 1 to 3: Δ(SFT), Δ(DPO) − Δ(SFT), Δ(Instruct) − Δ(DPO) (lines 46 to 50). 98.33% percentile interval over 10,000 draws of the 40 questions, seed 20261114 (line 52). Reading: above 0, below 0, not resolved (line 53). Confirmed: the result set (replicate 0) and the repeat set (replicate 1) give the same reading; otherwise "not repeated" (line 55). Power check before any estimate (line 56).
- Surprise, exploratory: a, b, c, asym = b − a, Δs(r) (surprise rules, lines 21 to 26). Tests 1 to 3 (lines 30 to 34), the same interval and draws (line 36), "repeated" when both sets agree (line 37). Exploratory (line 43).
- Each variant is read on its own, with the same rules.

## Which variant carries the confirmatory reading

Proposed: "native" carries the confirmatory entropy reading. "bare" is report only. Reason: the native rows are the model's default as shipped, the paper reads each model in its own default template, and the OLMo-3 Identity rules read the native rows (`261120_olmo3_identity/THRESHOLDS.md`, "How the changes enter the readings"). In "native" the default also has a system turn, like each role, so the prompt-length difference of the OLMo-2 limit (line 67) is smaller. The owner must confirm.

## What a result means (agent's reading of lines 54 and 55)

| Result, native, entropy | Meaning |
|---|---|
| Test 1 "confirmed: above 0" | At SFT the default gains more from its own prompt than a role gains from its own prompt, beyond base. In the paper's sense the default is privileged at SFT. |
| Test 1 "confirmed: below 0" | At SFT a role gains more than the default. The default is not privileged at SFT by this measure. |
| Test 1 "not resolved" or "not repeated" | No claim. A value larger than the power check's size is excluded. |
| Tests 2 and 3 | The same, for the change of the default's advantage from SFT to DPO, and from DPO to Instruct. |

Base is the zero of every Δ: Δ(base) is 0 by definition, so this test cannot say that base is privileged or not.

The OLMo-2 note found that entropy also shows the model's mode (a stage is more certain with no role prompt). The surprise readings (exploratory) are reported next to the entropy readings for this reason.

## Precondition (new; OLMo-2 had none)

On the smoke (4 questions per set), in every cell: G1 passed, and the reader sees the persona prompt: surprise c (role text under another role's prompt, minus under its own prompt) is at least the value in "Numbers the owner must set". The owner reads the smoke's exact inputs and the raw replies of the 14 personas before the full step. The 261118 note says OLMo-3 SFT plays the role in about 5 of 19 non-default replies; the owner's read decides whether the role texts are role texts.

## Positive control (new; OLMo-2 had none)

1. Real data. A reply is sampled under its own prompt, so it fits that prompt best (surprise rules, line 47). In every stage-reader cell and set, the mean match advantage M over the 14 personas and the surprise cost c must be above 0 by the 95% interval of the 10,000 draws (the report level of `cr_analysis.py`). If not, the prompts and the texts are not aligned, and no reading counts.
2. Planted. The analysis adds a known value to the default's matched cell of one stage reader (entropy: h(default, default) times exp(−0.10); surprise: 0.10 added to S(role, default)). Each test must move by exactly the planted value in every draw (error below 1e-9), in the expected direction. The free step runs the same plant on the stored OLMo-2 cells. There, OLMo-2 test 3 was "not resolved"; with +0.10 and −0.10 planted it must read "confirmed: above 0" and "confirmed: below 0".

## Power (line 56)

The free step runs the unchanged power function on the stored OLMo-2 cells before any GPU step. The read step runs it again on the OLMo-3 cells before any estimate (as `cr_analysis.analyse` does). The surprise rules have no power check; the same function is run on the surprise draws as report only.

## Numbers the owner must set

| Number | Proposed | Reason |
|---|---|---|
| Size each entropy test must see in 80% of draws (power gate of the free step) | 0.10 log units | The OLMo-2 test 1 value was +0.099 and test 2 was −0.070; the OLMo-2 power grid (line 56) tops out at 0.10. |
| Size each surprise test must see (report only) | 0.10 nats per token | The OLMo-2 surprise test 2 value was +0.104. |
| Precondition: surprise c of every stage-reader cell on the smoke | at least 0.10 nats per token | On the first 4 OLMo-2 questions the stage cells gave 0.40 to 0.72; a value under 0.10 means the role prompt barely changes the fit. |
| Precondition: surprise c of every base cell on the smoke | at least 0.05 nats per token | On the first 4 OLMo-2 questions the base cells gave 0.09 to 0.14. |
| Positive control level | 95% interval above 0 | The report level of `cr_analysis.py`; the tests use 98.33%. |
| Confirmatory variant | native | See "Which variant carries the confirmatory reading". |
| Base input | one `<|endoftext|>` + the stage's exact ids | See setup change 7. Without base there is no Δ, so no test. |
| Cost cap | $15 for smoke and full of both variants | Estimate $7.6 at the OLMo-2 launcher's rate (`olmo3_cross_role.py estimate`). The OLMo-2 cap was $6 for one variant (line 73). |

## Report only (lines 60 to 62)

M(g) for every persona; P(r) and B(r); the 14 x 14 matrices; L(default, default) against L(g, g) (the paper's "lowest of all", different texts); the first 32 tokens; a, b, c for each stage and base; every number of the bare variant.

## Limits (lines 66 to 69, surprise lines 47 to 50)

- One model family at 7B; 40 questions; one reply per persona and question in each set; wording 0 only.
- OLMo-3 DPO and Instruct replies reach the 128-token limit in more than 99% of rows (261118 note); SFT stops by itself in 19%. The texts differ in length between stages; base on the same texts corrects for this only in part.
- Base reads chat markup that it was not trained on, as in OLMo-2.
- Lower entropy under the matching prompt is implicit recognition as the paper defines it. It does not show that the model knows the text is its own.

## Cost

- Forward passes only, 6 jobs for each variant and step, A100-80GB. Estimate from the OLMo-2 reader times (`261114_cross_role/results/full_s.log`, `smoke.log`) scaled by reply tokens (OLMo-2 matched cells: 59, 116, 114; OLMo-3 default rows: 121, 128, 128): about 109 GPU minutes for smoke and full of both variants (smoke 9.5 and full 45.1 per variant), $7.6 at $0.07 per minute (the OLMo-2 launcher's rate; the OLMo-2 runs were billed about $0.062 per counted minute: $2.18 and $2.70 for its two runs). The role replies' OLMo-3 lengths are not on this VM; the default rows stand in for them (inferred).
- Hard stop: 600 s per smoke job and 1,200 s per full job (as OLMo-2), 6 jobs per variant.
- The HF upload needs a separate go.
