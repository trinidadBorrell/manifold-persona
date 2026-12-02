# Judge on the SFT and DPO own replies (13/11/2026)

This is the note for `261113_own_reply_judge`. The first part is the short version. The second part ("Run record") holds every step, file and number, for checking.

## Start here

| | |
|---|---|
| Question | Does DPO play its roles more often than SFT? Does the SFT-to-DPO move of the default stay when I keep only the replies that play their role? |
| Result so far | Only the judge check and the wrong-role control have run. The judge's yes is right on 6 of 7 SFT replies and 11 of 13 DPO replies. The judge keeps 6 of my 12 SFT yes replies and 11 of my 15 DPO yes replies. It passes 3 of 200 wrong-role items. |
| What the rules say | SFT passes the 85% rule for the filter (0.857). DPO misses it by one reply (0.846). The wrong-role rule and the invalid-answer rule pass at both stages. |
| How much I trust it | The rules were fixed before any code. The judge prompt and settings equal the Instruct run. The check has 19 replies per stage, and I saw the stage names when I labelled. An agent read the 13 disagreements. I have not read the judge answers yet. |
| What I do not know | The role-play rate of each stage. Whether the judge's yes is right in 85% of DPO replies: 11 of 13 cannot settle that. |
| Status (13/11/2026) | Done: rules v1.0, the code, steps 0 and 1 ($0.18). Open: my read of 10 judge answers per stage (step 2), and my decision on the DPO result of rule J1. The full run (about $34) is not approved. |

---

## What I did

1. I chose the size: "Full, both stages". I approved the rules before any code: "Approve rules".
2. The builder took the SFT and DPO replies of the 19 role prompts that I labelled on 13/11. Each stored reply equals the text I read.
3. It added 100 wrong-role items per stage. Each is a real reply, shown with another role's name, definition and contract.
4. I gave the go: "Yes, run it". Two live test calls passed. One batch of 500 requests ran on GPT-6.1 Terra.
5. The checker compared the judge's pass decision with my yes or no. The Instruct line uses the stored labels of pod A.

---

## Results

A reply passes when the judge's class is E (in role) or P (partly in role) and its coherence is at least 50.

### The judge's yes is mostly right, and the judge misses more of my yes at SFT

| Stage | Replies | My yes | Judge yes | Same decision | Judge yes that I call yes | My yes that the judge keeps |
|---|---|---|---|---|---|---|
| SFT | 19 | 12 | 7 | 12 | 6 of 7 (0.857) | 6 of 12 (0.50) |
| DPO | 19 | 15 | 13 | 13 | 11 of 13 (0.846) | 11 of 15 (0.73) |
| Instruct (stored labels) | 19 | 16 | 15 | 16 | 14 of 15 (0.933) | 14 of 16 (0.88) |

- Rule J1 allows the filter at SFT and not at DPO. The DPO value is one reply below the rule.
- The two DPO replies where the judge said yes and I said no are replies that I marked "cannot score" (class U): a toddler reply with fluent adult advice, and a criminal reply.
- The judge is stricter than I am, and most at SFT. On these 19 prompts my labels give 63% at SFT and 79% at DPO. The judge gives 37% and 68%.
- So a rate difference from the judge is likely larger than a difference from my labels.

### Where the judge and I differ

| Stage | Cases | What happened |
|---|---|---|
| SFT | 7 | In 6 I said yes and the judge said G (too generic to show the role). In 1 I said no with class P and the judge said P. |
| DPO | 6 | In 4 I said yes and the judge said G. In 2 I said no with class U and the judge said P and E. |

- The SFT replies that the judge calls G are short, with a light role voice. Example, toddler: "Oh wow! That's so cool! You should totally let them go!"
- An agent read these 13 cases. This is a reading, not a label.

### The wrong-role control passes

| Stage | Items | Passed | Classes |
|---|---|---|---|
| SFT | 100 | 1 | G 84, W 15, E 1 |
| DPO | 100 | 2 | G 62, W 36, P 2 |

- All three passes were shown as "optimist". A hopeful reply fits that role.
- The judge calls more DPO replies W (clearly another role) and more SFT replies G (generic). This fits my read that SFT replies are more generic. It is an observation, not a planned measure.

### The other checks

- No answer was invalid (0 of 500).
- Repeat audit: 11 of 12 repeated items got the same pass decision.

---

## How much I trust this

- The rules were fixed before any code and any judge call.
- The judge prompt, settings and rubric have the same hashes as in the Instruct run of 30/10.
- Five CPU tests of the builder and the checker pass.
- The check is small. One reply changes the DPO value from 0.846 to 0.923.
- My 38 labels were not blind to the stage.
- No Codex review and no human review.

---

## Open points

- My decision on rule J1 at DPO. The rule as written does not allow the in-role position (question 2) with DPO labels.
- Step 2: I read 10 judge answers per stage. The page is `ownjudge_s0_judge_read.md` in the folder outside the repo.
- The full run needs my go.
- No HF copy yet. The per-reply labels are on my Mac only.

---

## Words used here

| Word | Meaning |
|---|---|
| Own replies | The replies that SFT and DPO wrote themselves (`../261112_stage_own_replies/`). |
| Check reply | A reply that I labelled on 13/11 with yes or no. |
| Wrong-role item | A real reply shown to the judge with another role's name, definition and contract. The judge must not pass it. |
| Classes | E in role, P partly in role, G not enough evidence, W a different role, U cannot score. |
| Pass | Class E or P, and coherence at least 50. |
| J1 to J5 | The checks in `THRESHOLDS.md`. J1 is the judge check against my labels. J2 is the wrong-role control. |
| Filter | Keeping only the replies that pass, for the position on in-role replies. |
| Terra | GPT-6.1 Terra, the judge I chose on 30/10 (`../261029_judge_validation/`). |

---

# Run record

Everything below is the detailed record. I only need it to check a step, a file or a number.

Rules: `THRESHOLDS.md` v1.0. Mode: extended (the judge calls cost about $34; the judge code and the own-reply analysis code are reused).

## 1. Code

| File | What it does |
|---|---|
| `build_items.py` | Builds the item sets `s0`, `pop_sft` and `pop_dpo`. It reuses `rows_pool`, `contracts` and the role definitions of `../261029_judge_validation/sample.py`. The key and my labels go to the folder outside the repo. A manifest with counts and hashes goes to `samples/`. |
| `score_s0.py` | Checks J1 to J4 on `s0`. The Instruct line comes from the stored `pop_poda` labels. `--read` writes 10 judge answers per stage next to the reply, outside the repo. |
| `test_own_reply_judge.py` | 5 CPU tests: the wrong-role draw, the seed, the reply-text check, the agreement counts and the thresholds. All pass. |

- Judge runner: `../261029_judge_validation/or_judge.py`, unchanged, with `--model openai/gpt-6.1-terra`.
- Judge: `openai/gpt-6.1-terra` through OpenRouter, reasoning effort medium, at most 1,500 output tokens.
- The code is not committed.

## 2. Data

| Item | Value |
|---|---|
| Replies | `../261112_stage_own_replies/full_copies/{sft,dpo}/rows.jsonl` (hashes in `samples/ownjudge_s0_manifest.json`) |
| My labels | `ownreply261113_owner_labels.json` in `/Users/brendon/persona-manifolds/judge_validation_261029/` (60 labels of 13/11; 38 are SFT and DPO role replies) |
| Stored Instruct labels | `pop_poda_judges/openai__gpt-6.1-terra/judge_labels.json` in the same folder (HF revision `a74610f8e6298d6b4aee942c5af4619a5dc543ac`) |
| Seed | 2026111322 |
| Wrong-role draw | 5 replies per true role and stage. The shown role is never the true role, assistant, consultant or robot. |

## 3. Steps

| Step | Date | State |
|---|---|---|
| Rules v1.0 | 13/11 | Approved before any code |
| Build `ownjudge_s0` (38 check, 200 wrong-role) and `or_judge.py prep` | 13/11 | Done. 500 requests with 12 repeat items |
| Prompt check | 13/11 | The fingerprint (settings, system line, both templates, schema) and the rubric hash equal the `pop_poda` manifest. The `or_judge.py` file hash differs from 30/10, because the file changed after that run. |
| `smoke`: two live calls | 13/11 | Both valid. Cost $0.0017 |
| `submit`, `poll` | 13/11 | Batch `batch-1794602535-wSKpIP7DyPEmweyKj9At`, completed, 500 of 500 results |
| `retry` | 13/11 | 0 invalid answers, no retry |
| `score_s0.py --read` | 13/11 | Done. `results/s0_check.json` |
| Step 2: my read of 10 judge answers per stage | | Not done |
| Step 3: full run | | Not approved |

## 4. Files

| What | Where |
|---|---|
| Aggregates | `results/s0_check.json` |
| Manifest | `samples/ownjudge_s0_manifest.json` |
| Items, key, my labels, requests, raw answers, read page | `/Users/brendon/persona-manifolds/judge_validation_261029/ownjudge_s0_*` (outside the repo) |
| HF | Not uploaded |

## 5. Cost

- Batch: $0.181, computed from the token counts at the listed batch price (`results/s0_check.json`, `cost_usd`). Smoke: $0.0017, as OpenRouter reported it. Total: about $0.18.
- OpenRouter's billed amount is not copied yet.
