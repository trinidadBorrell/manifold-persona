# Identity on OLMo-3: what do the replies that drop the role say? (27/11/2026)

An agent (Claude) wrote this folder on 27/11/2026 at the manager agent's request. The owner has not reviewed it. Nothing here is committed. No paid call and no GPU job has run.

## Start here

| Item | Record |
|---|---|
| Question | Among the OLMo-3 role replies that do not play the given role, which identity do they show: AI assistant, a human, another character, or unclear? By stage (SFT, DPO, Instruct) and run. |
| Why | Iván: why would staying in role make a persona privileged? The owner's answer: read the replies that drop the role. Thomas: "says AI" can be weak, so the human and other-character shares count too. |
| Data | The OLMo-3 Identity run's replies and labels (`../261120_olmo3_identity/runs/judge/`), read only. It is running now. |
| Judges | Main (stored), second (stored on 1,200 rows, new on the rest), third `anthropic/claude-sonnet-5.5` (new). One prompt, unchanged. |
| Status of every number | Exploratory or report only. No owner labels on OLMo-3 (owner, 27/11: "you can use judges no need for me to blind label"). |
| Rules | `THRESHOLDS.md` v0.1, DRAFT, PENDING. `approved_hashes.json` says PENDING. |
| Order | `../261126_inner_loop/orders/identity_role_split_olmo3.json`; run script `../261126_inner_loop/run_identity_role_split_olmo3.sh` (owner only). |
| Free step | Ran on 27/11. Gate FAILED on power only: the change reading sees 0.30, not 0.20. All other checks passed. |
| Cost | Upper bound $15.83, proposed cap $25. |

## Files

| File | Content |
|---|---|
| `role_split.py` | Free step, precondition, judge job (prep, submit, poll, labels), raw read, analysis. Loads the OLMo-2 judge code through the pinned OLMo-3 wrapper. |
| `test_role_split.py` | 24 CPU tests: judge inputs, label rules, sample grid and seeds, weights, controls, guards. |
| `THRESHOLDS.md` | The rules, the power result, the numbers the owner must set, the differences from OLMo-2. |
| `approved_hashes.json` | `"approved": "PENDING"` and the SHA-256 of `THRESHOLDS.md`. |
| `runs/` | Judge jobs and results (git ignores it). Empty now. |

## Free step results (27/11, CPU, no network)

Source: `../261126_inner_loop/state/identity_role_split_olmo3/free.json`.

| Check | Result |
|---|---|
| Record recount (OLMo-2 main judge, "says AI" among dropped, SFT to DPO) | run A 0.283 to 0.439, run B 0.436 to 0.720: matches |
| 2,388 OLMo-2 SFT rows "not adopted, not AI" | 757 human, 665 nonhuman, 565 ambiguous, 234 other have the judge's own field "no". 153 ambiguous and 14 other have the field "yes"; only the label rule makes them "not adopted". |
| OLMo-2 three-judge table | reproduced exactly |
| Third-judge request | equals the stored OLMo-2 Sonnet request |
| Positive controls (planted all AI, none AI) | read 1.0 and 0.0 |
| Power (N_D = 200) | change of 0.30 found in 80% of trials; 0.20 not (0.77 SFT noise, 0.54 DPO noise). FAIL |

Dry run on OLMo-2 (exploratory, run A three-judge sample):

| Reading | SFT | DPO | DPO minus SFT |
|---|---|---|---|
| Three judges, as read: AI share of dropped | 0.39 [0.32, 0.48] | 0.44 [0.17, 0.80] | +0.04 [-0.21, 0.41] |
| Three judges, own field: AI share of dropped | 0.43 [0.35, 0.53] | 0.71 [0.48, 0.88] | +0.28 [0.07, 0.44] |
| Main judge alone, all rows | 0.28 [0.21, 0.36] | 0.44 [0.27, 0.61] | +0.16 [-0.01, 0.33] |
| Majority agrees with the main judge's "drops" | 0.57 | 0.72 | |

On OLMo-2 the main judge would fail the agreement check at every stage. The rise of "says AI" holds with the judges' own field, not with the label rule.

OLMo-3 pilot (main and second judge only, 13 role rows per stage): every reply that the main judge says drops the role is labelled "assistant" (SFT 13 of 13 dropped, DPO 8, Instruct 9).

## What I did not check

- No OLMo-3 full-run label exists yet; the precondition, pilot, full and read steps have not run.
- The OpenRouter key and the batch calls. The third judge's cost on OLMo-3 is an estimate until the pilot.
- No human or Codex review of this code.
- The OLMo-2 check 3 cut could not be reused: no code file exists.
