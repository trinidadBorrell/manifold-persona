# Cross-role test on OLMo-3 7B

An agent wrote this folder on 27/11/2026, at the manager agent's request, for the owner. Nothing here has run on a GPU. Nothing is committed.

## Start here

| Item | Record |
|---|---|
| Question | Inside each OLMo-3 stage (SFT, DPO, Instruct), does the model gain more certainty from reading a reply under the persona that wrote it when that persona is the default than when it is a role, beyond base? Does this change from SFT to DPO to Instruct? |
| Why | A reviewer said the Self test (own text against other models) can hold with no privileged default. In Asvin G. and Lindsey (arXiv 2605.25459, section 2.3) the privilege claim compares personas inside one model. This test does that. |
| Design | The OLMo-2 test of `261114_cross_role`, unchanged code and rules, on the saved OLMo-3 replies. 14 personas (the default and 13 roles), 40 questions, result set and repeat set. Two variants of the default: native (the template's system block) and bare (none). |
| Status | Built and tested on CPU. Rules DRAFT, PENDING owner approval. Order `cross_role_olmo3` written; its free step ran; no GPU step ran. |
| Next | The owner reads `THRESHOLDS.md`, then runs `../261126_inner_loop/run_cross_role_olmo3.sh "<words>"`. |

## Files

| File | Content |
|---|---|
| `olmo3_cross_role.py` | Wrapper. Loads `cr_common.py`, `cr_read.py`, `cr_analysis.py`, `surprise_analysis.py` and `self_read.py` of the OLMo-2 runs, pinned by SHA-256, and sets the OLMo-3 parts at run time. Commands: `estimate`, `read`, `smoke-check`, `assemble`, `analyse`. |
| `modal_cross_role_olmo3.py` | Modal launcher: approval guard, cost guard, smoke and full steps, `fetch`. 6 jobs per variant. Volume commit every 300 s. A finished job is kept on a rerun. |
| `THRESHOLDS.md` | Rules: the OLMo-2 rule files unchanged, the OLMo-3 setup changes, and the numbers the owner must set. |
| `approved_hashes.json` | G0 pins. `"approved": "PENDING"`. |
| `free_cr3.py` | The free step (CPU): pins, the OLMo-2 values again, power, positive-control dry run, G1 reference, precondition calibration, cost. |
| `test_olmo3_cross_role.py` | 39 CPU tests (3 skip here: the OLMo-3 stage tokenizers are not in the local cache). |

## Free step (27/11/2026, CPU, about 14 s, $0)

Result file: `../261126_inner_loop/state/cross_role_olmo3/free.json`. Source: the stored OLMo-2 cells in `261114_cross_role/runs/full` and `runs/full_s` (privileged-axis worktree).

| Check | Result |
|---|---|
| OLMo-2 test values again, through the unchanged functions | Yes: entropy +0.099, −0.070, −0.013; surprise +0.251, +0.104, +0.033 (result set) |
| Power, entropy tests 1, 2, 3 (rule grid 0.01, 0.02, 0.05, 0.10) | 0.10, 0.10, 0.05 |
| Power, finer grid (report only) | Test 1 reaches 80% near 0.08, test 2 near 0.07. A change of 0.05 is found in 27% (test 1) and 35% (test 2) of draws. |
| Power, surprise tests (report only) | 0.10, 0.10, 0.05 |
| Positive control, planted 0.10 | Each test moves by exactly 0.10 (error below 1e-15). OLMo-2 test 3 becomes "confirmed: above 0" (+0.10) and "confirmed: below 0" (−0.10). |
| G1 reference (OLMo-3 Self cells, local copy) | Present for native and bare, SFT, DPO, Instruct; they read the pinned texts. |
| Precondition, calibrated on the first 4 OLMo-2 questions | Surprise c: stage cells 0.40 or more, base cells 0.09 or more |

## What I did not check

- No read on a GPU. The real OLMo-3 tokenizers of SFT, DPO and Instruct are not on this VM; the prompt tests use a tokenizer that renders the template text that the Identity tests check against the real ones. The base tokenizer copy on this VM maps `<|im_start|>` and `<|im_end|>` to 100264 and 100265.
- The OLMo-3 texts (`olmo3_stages/<stage>_{main,bare}_full/rows.jsonl`) are on the Modal volume only. I listed them (`modal volume ls`); I did not read them. Their pins are the SHA-256 that the OLMo-3 Self run recorded.
- The role replies' token lengths on OLMo-3; the cost estimate uses the default rows.
- No human or Codex review of this code.
