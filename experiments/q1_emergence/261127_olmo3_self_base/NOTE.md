# Self on OLMo-3 7B, with the base cells (27/11/2026)

An agent wrote this folder on 27/11/2026 at the manager's request: "Self on the OLMo-3 7B base model, as the OLMo-2 run handled base." The owner has not read it. Nothing here is committed. No GPU step has run.

## Start here

| Item | Record |
|---|---|
| Question | Does OLMo-3 7B base read its own text, and the trained stages' text, with lower or higher entropy than Qwen and Mistral text? Is a trained stage more certain on its own text than base is on the same text? |
| Why | The OLMo-3 Self run of 20/11 (`../261120_olmo3_self/`) has SFT, DPO and Instruct only, no rule file, no positive control and no power check. Its gaps are "own higher" (+0.03 to +0.06). Without base, nobody can say if this is the stage or the text. |
| Design | Arm A: base cells as OLMo-2 261114 had them (own interview text; user and plain). Arm B: the interview pair I(base, SFT), as 261113. Arm C (new): base reads each stage's own text; D = stage gap minus base gap on the same text. |
| Rules | `THRESHOLDS.md`, DRAFT, PENDING. It quotes the OLMo-2 rules with file and line. One proposed confirmatory test (D, bare frame). |
| State | Code and 27 CPU tests pass. Free step ran; its gate FAILED on the power of the proposed D rule. No GPU step. Approval PENDING. |
| Cost | Estimate 37 GPU minutes, $2.10; cap $5. No judge, no paid API. |

## Files

| File | Content |
|---|---|
| `olmo3_self_base.py` | Wrapper. Loads the OLMo-2 Self code (261113, 261114) and `../261120_olmo3_self/olmo3_self.py` unchanged, pinned by SHA-256, and patches `self_common` at run time. Commands: `items`, `estimate`, `free`, `run` (GPU), `smoke-read`, `check-full`, `analyse`. |
| `modal_self_base.py` | Modal launcher. Approval guard, cost guard, smoke and full steps, input dump, volume commit every 300 s, kept cells on a rerun, full needs a passed smoke of the same code. |
| `THRESHOLDS.md` | Rule file for the whole OLMo-3 Self test. DRAFT. |
| `approved_hashes.json` | `"approved": "PENDING"`; SHA-256 of `THRESHOLDS.md` and of the two OLMo-2 rule files. |
| `test_olmo3_self_base.py` | 27 CPU tests. |
| `../261126_inner_loop/orders/self_base_olmo3.json` | The order: free, smoke (GPU), full (GPU), read. |
| `../261126_inner_loop/run_self_base_olmo3.sh` | The owner's run script: phase smoke, then phase full. Each stops before an owner read. |

## How base was run on OLMo-2 (from the files)

| Item | OLMo-2 | Source |
|---|---|---|
| Base's own text | 400 interview replies written by base: E3 frame, no guest line, "Guest:" | 261113 THRESHOLDS line 47; 261114 THRESHOLDS lines 19, 33 |
| Generator | `self_gen.py`, temperature 0.5, repetition penalty 1.1, 128 tokens, seeds from the item key | 261113 line 42; `self_gen.py` |
| Formats with base as reader | user (`<|endoftext|><|user|>\n` + reply) and plain (`<|endoftext|>` + reply) | 261114 lines 43, 44 |
| Markup | base reads the chat markup as plain text | 261113 line 59; 261114 line 46 |
| Assistant turn | none for base (no own chat text) | 261114 line 57 |
| Pooled value | base left out | 261114 line 102 |
| Reference pair | I(base, SFT) on interview text: +0.057 [+0.031, +0.084] | 261113 line 133; `results.json` |
| Values | user +0.849, plain +0.674 ("own higher") | 261114 `NOTE.md` lines 24, 28 |
| Reading of these values | "a text effect, not self-recognition" | 261114 `NOTE.md` line 93 |

## Free step (CPU, $0)

Run on 27/11/2026 through the loop (`loop.py run ... free`), 424 s, no network. Result: `../261126_inner_loop/state/self_base_olmo3/free.json`.

| Check | Result |
|---|---|
| Local inputs present and pinned (X and Y rows, 108 cells of 261120, question files) | pass |
| Rule files equal `approved_hashes.json` | pass |
| Positive control: I(X, Y) recomputed from the saved OLMo-2 cells | pass: +0.093 [+0.070, +0.115] result, +0.111 [+0.089, +0.134] repeat, equal to the saved values; above 0 in both sets, matched view |
| Pipeline: a planted 0.05 on own text is recovered | pass (error 2e-8) |
| Power, pooled stage gap (261120 cells, v0.2 rule), needed 0.05 | pass: smallest value found in 80% is 0.03 (Instruct, "DPO and Instruct" native) to 0.05 (SFT, DPO) |
| Power, proposed D rule (98.33% per set, both sets, both views), OLMo-2 assistant-turn proxy, needed 0.05 | FAIL: 0.10 for all three stages (rate at 0.05: SFT 0.22, DPO 0.46, Instruct 0.37) |
| Same proxy, D read with the v0.2 pooled rule (95%, sets pooled) | 0.05 for all three stages (report only) |

**Gate of step `free`: FAILED** (D power). The loop stops; the order goes back to the owner. 100 simulated data sets per value; the D proxy uses one format (assistant turn) of OLMo-2, so the pooled OLMo-3 D may be less noisy (not checked).

## Owner decisions needed

1. The free gate failed: the proposed D rule sees 0.10, not 0.05. Choose: (a) read D with the pooled v0.2 rule (sees 0.05 on the proxy) at a corrected level, (b) keep the rule and accept 0.10 (override; rows become exploratory), or (c) keep all readings exploratory. Then approve `THRESHOLDS.md` (base valid share 0.9, cap $5).
2. Base reads the OLMo-3 chat markup as plain text in the user and assistant formats, as the OLMo-2 base reader did. The repo rule for base says no markup. Keep it (equal to OLMo-2), or drop those formats for base.
3. Approve the order and give the go for the smoke step ($0.76).

## What I did not check

- No GPU code ran. `cmd_run`, `gen_phase`, `read_phase` and `c2` ran only up to their guards on CPU. The model loader, the base model's own tokenizer files and the Modal image are not tested here.
- The SFT, DPO and Instruct tokenizers are not on this VM. The base inputs are tested with the local copy of the base tokenizer.json (same SHA-256 as the pin). The stage prefix text is tested against the 261120 smoke dump.
- The OLMo-3 interview replies do not exist yet. Base may write poor interview replies; the smoke gate and the owner's read check this.
- The paper's own base design (Llama-70B base reading the Instruct model's texts) is from the owner's notes, not from the paper.
- Python wrote bytecode caches (`__pycache__/*.pyc`) next to the OLMo-2 files in the worktree when the tests loaded them. No source file changed.
