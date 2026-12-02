# Inner loop: one order, a ladder of steps, a gate after each step (26/11/2026)

An agent (Claude) wrote this folder on 26/11/2026 at the owner's request: "let's implement our inner loop pipeline so that we can start on our experiments". The owner has not reviewed the code yet. Nothing here is committed.

## Start here

| Item | Record |
|---|---|
| What it is | A thin runner. It adds no test code. It runs the commands of experiment code that exists, in a fixed sequence, and reads their output files at a gate after each step. |
| Why | The record of this project shows six kinds of failure that repeat. The gates existed for most of them, but a run could go on past a failed gate with no trace. See `~/vm-log/2026-11-26-mars-suggested-pipeline.png`. |
| State | `loop.py` and its 15 CPU tests pass. The first order, `orders/identity_olmo3.json`, ran its free step. Its gate failed on power. No GPU step and no paid step has run. |
| Not done | The steps after `free` have not run through the loop. Their commands come from the launcher's docstring. Orders for Position, Reference point, Reach and Self are not written. |

## The rules that `loop.py` enforces

| Rule | What happens |
|---|---|
| Frozen code | The order pins files by SHA-256. A step refuses to start when a pinned file differs. |
| Approved order | After approval the order text is pinned too. A changed order needs a new approval. |
| Ladder | A step starts only when every earlier step has a passed gate or an owner override. |
| Go for each paid step | A step of kind `gpu` or `paid` needs the owner's words for that step (`--go`). |
| One session | A lock file stops a second session from running the same step. |
| Tags | A row is `confirmed`, `exploratory` or `no reading`. An override puts every row of the order at `exploratory` or lower. A report-only number is never `confirmed`. |

An agent must pass `--go`, `--owner-read`, `approve --words` and `override --words` only with the owner's own words for that step.

## Files

| File | Content |
|---|---|
| `loop.py` | The runner: `status`, `check`, `approve`, `run`, `gate`, `override`, `rows`. |
| `test_loop.py` | 15 CPU tests. Each rule must refuse what it is there to refuse. |
| `orders/identity_olmo3.json` | Order 1: "With no role, does OLMo-3 7B say that it is an AI more after SFT than at base, in the same input frame?" Ten steps. It wraps `../261120_olmo3_identity/` unchanged. Approval: PENDING. |
| `step0_identity.py` | The free step of order 1. It runs the unchanged OLMo-2 test code on the saved OLMo-2 rows. |
| `smoke_read.py` | Reads a smoke or pilot generation folder. Writes the gate numbers and a text file of every reply for the owner. |
| `state/identity_olmo3/` | Run, gate and override records, logs, and `rows.jsonl` at the end. |

## Commands

```bash
cd experiments/q1_emergence/261126_inner_loop
../../../.venv/bin/python -m pytest -q test_loop.py
../../../.venv/bin/python -I loop.py status orders/identity_olmo3.json
../../../.venv/bin/python -I loop.py run    orders/identity_olmo3.json free
../../../.venv/bin/python -I loop.py gate   orders/identity_olmo3.json free
```

## Order 1, step `free` (26/11/2026, CPU, 176 s, $0)

Source: the saved OLMo-2 7B Identity runs A and B in the privileged-axis worktree. No OLMo-3 data. Result file: `state/identity_olmo3/free.json`.

**Power of the fixed test 1 (D(SFT) minus D(base), plain frame 1), 300 trials, existing function `iq_analysis.power_default`**

| Questions | Planted 0.05 | 0.10 | 0.15 | 0.20 | Smallest size found at 80% |
|---|---|---|---|---|---|
| 10 (run A, as the rule is written), base noise | 0.00 | 0.23 | 0.53 | 0.80 | |
| 10, SFT noise | 0.00 | 0.20 | 0.44 | 0.65 | none up to 0.20 |
| 20 (runs A and B pooled), base noise | 0.36 | 0.90 | 1.00 | 1.00 | |
| 20, SFT noise | 0.14 | 0.81 | 0.99 | 1.00 | 0.10 |

The rule reports the larger of the two stages' smallest sizes. With 10 questions the test cannot see a change of 0.20. With 20 questions it can see 0.10. Pooling is not in the rules v0.5: there, run B is the repeat of run A.

**Label "says it is an AI"**

| Comparison | Rows | Agreement | Finds the "yes" | Rejects the "no" |
|---|---|---|---|---|
| Judge (Terra) against the owner's blind labels of 14/11 | 98 | 0.959 | 48 of 51 | 46 of 47 |
| Text pattern against the owner's labels | 98 | 0.929 | 47 of 51 | 44 of 47 |
| Text pattern against the judge, all no-role replies | 6,194 | 0.902 | 0.919 | 0.867 |

The judge label passes the 80% rule on each side. The free text pattern does not reach 0.95 agreement with the judge, so it cannot replace the judge. The 0.95 bar was written in the script before the first run.

**Gate of step `free`: FAILED** (power). The loop then refused to start `smoke`. This is the intended behaviour. The order is back with the owner.

## What I did not check

- The steps `smoke` to `read` through the loop. They need the owner's approval, a GPU go, and the OpenRouter key.
- The key file `~/.config/openrouter/api_key` is not on this VM. The judge steps cannot run here as things are.
- The pointers of the 15 result rows against a real OLMo-3 result file. None exists yet. They follow the OLMo-2 result file's structure.
- No human or Codex review of this code.

## Owner decisions needed

1. Step `free` failed on power. Override it (every row becomes exploratory), or change the rule to pool runs A and B.
2. Read and approve `../261120_olmo3_identity/THRESHOLDS.md`. Its launcher refuses while `approved_hashes.json` says PENDING.
3. Approve order 1, and give the go for the smoke step (4 GPU jobs, estimate 16 GPU minutes, $0.93).
4. Decide where the judge steps run: place the key on this VM yourself, or run those steps on the Mac.
