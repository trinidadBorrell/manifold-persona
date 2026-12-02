# OLMo-3 reference point test, second run (replicate 1)

An agent (Claude) built this folder on 26 and 27/11/2026, at the request of the manager agent, for the owner's second run of `../261119_olmo3_reference_point`. The owner has not reviewed it. Nothing here is committed. No GPU job, no Modal command and no paid call has run.

## Start here

| | |
|---|---|
| Question | Does a second sample of the stored replies (replicate 1) give the same reference point labels as the first run (replicate 0)? |
| Design | The same test, the same rules (`../261119_olmo3_reference_point/THRESHOLDS.md`, unchanged), the same 40 questions, role prompts, stages and variants. Only the judged replies change: replicate 1, not replicate 0. |
| Rule for "confirms" | `THRESHOLDS.md` here, written before any number: for each variant, the yes or no of the label is the same at all three stages. No threshold on the counts. |
| Status (27/11/2026) | Built. CPU tests pass. The order `../261126_inner_loop/orders/reference_point_olmo3_rep1.json` passes `check`; its free step ran and its gate passed. Approval: PENDING. |
| Cost | Estimate $3.44 (smoke $0.33, full $3.11: the first run's Modal costs). Cap $8. |
| Owner command | `bash experiments/q1_emergence/261126_inner_loop/owner_refpoint_rep1.sh "<your words>"` (approval, free step, smoke). |

## Files

| File | What it does |
|---|---|
| `rep1_reference_point.py` | The wrapper. It loads `../261119_olmo3_reference_point/olmo3_reference_point.py` unchanged, pinned by SHA-256, and sets the replicate and the output folder at run time. Commands: `run`, `check` (new, CPU: the gate file of the smoke and the full step), `analyse`. `distances` refuses (see below). |
| `modal_reference_point_rep1.py` | Modal launcher, steps `smoke` and `full`. Guards: approval, cost, no overwrite, a passed smoke of the same code and runtime before `full`. `retries=0`, timeouts 1200 s and 3600 s per stage, a volume commit every 300 s from a thread and at the end. |
| `THRESHOLDS.md` | The rules: the first run's, unchanged. The only change. What "confirms" means. |
| `approved_hashes.json` | `approved`: PENDING. SHA-256 pins of both rule files. The launcher refuses while it says PENDING or when a rule file changed. |
| `test_rep1.py` | 27 CPU tests (fake tokenizer, fake stored runs, fake judge pass; the launcher is read as text, not imported). Run as a script, it is the free step of the order. |

The first run's files do not change. The wrapper and the order pin them.

## Where the replicate enters, and what the wrapper does

Line numbers are those of `../261119_olmo3_reference_point/olmo3_reference_point.py` (SHA-256 `c41eb253…`).

| Place | Code | What this run does |
|---|---|---|
| Text selection for the writers (main grid and bare default) | `select()`, line 215: `r["replicate"] != YR.REPLICATE`; `YR` is the OLMo-2 `yardstick_run` module (`WORDING, REPLICATE = 0, 0`) | Changed. The wrapper loads `yardstick_run` through its own loader and sets `REPLICATE = 1`. It first checks that the module had 0, 0. |
| Judge system prompts | `select()`, lines 219 to 235: the stored system prompt of the selected rows | Not changed. The code reads them from the replicate-1 rows and stops if they differ inside a condition. |
| Judge prompts | `run_stage()`, line 265: `judge_input` on the selected replies | Not changed. They follow from the selection. |
| Keys and cells | `run_stage()`, lines 266 and 274: (judge, writer, question id) | Not changed. No replicate in the key. |
| Stage file record | line 305: `replicate=YR.REPLICATE` | Follows from the selection: 1. |
| Output paths (volume) | `stage_path()`, line 116: `OUT` | Changed: `OUT = "olmo3_reference_point_rep1"`. Logs: `olmo3_reference_point_rep1/<variant>/<tag>/logs/`. |
| "Refuse an existing output file" | `run_stage()`, lines 251 to 252 | Not changed. It now guards the new path. The wrapper also refuses any path outside `olmo3_reference_point_rep1` or inside the first run's folder. The launcher refuses a local file of the same tag. `check` never overwrites a local file. |
| Rules string and code hashes | `RULES`, `code_hashes()` | Changed: the rules string names this run; the code hashes add this wrapper and both rule files. |
| Distances | `condition_vectors()`, line 326: filters wording and `valid` only | Not changed and not run. See below. |
| Analysis | `yardstick_analysis.py` (OLMo-2) | Not changed. It has no replicate. |
| Smoke "shown" text | `run_stage()`, lines 283 to 298 | Not changed. It does not name the replicate. The launcher adds a header line ("replicate 1") to `results/inputs_shown_smoke.txt`. |
| Module names | `load()`, lines 64 to 71 | Changed: the wrapper loads every module under the prefix `rep1__`, so that the first run's modules in the same Python process keep replicate 0 (tested). |
| OLMo-2 `yardstick_run.select` and `run_distances`, `self_read.py` lines 166 to 167 | | Not on this run's path. The OLMo-3 wrapper has its own `select`. |

## The distances: reused, not computed again

- Code: `condition_vectors()` (line 319 to 331) keeps a row when `wording == 0` and `valid`. It does not read the replicate. A test shows that the vectors are the same when every replicate label is changed.
- Data: the first run's `distances_native.json` and `distances_bare.json` hold 200 replies for each of the 21 conditions at each stage (40 questions x 5 replicates). Checked by a test.
- So the first run's statement "the distances already average all wording-0 replicates" is true. `analyse` reads those two files, pinned by SHA-256, and checks that their stored-run hashes (`rows.jsonl`, `manifest.json`) equal the hashes in each new stage file.

## Commands, in order

| Step | Command | Who |
|---|---|---|
| 0 | Read `THRESHOLDS.md` here | owner |
| 1 | `bash experiments/q1_emergence/261126_inner_loop/owner_refpoint_rep1.sh "<words>"`: approval, order approval, free step and gate, smoke (fetch and `check --tag smoke` are in the step) | owner |
| 2 | Read `results/inputs_shown_smoke.txt` and `results/check_smoke.json`; then `loop.py gate <order> smoke --owner-read "<words>"` | owner |
| 3 | `loop.py run <order> full --go "<words>"` (runs `modal run --detach ... --step full`, the fetch and `check --tag full`); then `loop.py gate <order> full` | owner |
| 4 | `loop.py run <order> read`; `loop.py gate <order> read`; `loop.py rows <order>` | agent or owner |

`<order>` is `orders/reference_point_olmo3_rep1.json`, from `experiments/q1_emergence/261126_inner_loop/`. The launcher commands are in the docstring of `modal_reference_point_rep1.py`.

Outputs: volume `persona-gpu-runs-261112`, folder `olmo3_reference_point_rep1/{native,bare}/{smoke,full}/`; here `results/{native,bare}/{smoke,full}/{stage}.json`, `results/inputs_shown_smoke.txt`, `results/check_{smoke,full}.json`, `results/{native,bare}/full/{results.json,table.txt,compare_first_run.json}`; volume copies in `fetched/`.

## Cost

| Step | Estimate | Basis |
|---|---|---|
| Distances | $0 | not run |
| Smoke | $0.33 | the first run's smoke (`ap-zFZsOCQBICv1HgmfrzXMBB`) |
| Full | $3.11 | the first run's full (`ap-sOoiFxv4zSTOSphgResXjB`) |
| Total | $3.44 | cap $8; the launcher stops above it |

Hard stops: smoke 20 minutes per stage ($3.42 for 3 stages), full 60 minutes per stage ($10.26). The launcher prints both.

## CPU checks done (26 and 27/11/2026, this VM)

| Check | Result |
|---|---|
| `test_rep1.py` | 27 passed |
| The same tests with `REPLICATE = 0` in the wrapper (a mutation check, then restored; SHA-256 the same as before) | 8 failed, as they must |
| First run's `test_olmo3_reference_point.py` (offline) | 3 passed, 3 skipped (need `OLMO3_ROWS`), 10 errors: each one is a tokenizer test that needs the OLMo-3 tokenizer files (HF) and transformers 4.57.1. This VM has neither in `.venv` (transformers 4.46.3) and gives an agent no network. The first run ran them on the Mac on 19/11 (16 passed). |
| `loop.py check` on the order | 31 pinned files match; approved: False |
| Free step of the order (`loop.py run` and `gate`) | gate passed (state in `../261126_inner_loop/state/reference_point_olmo3_rep1/`) |
| `test_loop.py` | 15 passed |
| `bash -n owner_refpoint_rep1.sh` | no error; not run |

## What I did not check

- No GPU run. The launcher was not run and not imported; the tests read it as text. The volume layout after `modal volume get` (`fetched/<variant>/<tag>/stage/<stage>.json`) is inferred from the Identity order's run, not tested here.
- The real judge pass on replicate-1 texts. `run_stage` was tested with a fake model, a fake tokenizer and a fake judge pass. K4 and the real template run only in the smoke.
- The 10 tokenizer tests of the first run, on this VM (see above).
- The stored replicate-1 rows were not read (they are on the Modal volume and on HF, not on this VM). That every wording-0, replicate-1 reply is valid is inferred from `../261118_olmo3_stages/NOTE.md` line 123 (the only 4 invalid replies are wording 1 or 2). If one is invalid or empty, `select` stops the job before any judge row.
- No human review and no Codex review.
- Not on HF, not in the vault log.
