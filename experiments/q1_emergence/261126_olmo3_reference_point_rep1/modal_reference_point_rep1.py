"""Modal launcher of the second run of the OLMo-3 reference point test: replicate 1 (rules: THRESHOLDS.md here; the
first run's rules unchanged). Built on ../261119_olmo3_reference_point/modal_reference_point.py. Three OLMo-3 7B stages
(SFT, DPO, Instruct), one A100-80GB each; each job runs the native and the bare variant. Forward passes only, on the
stored replies of ../261118_olmo3_stages. Outputs: the volume persona-gpu-runs-261112 under olmo3_reference_point_rep1/
(the first run's folder olmo3_reference_point/ is not touched), and a copy of each stage file in results/ here.

Guards, before any container starts:
- THRESHOLDS.md must be approved (approved_hashes.json, field "approved", not PENDING; rule file pins match).
- Cost guard: the estimate from the first run's recorded costs (smoke $0.33, full $3.11); stop above the $8 cap.
- No launch over a local stage file of the same tag (nothing is overwritten).
- full: a passed smoke of the same code for each stage and variant (local copy here; in the container, the volume copy
  and the runtime versions too).
In the container: retries=0, a hard timeout (smoke 1200 s, full 3600 s per stage), a volume commit every 300 s from a
thread and one at the end.

  .venv/bin/modal run experiments/q1_emergence/261126_olmo3_reference_point_rep1/modal_reference_point_rep1.py --step smoke
  .venv/bin/modal run --detach experiments/q1_emergence/261126_olmo3_reference_point_rep1/modal_reference_point_rep1.py --step full
Fetch a finished step (the order of the inner loop does this), then check it (CPU):
  .venv/bin/modal volume get persona-gpu-runs-261112 olmo3_reference_point_rep1/native/smoke experiments/q1_emergence/261126_olmo3_reference_point_rep1/fetched/native/
  .venv/bin/python -I experiments/q1_emergence/261126_olmo3_reference_point_rep1/rep1_reference_point.py check --tag smoke

--smoke names the smoke folder (a new name after a code change). There is no distance step: the first run's distance
files are used (see NOTE.md).
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261126_olmo3_reference_point_rep1"
FIRST = f"{E}/261119_olmo3_reference_point"
OLD = f".claude/worktrees/privileged-axis-training-stage-693565/{E}"
FILES = ["refs/assistant-axis/extraction_questions.jsonl", f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{OLD}/261114_yardstick_test/yardstick_run.py", f"{OLD}/261114_yardstick_test/yardstick_analysis.py",
         f"{OLD}/261114_reference_test/reference_run.py", f"{OLD}/261113_self_entropy/self_read.py",
         f"{FIRST}/olmo3_reference_point.py", f"{FIRST}/THRESHOLDS.md",
         f"{THIS}/rep1_reference_point.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json"]
GPU = "A100-80GB"
STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("native", "bare")
SMOKE_QUESTIONS = 2
TIMEOUT = dict(smoke=1200, full=3600)  # hard stops in seconds, per stage (both variants)
COMMIT_EVERY_S = 300


def with_files(img):
    for f in FILES:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img


image = with_files(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
    .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                 "safetensors==0.8.0", "hf-xet==1.7.1")
    .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}))
app = modal.App("persona-olmo3-reference-point-rep1-261126", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "rep1_reference_point" in sys.modules:
        return sys.modules["rep1_reference_point"]
    spec = importlib.util.spec_from_file_location("rep1_reference_point", REPO / THIS / "rep1_reference_point.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rep1_reference_point"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 300 s from a thread and once
    at the end. A non-zero exit, or a failed commit, raises."""
    import os
    import subprocess
    import sys
    import threading
    stop, errors = threading.Event(), []

    def committer():
        while not stop.wait(COMMIT_EVERY_S):
            try:
                outputs.commit()
            except Exception as e:  # noqa: BLE001  (reported after the child ends)
                errors.append(repr(e))

    t = threading.Thread(target=committer, daemon=True)
    t.start()
    print("$", " ".join(cmd), flush=True)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env={**os.environ, "HF_HUB_OFFLINE": "1"})
            for line in p.stdout:
                if "warn" not in line.lower():
                    sys.stdout.write(line)
                f.write(line)
            code = p.wait()
    finally:
        stop.set()
        t.join(timeout=60)
        outputs.commit()
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:10])}; log {log}")
    if errors:
        raise RuntimeError(f"volume commit failed during the run: {errors[:3]}")


def stage(name, step, smoke):
    """Both variants of one stage; returns {variant: stage file text}."""
    import sys
    W = wrapper()
    W.require_approval(REPO / THIS)
    outputs.reload()
    tag = smoke if step == "smoke" else "full"
    out = {}
    for v in VARIANTS:
        if step == "full":  # a full run needs this stage's passed smoke of the same code and runtime
            p = W.base().stage_path("/out", v, smoke, name)
            if not p.exists():
                raise RuntimeError(f"{name} {v}: no smoke result at {p}; run --step smoke first")
            bad = W.smoke_problems(json.loads(p.read_text()), name, v, W.code_hashes(), W.runtime_versions())
            if bad:
                raise RuntimeError(f"{name} {v}: the smoke does not allow the full step: {bad}")
        W.assert_new_path(W.base().stage_path("/out", v, tag, name))
        run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/rep1_reference_point.py", "run", "--stage", name, "--variant", v,
                 "--root", "/out", "--tag", tag] + (["--limit", str(SMOKE_QUESTIONS), "--show"] if step == "smoke" else []),
                f"/out/{W.OUT}/{v}/{tag}/logs/stage_{name}.log")
        out[v] = W.base().stage_path("/out", v, tag, name).read_text()
    return out


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, scaledown_window=10, max_containers=3, volumes=VOL)
def smoke_job(name, smoke):
    return stage(name, "smoke", smoke)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, scaledown_window=10, max_containers=3, volumes=VOL)
def full_job(name, smoke):
    return stage(name, "full", smoke)


def launch(fn, names, smoke, tag):
    """Every job starts at once; each stage file is saved here (never over a file); one failure stops the entrypoint
    after all jobs end."""
    handles = [(m, fn.spawn(m, smoke)) for m in names]
    failed, recs = False, {}
    for m, h in handles:
        try:
            texts = h.get()
        except Exception as e:  # noqa: BLE001  (reported below)
            print(f"{m}: {e!r}")
            failed = True
            continue
        for v, text in texts.items():
            dest = HERE / "results" / v / tag
            dest.mkdir(parents=True, exist_ok=True)
            with open(dest / f"{m}.json", "x") as f:
                f.write(text)
            rec = json.loads(text)
            recs[(m, v)] = rec
            print(f"{m} {v}: replicate {rec['replicate']}, "
                  f"{sum(len(c['p_me']) for j in rec['cells'].values() for c in j.values())} judge rows, {rec['seconds']}s")
    if failed:
        raise SystemExit("at least one job failed; see above")
    return recs


@app.local_entrypoint()
def main(step: str = "smoke", stages: str = "", smoke: str = "smoke"):
    if step not in ("smoke", "full"):
        raise SystemExit("step must be smoke or full (there is no distance step in the second run)")
    names = stages.split(",") if stages else list(STAGES)
    if not set(names) <= set(STAGES):
        raise SystemExit(f"stages must be from {STAGES}")
    W = wrapper()
    W.require_approval(HERE)
    W.cost_guard(step, names, TIMEOUT[step])
    tag = smoke if step == "smoke" else "full"
    taken = W.local_outputs_taken(tag, names)
    if taken:
        raise SystemExit(f"local stage files of tag {tag} exist; no job was started: {taken}")
    if step == "smoke":
        shown = HERE / "results" / f"inputs_shown_{smoke}.txt"
        if shown.exists():
            raise SystemExit(f"{shown} exists; use a new --smoke name")
        recs = launch(smoke_job, names, smoke, smoke)
        shown.write_text(W.shown_file_text(recs, names))
        print(f"K1: the inputs and the raw answers are in {shown}. The owner reads them before the full run.")
    else:
        code = W.code_hashes()
        for m in names:
            for v in VARIANTS:
                p = HERE / "results" / v / smoke / f"{m}.json"
                bad = W.smoke_problems(json.loads(p.read_text()), m, v, code) if p.exists() else [f"no file {p}"]
                if bad:
                    raise SystemExit(f"{m} {v}: no passed smoke of the same code here; no job was started: {bad}")
        launch(full_job, names, smoke, "full")
