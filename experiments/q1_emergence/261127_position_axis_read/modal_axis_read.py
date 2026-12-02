"""Modal CPU launcher of the Position axis read (rules: THRESHOLDS.md here; job: axis_read.py). No GPU.

Guards, before any container starts:
- THRESHOLDS.md must be approved: approved_hashes.json holds the owner's words (not PENDING) and the SHA-256 of
  THRESHOLDS.md equals the pinned one.
- Cost guard: the estimate and the worst case are printed; a launch stops if the worst case is above CAP_USD.

In the containers:
- the positive control runs first; a failed control stops the run before any real reply is read;
- one CPU container for each model and stage (OLMo-2 and OLMo-3: SFT, DPO, Instruct), and one for the OLMo-2 base
  (E3 run_rep; its states file is fetched from the private HF dataset at a pinned revision with the hf-read secret);
- each container runs axis_read.py in a child process, commits the outputs volume every 300 seconds and at the
  end, and skips a stage whose folder already holds a passed summary from the same code (resume);
- the orchestrator runs remotely, so `--detach` keeps it alive when the client disconnects.

  .venv/bin/modal run --detach experiments/q1_emergence/261127_position_axis_read/modal_axis_read.py
Then copy the outputs (small text and JSON files, about 3 MB for each stage):
  .venv/bin/modal volume get persona-gpu-runs-261112 position_axis_read experiments/q1_emergence/261127_position_axis_read/runs/
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261127_position_axis_read"
FILES = [f"{THIS}/axis_read.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json",
         f"{E}/261112_stage_own_replies/analysis_v12.py",
         f"{E}/261112_free_checks/check_role_count.py",
         f"{E}/261112_free_checks/check3_lu_scale.py",
         f"{E}/261112_free_checks/check_default_readers.py",
         f"{E}/261029_instruct_persona_map/analysis.py",
         f"{E}/261029_fixed_text_read_through/maps.py",
         f"{E}/261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py",
         f"{E}/261120_olmo3_position/olmo3_position.py",
         # olmo3_position.check_old_code hashes length_control.py (OLD_CODE); the other two follow the mounts of
         # 261120_olmo3_position/modal_position.py (length_control.py reads stages.json at import; rows.py is its import)
         f"{E}/261113_reply_length_control/length_control.py",
         f"{E}/261112_coinflip_stages/stages.json",
         "src/manifold_persona/rows.py",
         f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{E}/261118_olmo3_stages/hf_receipt_261119.json",
         f"{E}/261118_base_default_axis/base_default_axis.py",
         f"{E}/261118_base_default_axis/results/results.json",
         f"{E}/261008_base_persona_map/run_rep/items.jsonl",
         f"{E}/261008_base_persona_map/run_rep/replies.jsonl",
         f"{E}/261008_base_persona_map/run_rep/reply_mean_acts_slim.json",
         "refs/assistant-axis/extraction_questions.jsonl"]
FILES += [f"{E}/261112_stage_own_replies/results/analysis_v12b/sources/{s}_full_s17.json" for s in ("sft", "dpo", "instruct")]
FILES += [f"{E}/261120_olmo3_position/results/sources/{s}_full_s17.json" for s in ("sft", "dpo", "instruct")]
OUT = "/out/position_axis_read"
JOBS = [("olmo2", s) for s in ("sft", "dpo", "instruct")] + [("olmo3", s) for s in ("sft", "dpo", "instruct")]
TIMEOUT_STAGE, TIMEOUT_BASE, CPU, MEM_MB = 1800, 900, 2, 16384
# Cost basis: 261113_cross_read/NOTE.md line 229, its analysis of 16 source_stats cells on the same CPU image cost
# $0.27 (about $0.017 for each cell). This run has 7 lighter cells. Worst case: every container at its timeout, at
# Modal's list price for CPU and memory (USD_PER_CORE_HOUR and USD_PER_GIB_HOUR are the agent's reading of that price
# list, not a measured bill).
USD_PER_CORE_HOUR, USD_PER_GIB_HOUR = 0.047, 0.008
EST_USD, CAP_USD = 0.15, 1.0


def worst_usd():
    hours = (len(JOBS) * TIMEOUT_STAGE + TIMEOUT_BASE) / 3600
    return hours * (CPU * USD_PER_CORE_HOUR + MEM_MB / 1024 * USD_PER_GIB_HOUR)


def with_files(img):
    for f in FILES:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img.add_local_dir(REPO / "refs/assistant-axis/roles/instructions", f"{ROOT}/refs/assistant-axis/roles/instructions")


# The CPU image of the OLMo-3 Position analysis (261120_olmo3_position/modal_position.py): the same numpy, scipy and
# scikit-learn as the OLMo-2 analysis; transformers is not used by the statistics.
image = with_files(modal.Image.debian_slim(python_version="3.12")
                   .pip_install("torch==2.2.2", index_url="https://download.pytorch.org/whl/cpu")
                   .pip_install("numpy==1.26.4", "scipy==1.13.1", "scikit-learn==1.9.0", "pandas==3.0.5",
                                "transformers==4.57.1", "tokenizers==0.22.1", "huggingface_hub==0.36.2")
                   .env({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                         "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}))
app = modal.App("persona-position-axis-read-261127", image=image)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/out": outputs}


def job_module():
    import importlib.util
    import sys
    if "axis_read" in sys.modules:
        return sys.modules["axis_read"]
    spec = importlib.util.spec_from_file_location("axis_read", REPO / THIS / "axis_read.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["axis_read"] = mod
    spec.loader.exec_module(mod)
    return mod


def require_approval():
    """axis_read.require_approval: approved_hashes.json holds the owner's words (not PENDING), and THRESHOLDS.md
    has the SHA-256 pinned there. Runs on the client before any container and again in the orchestrator."""
    return job_module().require_approval(REPO / THIS)


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the volume every 300 seconds and at the end."""
    import os
    import subprocess
    import sys
    import threading
    stop, errors = threading.Event(), []

    def committer():
        while not stop.wait(300):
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
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ))
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            code = p.wait()
    finally:
        stop.set()
        t.join(timeout=60)
        outputs.commit()
    if errors:
        raise RuntimeError(f"volume commit failed during the run: {errors[:3]}")
    return code


def done(name):
    """Resume: a stage is done when its summary passed gate R1 with the same pinned code."""
    J = job_module()
    f = Path(OUT) / name / "summary.json"
    if not f.exists():
        return False
    s = json.loads(f.read_text())
    return bool(s.get("gate", {}).get("passed")) and s.get("code") == J.check_pins()


def finish(name, code):
    f = Path(OUT) / name / "summary.json"
    s = json.loads(f.read_text()) if f.exists() else {}
    return dict(name=name, exit=code, gate_passed=s.get("gate", {}).get("passed"),
                failed=s.get("gate", {}).get("failed"), seconds=s.get("seconds"))


@app.function(cpu=CPU, memory=MEM_MB, timeout=TIMEOUT_STAGE, retries=0, max_containers=6, volumes=VOL)
def stage_job(model, stage):
    import sys
    outputs.reload()
    name = f"{model}_{stage}"
    if done(name):
        return dict(name=name, exit=0, skipped="already done with the same code", gate_passed=True)
    code = run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/axis_read.py", "stage", "--model", model, "--stage", stage,
                    "--root", "/out", "--out", f"{OUT}/{name}"], f"{OUT}/logs/{name}.log")
    return finish(name, code)


@app.function(cpu=CPU, memory=MEM_MB, timeout=TIMEOUT_BASE, retries=0, volumes=VOL,
              secrets=[modal.Secret.from_name("hf-read", required_keys=["HF_TOKEN"])])
def base_job():
    import os
    import sys
    from huggingface_hub import hf_hub_download
    outputs.reload()
    name = "olmo2_base"
    if done(name):
        return dict(name=name, exit=0, skipped="already done with the same code", gate_passed=True)
    J = job_module()
    h = J.BASE_HF
    # Read only, to the container's own disk; axis_read.py base checks the SHA-256 against the HF receipt.
    path = hf_hub_download(h["repo_id"], h["filename"], repo_type=h["repo_type"], revision=h["revision"],
                           cache_dir="/tmp/hf", token=os.environ["HF_TOKEN"])
    code = run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/axis_read.py", "base", "--acts", path,
                    "--out", f"{OUT}/{name}"], f"{OUT}/logs/{name}.log")
    return finish(name, code)


@app.function(cpu=1, memory=4096, timeout=600, retries=0, volumes=VOL)
def control_job():
    import sys
    code = run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/axis_read.py", "control", "--out", f"{OUT}/control.json"],
                   f"{OUT}/logs/control.log")
    return code


@app.function(cpu=1, memory=2048, timeout=3600, retries=0, volumes=VOL)
def orchestrate():
    require_approval()
    if control_job.remote() != 0:
        raise RuntimeError("the positive control failed in the container; no real reply was read")
    res = list(stage_job.starmap(JOBS, return_exceptions=True))
    try:
        res.append(base_job.remote())
    except Exception as e:  # noqa: BLE001  (reported; the gate of the loop reads every stage folder)
        res.append(dict(name="olmo2_base", error=repr(e)))
    return [r if isinstance(r, dict) else dict(error=repr(r)) for r in res]


@app.local_entrypoint()
def main():
    words = require_approval()
    print(f"THRESHOLDS.md approved: {words!r}", flush=True)
    w = worst_usd()
    print(f"cost guard: estimate about ${EST_USD:.2f}; worst case ${w:.2f} (every container at its timeout); "
          f"cap ${CAP_USD:.2f}", flush=True)
    if w > CAP_USD:
        raise SystemExit("the worst case is above the cap; no job was started")
    res = orchestrate.remote()
    print(json.dumps(res, indent=1, default=repr))
    bad = [r for r in res if r.get("error") or r.get("exit") or not r.get("gate_passed")]
    print("copy the outputs with:\n  .venv/bin/modal volume get persona-gpu-runs-261112 position_axis_read "
          f"{THIS}/runs/")
    if bad:
        raise SystemExit(f"{len(bad)} jobs failed or did not pass gate R1; see above")
