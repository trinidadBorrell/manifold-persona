"""Modal launcher of the OLMo-3 cross-role reads (rules: THRESHOLDS.md here; job: olmo3_cross_role.py read, which runs
the OLMo-2 cr_read.py with the OLMo-3 settings). Six jobs for each variant, one A100-80GB each, in parallel: SFT, DPO
and Instruct each read their own replies; base reads the replies of SFT, DPO and Instruct, one job for each writer.
Weights: volume persona-olmo3-7b-weights-261118 (HF_HOME=/weights/hf). Texts and outputs: volume
persona-gpu-runs-261112 (texts in olmo3_stages/, the G1 reference in olmo3_self/full/, outputs in
olmo3_cross_role/<variant>/<reader>__<writer>/<step>/).

Guards, before any container starts:
- THRESHOLDS.md must be approved (approved_hashes.json, field "approved").
- Cost guard: the estimate of this step and of all steps, and the hard stop of this step, must be under the cap.
- full, in the container: a smoke of the same job, code and rule files must exist on the volume.
- A finished job of the same code and rules is kept, not read again (a rerun after a lost client goes on).
- The outputs volume is committed every 300 seconds during a job, and at its end.

  .venv/bin/python -I experiments/q1_emergence/261127_olmo3_cross_role/olmo3_cross_role.py estimate   # no Modal call
  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_cross_role/modal_cross_role_olmo3.py --step smoke --variant native
  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_cross_role/modal_cross_role_olmo3.py --step smoke --variant bare
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_cross_role/modal_cross_role_olmo3.py --step full --variant native
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_cross_role/modal_cross_role_olmo3.py --step full --variant bare
Copy a finished step's small files (cells, manifests, logs, shown inputs) to runs/gen/ here (CPU container):
  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_cross_role/modal_cross_role_olmo3.py --step fetch --variant native --of smoke
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261127_olmo3_cross_role"
WT = f".claude/worktrees/privileged-axis-training-stage-693565/{E}"
OLD = f"{WT}/261114_cross_role"
OLD_FILES = ["cr_common.py", "cr_read.py", "cr_analysis.py", "surprise_analysis.py", "THRESHOLDS.md",
             "THRESHOLDS_surprise.md", "approved_hashes.json", "surprise_rules_hash.json"]
FILES = ([f"{OLD}/{f}" for f in OLD_FILES]
         + [f"{WT}/261113_self_entropy/self_read.py", f"{E}/261118_olmo3_stages/stages_olmo3.json",
            "src/manifold_persona/rows.py", "refs/assistant-axis/extraction_questions.jsonl",
            f"{THIS}/olmo3_cross_role.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json"])
GPU = "A100-80GB"
SMALL = (".npz", ".json", ".txt", ".log")  # what fetch copies


def with_files(img):
    for f in FILES:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img.add_local_dir(REPO / "refs/assistant-axis/roles/instructions", f"{ROOT}/refs/assistant-axis/roles/instructions")


image = with_files(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
    .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                 "safetensors==0.8.0", "hf-xet==1.7.1")
    .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}))
app = modal.App("persona-olmo3-cross-role-261127", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "olmo3_cross_role" in sys.modules:
        return sys.modules["olmo3_cross_role"]
    spec = importlib.util.spec_from_file_location("olmo3_cross_role", REPO / THIS / "olmo3_cross_role.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_cross_role"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 5 minutes. A non-zero
    exit, or a failed commit, raises."""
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
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:])}; log {log}")
    if errors:
        raise RuntimeError(f"volume commit failed during the run: {errors[:3]}")


def job(variant, reader, writer, step):
    import sys
    W = wrapper()
    outputs.reload()
    limit = W.SMOKE_Q if step == "smoke" else 0
    if W.job_state("/out", variant, reader, writer, step, limit) == "done":
        return dict(variant=variant, reader=reader, writer=writer, step=step, kept=True)
    if step == "full":
        W.require_smoke("/out", variant, reader, writer)
    jd = W.job_dir("/out", variant, reader, writer, step)
    run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_cross_role.py", "read", "--variant", variant, "--reader",
             reader, "--writer", writer, "--root", "/out", "--step", step]
            + (["--limit", str(limit), "--show", str(W.SHOW)] if step == "smoke" else []),
            str(jd.parent / f"{step}.log"))
    rec = json.loads((jd / f"{reader}.json").read_text())
    return dict(variant=variant, reader=reader, writer=writer, step=step, kept=False, g1_passed=rec["g1_passed"],
                seconds=rec["seconds"], cells=rec["cells"])


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=600, retries=0, scaledown_window=10, max_containers=6,
              volumes=VOL)
def smoke_job(variant, reader, writer, step):
    return job(variant, reader, writer, step)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=1200, retries=0, scaledown_window=10, max_containers=6,
              volumes=VOL)
def full_job(variant, reader, writer, step):
    return job(variant, reader, writer, step)


@app.function(cpu=2, memory=4096, timeout=600, volumes={"/out": outputs})
def fetch_job(variant, of):
    """The small files of one variant's step, as bytes, by their path under /out."""
    outputs.reload()
    W = wrapper()
    base = Path("/out") / W.OUT / variant
    out = {}
    for p in base.rglob("*"):
        rel = p.relative_to(base).parts
        if p.is_file() and p.suffix in SMALL and len(rel) >= 2 and (rel[1] == of or rel[-1] == f"{of}.log"):
            out[str(p.relative_to("/out"))] = p.read_bytes()
    return out


def cost_guard(step):
    """Print the estimate of this step and of all steps; stop when the estimate or the hard stop is above the cap."""
    W = wrapper()
    est = W.estimate(step)
    minutes = sum(est.values())
    worst = len(W.JOBS) * W.TIMEOUT[step] / 60
    rate = W.USD_PER_GPU_MIN
    _, all_min, all_usd = W.estimate_all()
    print(f"{step}, one variant: about {minutes:.0f} GPU minutes on {GPU} (${minutes * rate:.2f} at ${rate}/min); hard "
          f"stop {worst:.0f} GPU minutes (${worst * rate:.2f}). All steps, both variants: {all_min:.0f} GPU minutes "
          f"(${all_usd:.2f}). Cap ${W.CAP_USD:.0f}.", flush=True)
    if worst * rate > W.CAP_USD or all_usd > W.CAP_USD:
        raise SystemExit("the estimate or the hard stop is above the cap; no job was started")


@app.local_entrypoint()
def main(step: str = "smoke", variant: str = "native", of: str = "smoke"):
    W = wrapper()
    if step not in ("smoke", "full", "fetch") or variant not in W.VARIANTS or of not in ("smoke", "full"):
        raise SystemExit("step: smoke, full or fetch; variant: native or bare; of: smoke or full")
    if step == "fetch":
        n = 0
        for rel, data in fetch_job.remote(variant, of).items():
            p = HERE / "runs" / "gen" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            n += 1
        print(f"{n} files of {variant} {of} to {HERE / 'runs' / 'gen'}")
        return
    W.require_approval()
    W.check_pins()
    W.check_rule_files()
    if W.TIMEOUT[step] != {"smoke": 600, "full": 1200}[step]:
        raise SystemExit("the timeouts of the wrapper and of this launcher differ")
    cost_guard(step)
    fn, failed = (smoke_job if step == "smoke" else full_job), False
    for r in fn.starmap([(variant, rd, wr, step) for rd, wr in W.JOBS], return_exceptions=True):
        failed |= isinstance(r, BaseException) or (isinstance(r, dict) and r.get("g1_passed") is False)
        print(json.dumps(r, indent=1, default=repr))
    if failed:
        raise SystemExit("at least one job failed or G1 did not pass; see above")
    print(f"done. Next: --step fetch --variant {variant} --of {step}")
