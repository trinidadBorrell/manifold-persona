"""Modal launcher, OLMo-3 Self with the base cells (rules: THRESHOLDS.md here, DRAFT; wrapper: olmo3_self_base.py).
One A100-80GB per model (base, SFT) and phase. Phase gen: the model writes its interview texts. Phase read: it reads
its cells (base 66, SFT 4). Weights: volume persona-olmo3-7b-weights-261118 (HF_HOME=/weights/hf). Outputs: volume
persona-gpu-runs-261112 under olmo3_self_base/<step>/.

Guards, before any container starts:
- THRESHOLDS.md must be approved (approved_hashes.json, field "approved"), and the rule files must equal their pins.
- Cost guard: the estimate of smoke and full together must be under the $5 cap.
- full, in the container: a passed smoke of the same code must exist on the volume for that model and phase.
A container commits the outputs volume every 300 seconds and at its end. A finished cell or text is kept on a rerun
(same code), so a stopped or lost run resumes where it stopped. The smoke dumps 2 exact model inputs per cell type.

  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_self_base/modal_self_base.py --step smoke
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_self_base/modal_self_base.py --step full
  .venv/bin/modal volume get persona-gpu-runs-261112 olmo3_self_base/smoke experiments/q1_emergence/261127_olmo3_self_base/runs/
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
WT = f".claude/worktrees/privileged-axis-training-stage-693565/{E}"
THIS = f"{E}/261127_olmo3_self_base"
FILES = [f"{THIS}/olmo3_self_base.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json",
         f"{WT}/261113_self_entropy/self_common.py", f"{WT}/261113_self_entropy/self_gen.py",
         f"{WT}/261113_self_entropy/self_read.py", f"{WT}/261113_self_entropy/self_analysis.py",
         f"{WT}/261113_self_entropy/QUESTIONS_REPEAT.json", f"{WT}/261113_self_entropy/THRESHOLDS.md",
         f"{WT}/261114_self_formats/formats_read.py", f"{WT}/261114_self_formats/formats_analysis.py",
         f"{WT}/261114_self_formats/pooled_gap.py", f"{WT}/261114_self_formats/THRESHOLDS.md",
         f"{E}/261120_olmo3_self/olmo3_self.py", f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{E}/261008_base_persona_map/gen_extract.py", f"{E}/261008_base_persona_map/questions_40.json",
         "src/manifold_persona/rows.py", "refs/assistant-axis/extraction_questions.jsonl"]
GPU = "A100-80GB"
MODELS = ("base", "sft")
TIMEOUT = {"smoke": 1200, "full": 1800}  # hard stop in seconds for one container
OUT = "olmo3_self_base"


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
          "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}))
app = modal.App("persona-olmo3-self-base-261127", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "olmo3_self_base" in sys.modules:
        return sys.modules["olmo3_self_base"]
    spec = importlib.util.spec_from_file_location("olmo3_self_base", REPO / THIS / "olmo3_self_base.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_self_base"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 5 minutes and at the end.
    A non-zero exit, or a failed commit, raises."""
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
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    try:
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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


def job(model, phase, step):
    import sys
    outputs.reload()
    base = Path(f"/out/{OUT}/{step}")
    run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_self_base.py", "run", "--model", model, "--phase", phase,
             "--mode", step, "--root", "/out"], str(base / "logs" / f"{phase}_{model}.log"))
    rec = json.loads((base / f"{phase}_{model}.json").read_text())
    shown = base / f"inputs_shown_{model}.txt"
    return dict(model=model, phase=phase, step=step, record=rec,
                inputs_shown=shown.read_text() if phase == "read" and step == "smoke" and shown.exists() else None)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, scaledown_window=10,
              max_containers=2, volumes=VOL)
def smoke_job(model, phase):
    return job(model, phase, "smoke")


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, scaledown_window=10,
              max_containers=2, volumes=VOL)
def full_job(model, phase):
    return job(model, phase, "full")


def cost_guard(step):
    """Print the estimate of this step and of the whole run; stop above the cap. Returns the estimate."""
    W = wrapper()
    est = W.estimate()
    worst = 2 * 2 * TIMEOUT[step] / 60
    print(f"step {step}: about {est['steps'][step]['gpu_min']:.0f} GPU minutes (${est['steps'][step]['usd']:.2f}); "
          f"hard stop {worst:.0f} GPU minutes (${worst * W.USD_PER_GPU_MIN:.2f}). Whole run: "
          f"{est['total_gpu_min']:.0f} GPU minutes (${est['total_usd']:.2f}); cap ${W.CAP_USD:.0f}. "
          f"Spend so far is not tracked here: `modal billing report`.", flush=True)
    if est["total_usd"] > W.CAP_USD:
        raise SystemExit("the estimate is above the cap; no job was started")
    return est


def guard(step):
    """Every check that runs before a container starts. Raises SystemExit when one fails."""
    if step not in ("smoke", "full"):
        raise SystemExit("step must be smoke or full")
    W = wrapper()
    W.check_pins()
    W.require_approval()
    return cost_guard(step)


@app.local_entrypoint()
def main(step: str = "smoke"):
    guard(step)
    fn = smoke_job if step == "smoke" else full_job
    failed, shown = False, []
    for phase in ("gen", "read"):  # base reads SFT's interview text and SFT reads base's: gen of both first
        for r in fn.starmap([(m, phase) for m in MODELS], return_exceptions=True):
            if isinstance(r, BaseException):
                failed = True
                print(f"FAILED ({phase}):", repr(r))
                continue
            if r.get("inputs_shown"):
                shown.append(r.pop("inputs_shown"))
            print(json.dumps({k: v for k, v in r.items() if k != "record"}, indent=1),
                  json.dumps({k: v for k, v in r["record"].items() if k not in ("cells", "code")}, indent=1, default=repr))
        if failed:
            raise SystemExit(f"at least one {phase} job failed; nothing more starts. Rerun the same step to resume.")
    if shown:
        dest = HERE / "runs" / f"inputs_shown_{step}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(shown))
        print(f"C1: the exact model inputs are in {dest}; read them before the next step")
