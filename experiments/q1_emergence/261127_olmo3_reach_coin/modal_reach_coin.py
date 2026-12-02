"""Modal launcher of Reach on OLMo-3 (rules: THRESHOLDS.md here, DRAFT; job: reach_coin.py score, which runs the
OLMo-2 coinflip.py and pref_probe.py unchanged with the OLMo-3 settings). One A100-80GB container for each stage, in
parallel. Weights: volume persona-olmo3-7b-weights-261118 (HF_HOME=/weights/hf, offline). Outputs: volume
persona-gpu-runs-261112 under reach_coin_olmo3/<step>/<stage>/.

Guards, before any container starts:
- THRESHOLDS.md must be approved (approved_hashes.json, field "approved", not "PENDING"), and the rule files must equal
  their pins there.
- Cost guard: the GPU-minute estimate and the hard stop are printed; a launch stops if the hard stop of this step is
  above GUARD_USD.
- full: the local smoke read (runs/gen/smoke/read.json) must exist, cover four stages, and pass the coin input checks.
  The full step runs only the probe frames whose precondition passed at smoke (pilot THRESHOLDS.md lines 28-29). A
  frame that failed is not run: for the interview frame this stops the base comparison here.
- full, in the container: a smoke of the same stage and code must exist on the volume.

Detached-safe: run with "modal run --detach"; each container writes its cells one by one (atomic) and commits the
volume every 300 seconds and at the end; a new launch skips finished cells of the same code.

  .venv/bin/python -I experiments/q1_emergence/261127_olmo3_reach_coin/reach_coin.py estimate      # no Modal call
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_reach_coin/modal_reach_coin.py --step smoke
  .venv/bin/modal volume get --force persona-gpu-runs-261112 reach_coin_olmo3/smoke experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/
  .venv/bin/python -I experiments/q1_emergence/261127_olmo3_reach_coin/reach_coin.py read --gen experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/smoke
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_reach_coin/modal_reach_coin.py --step full
  .venv/bin/modal volume get --force persona-gpu-runs-261112 reach_coin_olmo3/full experiments/q1_emergence/261127_olmo3_reach_coin/runs/gen/
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261127_olmo3_reach_coin"
CF = f"{E}/261112_coinflip_stages"
FILES = [f"{CF}/coinflip.py", f"{CF}/pref_probe.py", f"{CF}/length_check.py", f"{CF}/tasks.json",
         f"{CF}/THRESHOLDS.md", f"{CF}/THRESHOLDS_pref_probe.md", f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{THIS}/reach_coin.py", f"{THIS}/controls.json", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json"]
GPU = "A100-80GB"
STAGES = ("base", "sft", "dpo", "instruct")
TIMEOUT = {"smoke": 1200, "full": 1800}  # hard stop in seconds for one stage container
GUARD_USD = 12.0  # agent's guard, not an owner cap: above the hard stop of smoke + full (200 GPU minutes, $11.40)
COMMIT_EVERY = 300

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                      "safetensors==0.8.0", "hf-xet==1.7.1")  # the image of 261120_olmo3_reach; scoring needs no scipy
         .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}))
for f in FILES:
    image = image.add_local_file(REPO / f, f"{ROOT}/{f}")
app = modal.App("persona-olmo3-reach-coin-261127", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "reach_coin" in sys.modules:
        return sys.modules["reach_coin"]
    spec = importlib.util.spec_from_file_location("reach_coin", REPO / THIS / "reach_coin.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reach_coin"] = mod
    spec.loader.exec_module(mod)
    return mod


def out_dir(step, stage):
    return Path(f"/out/reach_coin_olmo3/{step}/{stage}")


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 300 seconds and at the
    end. A non-zero exit, or a failed commit, raises."""
    import subprocess
    import sys
    import threading
    stop, errors = threading.Event(), []

    def committer():
        while not stop.wait(COMMIT_EVERY):
            try:
                outputs.commit()
            except Exception as e:  # noqa: BLE001  (reported after the child ends)
                errors.append(repr(e))

    t = threading.Thread(target=committer, daemon=True)
    t.start()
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


def require_smoke(stage):
    """The full step needs a finished smoke of the same stage, made with the same code."""
    W = wrapper()
    f = out_dir("smoke", stage) / f"manifest_{stage}.json"
    if not f.exists():
        raise RuntimeError(f"no smoke result for {stage}; run --step smoke first")
    m = json.loads(f.read_text())
    if m["code"] != W.code_hashes() or not m["inputs_checked"]:
        raise RuntimeError(f"{stage}: the smoke ran with other code; run the smoke again")


def job(stage, step, frames):
    import sys
    outputs.reload()
    if step == "full":
        require_smoke(stage)
    out = out_dir(step, stage)
    out.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/reach_coin.py", "score", "--stage", stage, "--step", step,
             "--out", str(out), "--frames", ",".join(frames)], str(out / "run.log"))
    m = json.loads((out / f"manifest_{stage}.json").read_text())
    return dict(stage=stage, step=step, out=str(out), cells=m["cells"], seconds=m["seconds"],
                inputs=(out / f"inputs_{stage}.txt").read_text())


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, scaledown_window=10,
              max_containers=4, volumes=VOL)
def smoke_job(stage, step, frames):
    return job(stage, step, frames)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, scaledown_window=10,
              max_containers=4, volumes=VOL)
def full_job(stage, step, frames):
    return job(stage, step, frames)


def cost_guard(step, n_stages):
    W = wrapper()
    est = W.estimate()
    rate = W.USD_PER_GPU_MIN
    worst = n_stages * TIMEOUT[step] / 60
    all_worst = 4 * (TIMEOUT["smoke"] + TIMEOUT["full"]) / 60
    print(f"{step}: estimate {est[step]['gpu_min_low']:.0f} to {est[step]['gpu_min_high']:.0f} GPU minutes on {GPU} "
          f"(${est[step]['gpu_min_low'] * rate:.2f} to ${est[step]['gpu_min_high'] * rate:.2f}); hard stop "
          f"{worst:.0f} GPU minutes (${worst * rate:.2f}); smoke + full hard stop ${all_worst * rate:.2f}; "
          f"guard ${GUARD_USD:.0f}", flush=True)
    if all_worst * rate > GUARD_USD:
        raise SystemExit("the hard stop of smoke + full is above the guard; no job was started")


def full_frames(read_path):
    """The probe frames that the full step runs: those whose precondition passed at smoke. The interview frame needs
    all four stages; native and bare need SFT, DPO and Instruct."""
    p = Path(read_path)
    if not p.exists():
        raise SystemExit(f"no smoke read at {p}; fetch the smoke and run reach_coin.py read first")
    r = json.loads(p.read_text())
    if r["n_stages"] != 4 or not r["all_complete"] or not r["all_inputs_checked"] or not r["all_code_equal"]:
        raise SystemExit("the smoke read is incomplete, made with other code, or its inputs were not checked")
    frames = [f for f in ("interview", "native", "bare") if r["precondition"].get(f"{f}_pass_all")]
    for f in ("interview", "native", "bare"):
        if f not in frames:
            print(f"probe frame {f}: the precondition FAILED at smoke; the full step does not run it"
                  + ("; the base comparison stops here" if f == "interview" else ""), flush=True)
    return frames


@app.local_entrypoint()
def main(step: str = "smoke", stages: str = "base,sft,dpo,instruct"):
    if step not in TIMEOUT:
        raise SystemExit("step must be smoke or full")
    stage_list = stages.split(",")
    if not set(stage_list) <= set(STAGES):
        raise SystemExit(f"stages must be from {STAGES}")
    W = wrapper()
    W.require_approval()
    cost_guard(step, len(stage_list))
    frames = list(W.PROBE_FRAMES) if step == "smoke" else full_frames(HERE / "runs/gen/smoke/read.json")
    fn, failed, shown = (smoke_job if step == "smoke" else full_job), False, []
    for r in fn.starmap([(s, step, frames) for s in stage_list], return_exceptions=True):
        failed |= isinstance(r, BaseException)
        if isinstance(r, dict):
            shown.append(r.pop("inputs"))
        print(json.dumps(r, indent=1, default=repr))
    if shown:
        dest = HERE / "runs" / f"inputs_{step}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(shown))
        print(f"the exact model inputs are in {dest}; read them before the next step")
    if failed:
        raise SystemExit("at least one stage failed; see above")
