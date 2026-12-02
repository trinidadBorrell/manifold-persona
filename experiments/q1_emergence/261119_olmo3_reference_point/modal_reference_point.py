"""Modal launcher for the OLMo-3 reference point test (rules: THRESHOLDS.md). Three OLMo-3 7B stages (SFT, DPO,
Instruct), one A100-80GB each; each job runs the native and the bare variant. Forward passes only, on the stored
replies of ../261118_olmo3_stages. Image and weights: the OLMo-3 run's (transformers 4.57.1). Outputs: the shared
outputs volume under olmo3_reference_point/, and a copy of each file in results/ here.

  .venv/bin/modal run experiments/q1_emergence/261119_olmo3_reference_point/modal_reference_point.py --step dist    # CPU
  .venv/bin/modal run experiments/q1_emergence/261119_olmo3_reference_point/modal_reference_point.py --step smoke   # 2 questions, prints inputs
  .venv/bin/modal run --detach experiments/q1_emergence/261119_olmo3_reference_point/modal_reference_point.py --step full

full needs a smoke of the same code for each stage and variant. --smoke names the smoke folder (a new name after a
code change).
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261119_olmo3_reference_point"
OLD = f".claude/worktrees/privileged-axis-training-stage-693565/{E}"
FILES = ["refs/assistant-axis/extraction_questions.jsonl", f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{OLD}/261114_yardstick_test/yardstick_run.py", f"{OLD}/261114_yardstick_test/yardstick_analysis.py",
         f"{OLD}/261114_reference_test/reference_run.py", f"{OLD}/261113_self_entropy/self_read.py",
         f"{THIS}/olmo3_reference_point.py", f"{THIS}/THRESHOLDS.md"]
GPU = "A100-80GB"
STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("native", "bare")
SMOKE_QUESTIONS = 2
TIMEOUT = dict(smoke=1200, full=3600)  # hard stops in seconds, per stage (both variants)

# Cost guard. Basis: the OLMo-2 run of 14 Nov ($1.69 for distances, smoke and full of one variant); here two variants
# and two model loads per stage.
CAP_USD, USD_PER_GPU_MIN = 8.0, 0.057
EST_MIN = dict(smoke=8.0, full=24.0)  # GPU minutes per stage, both variants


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
app = modal.App("persona-olmo3-reference-point-261119", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "olmo3_reference_point" in sys.modules:
        return sys.modules["olmo3_reference_point"]
    spec = importlib.util.spec_from_file_location("olmo3_reference_point", REPO / THIS / "olmo3_reference_point.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_reference_point"] = mod
    spec.loader.exec_module(mod)
    return mod


def cost_guard(step, names):
    total = len(STAGES) * sum(EST_MIN.values())
    worst = len(names) * TIMEOUT[step] / 60
    print(f"cost guard, step {step}: about {len(names) * EST_MIN[step]:.0f} GPU minutes (${len(names) * EST_MIN[step] * USD_PER_GPU_MIN:.2f}); "
          f"hard stop of this launch at {worst:.0f} GPU minutes (${worst * USD_PER_GPU_MIN:.2f}).")
    print(f"whole run (smoke + full): about {total:.0f} GPU minutes (${total * USD_PER_GPU_MIN:.2f}); cap ${CAP_USD:.0f}.")
    if total * USD_PER_GPU_MIN > CAP_USD:
        raise SystemExit("the estimate is above the cap; no job was started")


def run(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume at the end. A non-zero exit raises."""
    import os
    import subprocess
    import sys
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
        outputs.commit()
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:10])}; log {log}")


@app.function(cpu=4, memory=32768, timeout=1800, retries=0, volumes={"/out": outputs})
def dist_job():
    import sys
    W = wrapper()
    outputs.reload()
    run([sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_reference_point.py", "distances", "--root", "/out"],
        f"/out/{W.OUT}/logs/distances.log")
    return {v: (Path("/out") / W.OUT / f"distances_{v}.json").read_text() for v in VARIANTS}


def stage(name, step, smoke):
    """Both variants of one stage; returns {variant: stage file text}."""
    import sys
    W = wrapper()
    outputs.reload()
    tag = smoke if step == "smoke" else "full"
    out = {}
    for v in VARIANTS:
        if step == "full":  # a full run needs this stage's smoke of the same code
            p = W.stage_path("/out", v, smoke, name)
            if not p.exists():
                raise RuntimeError(f"{name} {v}: no smoke result at {p}; run --step smoke first")
            if json.loads(p.read_text())["code"] != W.code_hashes():
                raise RuntimeError(f"{name} {v}: the smoke ran other code; run --step smoke again (a new --smoke name)")
        run([sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_reference_point.py", "run", "--stage", name, "--variant", v,
             "--root", "/out", "--tag", tag] + (["--limit", str(SMOKE_QUESTIONS), "--show"] if step == "smoke" else []),
            f"/out/{W.OUT}/{v}/{tag}/logs/stage_{name}.log")
        out[v] = W.stage_path("/out", v, tag, name).read_text()
    return out


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, scaledown_window=10, max_containers=3, volumes=VOL)
def smoke_job(name, smoke):
    return stage(name, "smoke", smoke)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, scaledown_window=10, max_containers=3, volumes=VOL)
def full_job(name, smoke):
    return stage(name, "full", smoke)


def launch(fn, names, smoke, tag):
    """Every job starts at once; each stage file is saved here; one failure stops the entrypoint after all jobs end."""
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
            (dest / f"{m}.json").write_text(text)
            rec = json.loads(text)
            recs[(m, v)] = rec
            print(f"{m} {v}: {sum(len(c['p_me']) for j in rec['cells'].values() for c in j.values())} judge rows, {rec['seconds']}s")
    if failed:
        raise SystemExit("at least one job failed; see above")
    return recs


@app.local_entrypoint()
def main(step: str = "smoke", stages: str = "", smoke: str = "smoke"):
    names = stages.split(",") if stages else list(STAGES)
    if step == "dist":
        dest = HERE / "results"
        dest.mkdir(parents=True, exist_ok=True)
        for v, text in dist_job.remote().items():
            (dest / f"distances_{v}.json").write_text(text)
        print(f"distances saved to {dest}")
    elif step == "smoke":
        cost_guard("smoke", names)
        recs = launch(smoke_job, names, smoke, smoke)
        shown = HERE / "results" / f"inputs_shown_{smoke}.txt"
        shown.write_text("".join(recs[(m, v)]["shown"] for m in names for v in VARIANTS if (m, v) in recs))
        print(f"K1: the inputs and the raw answers are in {shown}. The owner reads them before the full run.")
    elif step == "full":
        cost_guard("full", names)
        launch(full_job, names, smoke, "full")
    else:
        raise SystemExit("step must be dist, smoke or full")
