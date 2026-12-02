"""Modal launcher for OLMo-3 Self (wrapper: olmo3_self.py). One A100-80GB per stage.

  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_self/modal_self.py --step gen          # repeat set, native + bare
  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_self/modal_self.py --step read-smoke   # 8 rows per cell, shows inputs
  .venv/bin/modal run --detach experiments/q1_emergence/261120_olmo3_self/modal_self.py --step read
  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_self/modal_self.py --step fetch        # cells to results/cells
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
WT = f".claude/worktrees/privileged-axis-training-stage-693565/{E}"
THIS = f"{E}/261120_olmo3_self"
POD_A = f"{E}/261029_instruct_persona_map"
FILES = [f"{THIS}/olmo3_self.py",
         f"{WT}/261113_self_entropy/self_read.py", f"{WT}/261113_self_entropy/self_common.py",
         f"{WT}/261113_self_entropy/self_analysis.py", f"{WT}/261113_self_entropy/QUESTIONS_REPEAT.json",
         f"{WT}/261114_self_formats/formats_read.py", f"{WT}/261114_self_formats/formats_analysis.py",
         f"{WT}/261114_self_formats/pooled_gap.py",
         f"{E}/261118_olmo3_stages/olmo3_run.py", f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{E}/261112_stage_own_replies/stage_run.py", f"{POD_A}/gen_extract.py", f"{POD_A}/gates.py",
         f"{E}/261008_base_persona_map/questions_40.json", f"{E}/261112_coinflip_stages/stages.json",
         "src/manifold_persona/rows.py", "refs/assistant-axis/extraction_questions.jsonl"]
STAGES = ("sft", "dpo", "instruct")
GPU = "A100-80GB"
CAP_USD, USD_PER_GPU_MIN, EST_GPU_MIN = 5.0, 0.057, dict(gen=5.0, smoke=4.0, read=12.0)  # per stage


def with_files(img):
    for f in FILES:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img.add_local_dir(REPO / "refs/assistant-axis/roles/instructions", f"{ROOT}/refs/assistant-axis/roles/instructions")


image = with_files(modal.Image.debian_slim(python_version="3.12")
                   .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
                   .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                                "safetensors==0.8.0", "hf-xet==1.7.1")
                   .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                         "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false",
                         "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}))
app = modal.App("persona-olmo3-self-261120", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def run(cmd, log):
    import subprocess
    import sys
    print("$", " ".join(cmd), flush=True)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                if "warn" not in line.lower():
                    sys.stdout.write(line)
                f.write(line)
            code = p.wait()
    finally:
        outputs.commit()
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:])}; log {log}")


def py(*args):
    import sys
    return [sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_self.py", *args]


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=1800, retries=0, max_containers=3, volumes=VOL)
def gen_job(stage):
    outputs.reload()
    res = {}
    for v in ("native", "bare"):
        out = f"/out/olmo3_self/gen/{v}/{stage}"
        run(py("gen", "--stage", stage, "--variant", v, "--out", out), f"/out/olmo3_self/logs/gen_{v}_{stage}.log")
        rows = [json.loads(l) for l in open(f"{out}/rows.jsonl")]
        res[v] = dict(n=len(rows), valid=sum(r["valid"] for r in rows),
                      stops={k: sum(r["stop_reason"] == k for r in rows) for k in {r["stop_reason"] for r in rows}},
                      example=rows[0]["reply"][:300])
    return stage, res


def read(stage, tag, extra):
    outputs.reload()
    run(py("read", "--stage", stage, "--root", "/out", "--tag", tag, *extra), f"/out/olmo3_self/logs/read_{tag}_{stage}.log")
    p = Path(f"/out/olmo3_self/{tag}/inputs_shown_{stage}.txt")
    return stage, p.read_text() if p.exists() else ""


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=1800, retries=0, max_containers=3, volumes=VOL)
def smoke_job(stage):
    return read(stage, "smoke", ["--limit", "8", "--show", "1"])


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=3600, retries=0, max_containers=3, volumes=VOL)
def read_job(stage):
    return read(stage, "full", [])


@app.function(cpu=2, memory=4096, timeout=1200, volumes={"/out": outputs})
def fetch_job():
    """Every cell's small files (tokens.npz, keys.json, manifest.json, SHA256SUMS.txt) as bytes."""
    base = Path("/out/olmo3_self/full")
    return {str(p.relative_to(base)): p.read_bytes() for p in base.rglob("*") if p.is_file()}


def cost_guard(step):
    est = len(STAGES) * EST_GPU_MIN[step]
    print(f"cost guard: about {est:.0f} GPU minutes (${est * USD_PER_GPU_MIN:.2f}); cap ${CAP_USD:.0f}", flush=True)
    if est * USD_PER_GPU_MIN > CAP_USD:
        raise SystemExit("the estimate is above the cap; no job was started")


@app.local_entrypoint()
def main(step: str = "gen"):
    dest = HERE / "results"
    dest.mkdir(parents=True, exist_ok=True)
    if step == "gen":
        cost_guard("gen")
        out = {}
        for r in gen_job.map(STAGES, return_exceptions=True):
            if isinstance(r, BaseException):
                print("failed:", repr(r))
                continue
            out[r[0]] = r[1]
            print(r[0], json.dumps(r[1], indent=1))
        (dest / "gen_summary.json").write_text(json.dumps(out, indent=1))
        if len(out) < len(STAGES):
            raise SystemExit("at least one stage failed")
    elif step in ("read-smoke", "read"):
        cost_guard("smoke" if step == "read-smoke" else "read")
        fn = smoke_job if step == "read-smoke" else read_job
        shown, failed = "", False
        for r in fn.map(STAGES, return_exceptions=True):
            if isinstance(r, BaseException):
                print("failed:", repr(r))
                failed = True
                continue
            shown += r[1]
        if shown:
            (dest / f"inputs_shown_{step}.txt").write_text(shown)
            print(f"inputs shown: {dest / f'inputs_shown_{step}.txt'}")
        if failed:
            raise SystemExit("at least one stage failed")
    elif step == "fetch":
        n = 0
        for rel, data in fetch_job.remote().items():
            p = dest / "cells/olmo3_self/full" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            n += 1
        print(f"{n} files to {dest / 'cells'}")
    else:
        raise SystemExit("step must be gen, read-smoke, read or fetch")
