"""Modal launcher for the fixed-reply variants (rules: THRESHOLDS.md). One A100-80GB job: the two checks, then the
five replies on pod A's 4,200 prompts. Weights and outputs use the volumes of ../261112_modal_gpu/modal_runs.py; this
job reads full/c3/ on the outputs volume and writes only under fixed_reply/.

  .venv/bin/modal run --detach experiments/q1_emergence/261113_fixed_reply_variants/modal_fixed_reply.py --step full   # GPU, owner go
  .venv/bin/modal run experiments/q1_emergence/261113_fixed_reply_variants/modal_fixed_reply.py --step smoke           # 32 prompts
  .venv/bin/modal volume get persona-gpu-runs-261112 fixed_reply/full experiments/q1_emergence/261113_fixed_reply_variants/run_full
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
EXP = f"{ROOT}/experiments/q1_emergence"
CONTROL, THIS = "261112_instruct_prompt_only", "261113_fixed_reply_variants"
GPU = "A100-80GB"  # the card of pod A and of the control
TIMEOUT = {"smoke": 600, "full": 1200}  # hard stop in seconds; the worst-case bill is this time on one GPU

local = REPO / "experiments/q1_emergence"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==4.47.1", "tokenizers==0.21.0", "numpy==2.5.2", "huggingface_hub==0.36.2",
                      "safetensors==0.8.0", "hf-xet==1.7.1")
         .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
         .add_local_file(REPO / "src/manifold_persona/rows.py", f"{ROOT}/src/manifold_persona/rows.py")
         .add_local_file(local / CONTROL / "extract_c3.py", f"{EXP}/{CONTROL}/extract_c3.py")
         .add_local_dir(local / CONTROL / "inputs", f"{EXP}/{CONTROL}/inputs")
         .add_local_file(local / CONTROL / "run_c3_full/SHA256SUMS.txt", f"{EXP}/{CONTROL}/run_c3_full/SHA256SUMS.txt")
         .add_local_file(HERE / "extract_replies.py", f"{EXP}/{THIS}/extract_replies.py")
         .add_local_file(HERE / "replies.json", f"{EXP}/{THIS}/replies.json"))
app = modal.App("persona-fixed-reply-261113", image=image)
weights = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def gpu_job(step, tag):
    import os
    import subprocess
    import sys
    from pathlib import Path as P
    base = P("/out/fixed_reply")
    base.mkdir(parents=True, exist_ok=True)
    out, log = base / tag, base / f"{tag}.log"
    cmd = [sys.executable, "-I", f"{EXP}/{THIS}/extract_replies.py", "--old_c3", "/out/full/c3", "--out", str(out),
           "--device", "cuda"] + (["--limit", "32"] if step == "smoke" else [])
    print("$", " ".join(cmd), flush=True)
    try:
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env={**os.environ, "HF_HUB_OFFLINE": "1"})
            for line in p.stdout:
                if "warn" not in line.lower():
                    sys.stdout.write(line)
                f.write(line)
            if p.wait():
                raise RuntimeError(f"extract_replies.py exited {p.returncode}; log {log}")
    finally:
        outputs.commit()
    man = json.loads((out / "manifest.json").read_text())
    return dict(step=step, out=str(out), n_prompts=man["n_prompts"], environment_check=man["environment_check"],
                old_check=man["old_check"], seconds_per_reply=man["seconds_per_reply"], seconds=man["seconds"],
                device=man["versions"]["device"])


VOLUMES = {"/weights": weights, "/out": outputs}


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, max_containers=1, volumes=VOLUMES)
def smoke_job(tag):
    return gpu_job("smoke", tag)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, max_containers=1, volumes=VOLUMES)
def full_job(tag):
    return gpu_job("full", tag)


@app.local_entrypoint()
def main(step: str = "smoke", tag: str = ""):
    if step not in ("smoke", "full"):
        raise SystemExit("step must be smoke or full")
    fn = smoke_job if step == "smoke" else full_job
    print(json.dumps(fn.remote(tag or step), indent=1))
