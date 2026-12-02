"""Dedicated L4 container and outputs; shared model cache is read-only."""
import hashlib
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE = "/root/task_preference_pilot"
GPU_TIMEOUT = 1200
RUN_NAME = "pilot_attempt3"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                      "safetensors==0.8.0", "hf-xet==1.7.1")
         .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
               "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
         .add_local_dir(HERE, REMOTE, ignore=["results/**", "__pycache__/**", ".pytest_cache/**"]))
app = modal.App("persona-task-pref-pilot-261120", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2).with_mount_options(read_only=True)
outputs = modal.Volume.from_name("persona-task-pref-pilot-261120", version=2, create_if_missing=True)


@app.function(gpu="L4", cpu=4, memory=32768, timeout=GPU_TIMEOUT, retries=0, max_containers=1,
              scaledown_window=10, volumes={"/weights": weights, "/out": outputs})
def pilot_job():
    import subprocess
    import sys
    import time
    out = Path(f"/out/{RUN_NAME}")
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        with (out / "run.log").open("x") as log:
            result = subprocess.run([sys.executable, "-I", f"{REMOTE}/pilot.py", "score", "--out", str(out),
                                     "--stages", "instruct", "--frames", "native,bare"],
                                    stdout=log, stderr=subprocess.STDOUT, timeout=1100)
        (out / "exit.json").write_text(json.dumps({"exit_code": result.returncode, "seconds": time.monotonic()-started}))
        if result.returncode:
            raise RuntimeError((out / "run.log").read_text()[-5000:])
    except Exception as exc:
        (out / "error.json").write_text(json.dumps({"error": repr(exc), "seconds": time.monotonic()-started}))
        raise
    finally:
        outputs.commit()
    return {p.name: {"text": p.read_text(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in out.iterdir() if p.is_file()}


@app.local_entrypoint()
def main():
    receipt_path = HERE / "results/launch_attempt3.json"
    if receipt_path.exists():
        raise FileExistsError("a detached dispatch receipt already exists; do not duplicate the call")
    call = pilot_job.spawn()
    receipt = dict(function_call_id=call.object_id, function_id=pilot_job.object_id,
                   app_id=app.app_id, remote_path=RUN_NAME, volume="persona-task-pref-pilot-261120")
    receipt_path.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt))
