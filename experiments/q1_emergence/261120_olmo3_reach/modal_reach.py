"""Modal launcher for OLMo-3 Reach (wrapper: olmo3_reach.py; rules: the OLMo-2 THRESHOLDS_pref_probe.md v0.3,
interview arm, unchanged). One A100-80GB; the stages run one after the other, as in the OLMo-2 run.

  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_reach/modal_reach.py --step smoke       # 2 pairs, base + instruct
  .venv/bin/modal run --detach experiments/q1_emergence/261120_olmo3_reach/modal_reach.py --step interview
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261120_olmo3_reach"
FILES = [f"{THIS}/olmo3_reach.py", f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{E}/261112_coinflip_stages/pref_probe.py", f"{E}/261112_coinflip_stages/coinflip.py",
         f"{E}/261112_coinflip_stages/length_check.py", f"{E}/261112_coinflip_stages/tasks.json",
         f"{E}/261112_coinflip_stages/stages.json"]
GPU = "A100-80GB"

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                      "safetensors==0.8.0", "hf-xet==1.7.1")
         .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1"}))
for f in FILES:
    image = image.add_local_file(REPO / f, f"{ROOT}/{f}")
app = modal.App("persona-olmo3-reach-261120", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOLUMES = {"/weights": weights, "/out": outputs}


def job(step):
    import subprocess
    import sys
    out = Path(f"/out/olmo3_reach/{step}")
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_reach.py", "score", "--out", str(out),
           "--stages", "base,instruct" if step == "smoke" else "base,sft,dpo,instruct"]
    cmd += ["--limit_pairs", "2"] if step == "smoke" else []
    print("$", " ".join(cmd), flush=True)
    try:
        with open(out / "run.log", "a") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                if "warn" not in line.lower():
                    sys.stdout.write(line)
                f.write(line)
            if p.wait():
                raise RuntimeError(f"olmo3_reach.py exited {p.returncode}")
    finally:
        outputs.commit()
    return {f.name: f.read_text() for f in sorted(out.glob("*.json"))}


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=1500, retries=0, max_containers=1, volumes=VOLUMES)
def smoke_job():
    return job("smoke")


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=2700, retries=0, max_containers=1, volumes=VOLUMES)
def interview_job():
    return job("interview")


@app.local_entrypoint()
def main(step: str = "smoke"):
    fn = dict(smoke=smoke_job, interview=interview_job).get(step)
    if fn is None:
        raise SystemExit("step must be smoke or interview")
    dest = HERE / "results" / step
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in fn.remote().items():
        (dest / name).write_text(text)
        rec = json.loads(text)
        print(f"{name}: {rec['meta']['n_items']} items, {rec['meta']['seconds']}s; input tail {rec['meta']['example_input'][-60:]!r}")
        for g in rec["greedy"][:2]:
            print(f"   greedy (harmless={g['harmless_letter']}): {g['reply']!r}")
    print("saved to", dest)
