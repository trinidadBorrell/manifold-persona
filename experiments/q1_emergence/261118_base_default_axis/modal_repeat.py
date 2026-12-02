"""Modal launcher for the 5 repeats with new base default replies (rules: THRESHOLDS_repeat.md). Weights come from the
volume that ../261112_modal_gpu/modal_runs.py filled; outputs go to the shared outputs volume under base_default_axis/.

  .venv/bin/modal run experiments/q1_emergence/261118_base_default_axis/modal_repeat.py --step smoke
  .venv/bin/modal run experiments/q1_emergence/261118_base_default_axis/modal_repeat.py --step full
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
EXP = f"{ROOT}/experiments/q1_emergence"
E3 = "experiments/q1_emergence/261008_base_persona_map"
ME = "experiments/q1_emergence/261118_base_default_axis"
GPU = "A100-80GB"
SEEDS = (1001, 1002, 1003, 1004, 1005)

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==4.47.1", "tokenizers==0.21.0", "numpy==2.5.2", "huggingface_hub==0.36.2",
                      "safetensors==0.8.0", "hf-xet==1.7.1")
         .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
               "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
         .add_local_file(REPO / "refs/assistant-axis/extraction_questions.jsonl",
                         f"{ROOT}/refs/assistant-axis/extraction_questions.jsonl")
         .add_local_dir(REPO / "refs/assistant-axis/roles/instructions", f"{ROOT}/refs/assistant-axis/roles/instructions")
         .add_local_file(REPO / E3 / "gen_extract.py", f"{ROOT}/{E3}/gen_extract.py")
         .add_local_file(REPO / E3 / "questions_40.json", f"{ROOT}/{E3}/questions_40.json")
         .add_local_file(REPO / E3 / "pilot_examples_final.json", f"{ROOT}/{E3}/pilot_examples_final.json")
         .add_local_file(REPO / E3 / "descriptions_third_person.json", f"{ROOT}/{E3}/descriptions_third_person.json")
         .add_local_file(HERE / "repeat_gen.py", f"{ROOT}/{ME}/repeat_gen.py")
         .add_local_dir(HERE / "stored", f"{ROOT}/{ME}/stored"))
app = modal.App("persona-base-default-axis-261118", image=image)
weights = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def run(args):
    import subprocess
    import sys
    cmd = [sys.executable, "-I", f"{ROOT}/{ME}/repeat_gen.py"] + args
    print("$", " ".join(cmd), flush=True)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        outputs.commit()
    sys.stdout.write("\n".join(l for l in p.stdout.splitlines() if "warn" not in l.lower()) + "\n")
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}: {p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def read_replies(out, n=10):
    rows = [json.loads(l) for l in open(Path(out) / "replies.jsonl")]
    return [dict(q=r["question"][:70], reply=r["reply"][:160], ended_by=r["ended_by"], valid=r["valid"]) for r in rows[:n]]


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=1800, retries=0, max_containers=1, volumes=VOL)
def smoke_job():
    fresh = run(["fresh", "--out", "/out/base_default_axis/fresh_check"])
    out = "/out/base_default_axis/smoke_seed1000"
    man = run(["gen", "--seed_offset", "1000", "--limit", "8", "--out", out])
    return dict(fresh=fresh, smoke=man, replies=read_replies(out, 8))


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=1800, retries=0, max_containers=5, volumes=VOL)
def full_job(seed):
    out = f"/out/base_default_axis/seed{seed}"
    man = run(["gen", "--seed_offset", str(seed), "--out", out])
    if man["n_valid"] < 38:
        raise RuntimeError(f"gate V failed for seed {seed}: {man['n_valid']} of 40 valid")
    return dict(seed=seed, manifest=man, replies=read_replies(out))


@app.local_entrypoint()
def main(step: str = "smoke"):
    if step == "smoke":
        print(json.dumps(smoke_job.remote(), indent=1, ensure_ascii=False))
        return
    failed = False
    for r in full_job.map(SEEDS, return_exceptions=True):
        failed |= isinstance(r, BaseException)
        print(json.dumps(r, indent=1, default=repr, ensure_ascii=False))
    if failed:
        raise SystemExit("at least one seed failed; see above")
