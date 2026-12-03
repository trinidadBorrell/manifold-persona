"""Modal launcher for Wave 2 Task G1: Prompted SFT Context-Distillation Test.

Runs OLMo-2 SFT (transformers==4.47.1) and OLMo-3 SFT (transformers==4.57.1) in parallel on A100-80GB,
plus a CPU-only container for Part 2 exact axis extraction and projection from stored /out/ arrays.
Writes ONLY under /out/g1_prompted_sft/ on persona-gpu-runs-261112; read-only on all existing folders.

Usage:
  .venv/bin/modal run experiments/q1_emergence/261203_g1_prompted_sft/modal_g1_gpu.py --step smoke
  .venv/bin/modal run experiments/q1_emergence/261203_g1_prompted_sft/modal_g1_gpu.py --step full
  .venv/bin/modal run experiments/q1_emergence/261203_g1_prompted_sft/modal_g1_gpu.py --step part2_axes
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL = modal.is_local()
REPO = HERE.parents[2] if LOCAL else Path("/root/mp")
ROOT = "/root/mp"
EXP_REL = "experiments/q1_emergence/261203_g1_prompted_sft"
GPU = "A100-80GB"

COMMON_ENV = {
    "HF_HOME": "/weights/hf",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1",
    "HF_HUB_OFFLINE": "1",
}

LOCAL_FILES = [
    ("src/manifold_persona/rows.py", f"{ROOT}/src/manifold_persona/rows.py"),
    ("experiments/q1_emergence/261112_coinflip_stages/tasks.json",
     f"{ROOT}/experiments/q1_emergence/261112_coinflip_stages/tasks.json"),
    ("experiments/q1_emergence/261008_base_persona_map/questions_40.json",
     f"{ROOT}/experiments/q1_emergence/261008_base_persona_map/questions_40.json"),
    ("refs/assistant-axis/extraction_questions.jsonl",
     f"{ROOT}/refs/assistant-axis/extraction_questions.jsonl"),
    (f"{EXP_REL}/g1_config.py", f"{ROOT}/{EXP_REL}/g1_config.py"),
    (f"{EXP_REL}/g1_worker.py", f"{ROOT}/{EXP_REL}/g1_worker.py"),
]


def add_common_files(img: modal.Image) -> modal.Image:
    if not LOCAL:
        return img
    for src_rel, dst in LOCAL_FILES:
        img = img.add_local_file(REPO / src_rel, dst)
    img = img.add_local_dir(
        REPO / "refs/assistant-axis/roles/instructions",
        f"{ROOT}/refs/assistant-axis/roles/instructions",
    )
    return img


olmo2_image = add_common_files(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
    .pip_install(
        "transformers==4.47.1",
        "tokenizers==0.21.0",
        "numpy==2.5.2",
        "huggingface_hub==0.36.2",
        "safetensors==0.8.0",
        "hf-xet==1.7.1",
    )
    .env(COMMON_ENV)
)

olmo3_image = add_common_files(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
    .pip_install(
        "transformers==4.57.1",
        "tokenizers==0.22.1",
        "numpy==2.5.2",
        "huggingface_hub==0.36.2",
        "safetensors==0.8.0",
        "hf-xet==1.7.1",
    )
    .env(COMMON_ENV)
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==1.26.4", "scipy==1.13.1")
    .env({"PYTHONUNBUFFERED": "1"})
)
if LOCAL:
    cpu_image = cpu_image.add_local_file(HERE / "g1_part2_axes.py", "/root/g1_part2_axes.py")

app = modal.App("wave2-g1-prompted-sft-261203")
vol_olmo2 = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
vol_olmo3 = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def _run_worker(model_key: str, mode: str) -> dict:
    import subprocess
    import sys

    vol_out.reload()
    out_dir = Path(f"/out/g1_prompted_sft/{mode}/{model_key}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-I",
        f"{ROOT}/{EXP_REL}/g1_worker.py",
        "--model", model_key,
        "--mode", mode,
        "--out", str(out_dir),
        "--repo", ROOT,
    ]
    print("$", " ".join(cmd), flush=True)
    log_path = out_dir / "run.log"
    try:
        with open(log_path, "w") as lf:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                sys.stdout.write(line)
                lf.write(line)
            code = p.wait()
    finally:
        vol_out.commit()
    if code != 0:
        raise RuntimeError(f"g1_worker failed ({model_key}, {mode}) exit={code}")

    manifest = json.loads((out_dir / "manifest.json").read_text())
    ret = {"manifest": manifest, "out_dir": str(out_dir)}
    if mode == "smoke":
        ret["inputs_part1"] = (out_dir / "inputs_part1.txt").read_text()
        ret["inputs_part3"] = (out_dir / "inputs_part3.txt").read_text()
        ret["part3_rows"] = [json.loads(l) for l in (out_dir / "part3_rows.jsonl").read_text().splitlines() if l.strip()]
        if model_key == "olmo2":
            ret["inputs_part2"] = (out_dir / "inputs_part2.txt").read_text()
            ret["part2_rows"] = [json.loads(l) for l in (out_dir / "part2_rows.jsonl").read_text().splitlines() if l.strip()]
    return ret


@app.function(
    image=olmo2_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=1800,
    retries=0,
    scaledown_window=10,
    volumes={"/weights": vol_olmo2, "/out": vol_out},
)
def run_olmo2_gpu(mode: str) -> dict:
    return _run_worker("olmo2", mode)


@app.function(
    image=olmo3_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=1800,
    retries=0,
    scaledown_window=10,
    volumes={"/weights": vol_olmo3, "/out": vol_out},
)
def run_olmo3_gpu(mode: str) -> dict:
    return _run_worker("olmo3", mode)


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=1800,
    retries=0,
    volumes={"/out": vol_out},
)
def run_part2_axes_cpu() -> dict:
    import sys
    sys.path.insert(0, "/root")
    import g1_part2_axes

    vol_out.reload()
    res = g1_part2_axes.run_part2_analysis(
        root=Path("/out"),
        new_dir=Path("/out/g1_prompted_sft/full/olmo2"),
    )
    out_path = Path("/out/g1_prompted_sft/full/part2_axes_results.json")
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(out_path)
    vol_out.commit()
    return res


@app.local_entrypoint()
def main(step: str = "smoke"):
    if step in ("smoke", "full"):
        print(f"Launching OLMo-2 SFT and OLMo-3 SFT in parallel (step={step}) on {GPU}...", flush=True)
        h2 = run_olmo2_gpu.spawn(step)
        h3 = run_olmo3_gpu.spawn(step)
        r2 = h2.get()
        r3 = h3.get()
        local_dir = HERE / "runs" / step
        local_dir.mkdir(parents=True, exist_ok=True)
        for mkey, res in (("olmo2", r2), ("olmo3", r3)):
            mdir = local_dir / mkey
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "manifest.json").write_text(json.dumps(res["manifest"], indent=1))
            if step == "smoke":
                (mdir / "inputs_part1.txt").write_text(res["inputs_part1"])
                (mdir / "inputs_part3.txt").write_text(res["inputs_part3"])
                (mdir / "part3_rows.jsonl").write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res["part3_rows"])
                )
                if mkey == "olmo2":
                    (mdir / "inputs_part2.txt").write_text(res["inputs_part2"])
                    (mdir / "part2_rows.jsonl").write_text(
                        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res["part2_rows"])
                    )
            print(f"[{mkey} {step}] DONE in {res['manifest']['total_seconds']}s", flush=True)
    elif step == "part2_axes":
        print("Running Part 2 exact axis extraction & projection on Modal CPU...", flush=True)
        res = run_part2_axes_cpu.remote()
        local_path = HERE / "runs" / "full" / "part2_axes_results.json"
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(json.dumps(res, indent=1))
        print(
            f"[part2_axes] DONE in {res['seconds']}s | Gate R1 passed={res['gate_r1_all_passed']} -> {local_path}",
            flush=True,
        )
    else:
        raise SystemExit(f"Unknown step: {step!r} (expected smoke, full, or part2_axes)")
