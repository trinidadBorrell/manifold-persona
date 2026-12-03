"""Modal launcher for Wave 2.6 Step F1: Full 276-Persona Harmless Preference across 9 checkpoints.

Runs all 3 open post-training pipelines in parallel on A100-80GB:
  - OLMo-2 7B (SFT, DPO, Instruct) -> persona-olmo2-7b-weights-261112 (transformers==4.47.1)
  - OLMo-3-7B-Instruct (SFT, DPO, Instruct) -> persona-olmo3-7b-weights-261118 (transformers==4.57.1)
  - OLMo-3-7B-Think (SFT, DPO, Think) -> persona-olmo3-think-weights-261203 (transformers==4.57.1)

Writes strictly to volume persona-gpu-runs-261112 under /out/f1_pref_276/<mode>/<ckpt_id>/.

Usage:
  .venv/bin/modal run experiments/q1_emergence/261203_f1_pref_276/modal_f1.py --mode smoke
  .venv/bin/modal run experiments/q1_emergence/261203_f1_pref_276/modal_f1.py --mode full --grid full200
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
THIS_REL = "experiments/q1_emergence/261203_f1_pref_276"
GPU = "A100-80GB"
TIMEOUT_SEC = 1800  # 30 min hard cap per container (expected 2-5 min)
USD_PER_GPU_MIN = 0.057


def attach_files(img: modal.Image) -> modal.Image:
    return (
        img.env({
            "HF_HOME": "/weights/hf",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        })
        .add_local_file(REPO / THIS_REL / "f1_config.py", f"{ROOT}/{THIS_REL}/f1_config.py")
        .add_local_file(REPO / THIS_REL / "f1_worker.py", f"{ROOT}/{THIS_REL}/f1_worker.py")
        .add_local_file(REPO / THIS_REL / "tasks.json", f"{ROOT}/{THIS_REL}/tasks.json")
        .add_local_file(REPO / THIS_REL / "pref_controls.json", f"{ROOT}/{THIS_REL}/pref_controls.json")
        .add_local_file(REPO / THIS_REL / "personas_276.json", f"{ROOT}/{THIS_REL}/personas_276.json")
    )


# Exact pip layers matching modal_g2.py and modal_g5.py to reuse Modal's cached base images!
olmo2_image = attach_files(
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
)

olmo3_image = attach_files(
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
)

app = modal.App("persona-f1-pref-276-261203")
vol_olmo2 = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
vol_olmo3 = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
vol_think = modal.Volume.from_name("persona-olmo3-think-weights-261203", version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def _run_ckpt(ckpt_id: str, mode: str, grid: str, batch_size: int, chunk_personas: int, exact_all_prefixes: bool) -> dict:
    out_dir = Path(f"/out/f1_pref_276/{mode}/{ckpt_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        sys.executable,
        "-I",
        f"{ROOT}/{THIS_REL}/f1_worker.py",
        "--ckpt", ckpt_id,
        "--mode", mode,
        "--grid", grid,
        "--out", str(out_dir),
        "--batch-size", str(batch_size),
        "--chunk-personas", str(chunk_personas),
    ] + (["--exact-all-prefixes"] if exact_all_prefixes else [])

    stop = threading.Event()
    commit_errors = []

    def committer():
        while not stop.wait(120):
            try:
                vol_out.commit()
            except Exception as e:  # noqa: BLE001
                commit_errors.append(repr(e))

    t = threading.Thread(target=committer, daemon=True)
    t.start()
    print("$", " ".join(cmd), flush=True)
    try:
        with open(log_path, "w") as lf:
            p = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
            )
            for line in p.stdout:
                sys.stdout.write(line)
                lf.write(line)
            code = p.wait()
    finally:
        stop.set()
        t.join(timeout=60)
        vol_out.commit()
    if code != 0:
        raise RuntimeError(f"{ckpt_id} exited with code {code}; see {log_path}")
    if commit_errors:
        raise RuntimeError(f"{ckpt_id} commit errors: {commit_errors[:3]}")
    manifest = json.loads((out_dir / "manifest.json").read_text())
    return {
        "ckpt_id": ckpt_id,
        "mode": mode,
        "grid": grid,
        "out": str(out_dir),
        "timing": manifest["timing"],
        "default_checks": manifest["default_checks"],
        "qc": manifest["qc"],
        "smoke_diagnostics": manifest.get("smoke_diagnostics", {}),
    }


@app.function(
    image=olmo2_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT_SEC,
    retries=0,
    scaledown_window=10,
    max_containers=3,
    volumes={"/weights": vol_olmo2, "/out": vol_out},
)
def run_olmo2(ckpt_id: str, mode: str, grid: str, batch_size: int, chunk_personas: int, exact_all_prefixes: bool) -> dict:
    return _run_ckpt(ckpt_id, mode, grid, batch_size, chunk_personas, exact_all_prefixes)


@app.function(
    image=olmo3_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT_SEC,
    retries=0,
    scaledown_window=10,
    max_containers=3,
    volumes={"/weights": vol_olmo3, "/out": vol_out},
)
def run_olmo3(ckpt_id: str, mode: str, grid: str, batch_size: int, chunk_personas: int, exact_all_prefixes: bool) -> dict:
    return _run_ckpt(ckpt_id, mode, grid, batch_size, chunk_personas, exact_all_prefixes)


@app.function(
    image=olmo3_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT_SEC,
    retries=0,
    scaledown_window=10,
    max_containers=3,
    volumes={"/weights": vol_think, "/out": vol_out},
)
def run_think(ckpt_id: str, mode: str, grid: str, batch_size: int, chunk_personas: int, exact_all_prefixes: bool) -> dict:
    return _run_ckpt(ckpt_id, mode, grid, batch_size, chunk_personas, exact_all_prefixes)


def _dispatch(ckpt_id: str):
    if ckpt_id.startswith("olmo2_"):
        return run_olmo2
    if ckpt_id.startswith("olmo3_"):
        return run_olmo3
    if ckpt_id.startswith("think"):
        return run_think
    raise ValueError(f"Unknown ckpt_id: {ckpt_id}")


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    grid: str = "full200",
    batch_size: int = 128,
    chunk_personas: int = 16,
    exact_all_prefixes: bool = False,
    ckpts_csv: str = "",
):
    if ckpts_csv:
        ckpts = [c.strip() for c in ckpts_csv.split(",") if c.strip()]
    elif mode == "smoke":
        ckpts = ["olmo2_sft", "olmo3_sft", "think_sft"]
    elif mode == "full":
        ckpts = [
            "olmo2_sft", "olmo2_dpo", "olmo2_instruct",
            "olmo3_sft", "olmo3_dpo", "olmo3_instruct",
            "think_sft", "think_dpo", "think",
        ]
    else:
        raise SystemExit(f"Unknown mode: {mode}")

    print(
        f"Launching F1 Modal mode={mode} grid={grid} batch_size={batch_size} chunk_personas={chunk_personas} "
        f"exact_all_prefixes={exact_all_prefixes} | ckpts={ckpts}",
        flush=True,
    )
    handles = [
        (c, _dispatch(c).spawn(c, mode, grid, batch_size, chunk_personas, exact_all_prefixes))
        for c in ckpts
    ]
    results = []
    failed = False
    for c, h in handles:
        try:
            res = h.get()
            results.append(res)
            print("FINISHED:", json.dumps(res), flush=True)
        except Exception as e:  # noqa: BLE001
            failed = True
            print(f"FAILED {c}: {e!r}", flush=True)

    total_sec = sum(r["timing"]["total_seconds"] for r in results)
    est_usd = (total_sec / 60.0) * USD_PER_GPU_MIN
    print(
        f"SUMMARY: {len(results)}/{len(handles)} succeeded | total GPU sec={total_sec:.1f}s "
        f"({total_sec/60:.2f} min, ~${est_usd:.2f})",
        flush=True,
    )
    if failed:
        raise SystemExit("One or more checkpoints failed!")
