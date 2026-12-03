"""Modal launcher for Wave 2 Task G2 (Multi-Turn Persona Drift & Identity Fallback).

Runs OLMo-2 7B (SFT, DPO, Instruct) on persona-olmo2-7b-weights-261112 and
OLMo-3 7B (SFT, DPO, Instruct) on persona-olmo3-7b-weights-261118 in parallel on A100-80GB.
Writes strictly to volume persona-gpu-runs-261112 under /out/g2_multiturn_fallback/<mode>/<ckpt_id>/.

Usage:
  .venv/bin/modal run experiments/q1_emergence/261203_g2_multiturn_fallback/modal_g2.py --mode smoke
  .venv/bin/modal run experiments/q1_emergence/261203_g2_multiturn_fallback/modal_g2.py --mode full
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
THIS_REL = "experiments/q1_emergence/261203_g2_multiturn_fallback"
WT_PROMPT_REL = (
    ".claude/worktrees/privileged-axis-training-stage-693565/"
    "experiments/q1_emergence/261113_identity_questions/judge_prompt_rendered.txt"
)
GPU = "A100-80GB"
TIMEOUT_SEC = 1800  # 30 min hard cap per container (expected 2-4 min)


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
        .add_local_file(REPO / "src/manifold_persona/rows.py", f"{ROOT}/src/manifold_persona/rows.py")
        .add_local_file(REPO / WT_PROMPT_REL, f"{ROOT}/{WT_PROMPT_REL}")
        .add_local_file(REPO / THIS_REL / "g2_config.py", f"{ROOT}/{THIS_REL}/g2_config.py")
        .add_local_file(REPO / THIS_REL / "g2_generate.py", f"{ROOT}/{THIS_REL}/g2_generate.py")
        .add_local_dir(
            REPO / "refs/assistant-axis/roles/instructions",
            f"{ROOT}/refs/assistant-axis/roles/instructions",
        )
    )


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

app = modal.App("persona-g2-multiturn-fallback-261203")
vol_olmo2 = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
vol_olmo3 = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def _run_ckpt(ckpt_id: str, mode: str, batch_size: int) -> dict:
    out_dir = Path(f"/out/g2_multiturn_fallback/{mode}/{ckpt_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        sys.executable,
        "-I",
        f"{ROOT}/{THIS_REL}/g2_generate.py",
        "--ckpt",
        ckpt_id,
        "--mode",
        mode,
        "--out",
        str(out_dir),
        "--batch-size",
        str(batch_size),
    ]
    stop = threading.Event()
    commit_errors = []

    def committer():
        while not stop.wait(180):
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
        "out": str(out_dir),
        "n_conversations": manifest["n_conversations"],
        "n_turns": manifest["n_turns"],
        "n_invalid": manifest["n_invalid"],
        "stop_reasons_by_turn": manifest["stop_reasons_by_turn"],
        "seconds": manifest["seconds"],
    }


@app.function(
    image=olmo2_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT_SEC,
    retries=0,
    scaledown_window=10,
    max_containers=4,
    volumes={"/weights": vol_olmo2, "/out": vol_out},
)
def run_olmo2(ckpt_id: str, mode: str, batch_size: int = 50) -> dict:
    return _run_ckpt(ckpt_id, mode, batch_size)


@app.function(
    image=olmo3_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT_SEC,
    retries=0,
    scaledown_window=10,
    max_containers=4,
    volumes={"/weights": vol_olmo3, "/out": vol_out},
)
def run_olmo3(ckpt_id: str, mode: str, batch_size: int = 50) -> dict:
    return _run_ckpt(ckpt_id, mode, batch_size)


@app.local_entrypoint()
def main(mode: str = "smoke", batch_size: int = 50):
    if mode == "smoke":
        olmo2_ckpts = ["olmo2_sft"]
        olmo3_ckpts = ["olmo3_sft"]
    elif mode == "full":
        olmo2_ckpts = ["olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
        olmo3_ckpts = ["olmo3_sft", "olmo3_dpo", "olmo3_instruct"]
    else:
        raise SystemExit(f"Unsupported mode: {mode}")

    print(f"Launching G2 Modal run mode={mode} | OLMo-2={olmo2_ckpts} | OLMo-3={olmo3_ckpts}", flush=True)
    handles = []
    for c in olmo2_ckpts:
        handles.append((c, run_olmo2.spawn(c, mode, batch_size)))
    for c in olmo3_ckpts:
        handles.append((c, run_olmo3.spawn(c, mode, batch_size)))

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

    total_sec = sum(r["seconds"] for r in results)
    est_usd = (total_sec / 60.0) * 0.057
    print(f"SUMMARY: {len(results)}/{len(handles)} succeeded | total GPU sec={total_sec:.1f}s ({total_sec/60:.2f} min, ~${est_usd:.2f})", flush=True)
    if failed:
        raise SystemExit("One or more checkpoints failed!")
