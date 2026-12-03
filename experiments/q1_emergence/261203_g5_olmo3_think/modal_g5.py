"""Modal launcher for Wave 2.5 Task G5: Parallel OLMo-3-7B-Think Pipeline (SFT -> DPO -> Think).

Caches weights in NEW dedicated volume `persona-olmo3-think-weights-261203` (`HF_HOME=/weights/hf`).
Writes outputs strictly to volume `persona-gpu-runs-261112` under `/out/g5_olmo3_think/<mode>/<ckpt_id>/`.

Usage:
  .venv/bin/modal run experiments/q1_emergence/261203_g5_olmo3_think/modal_g5.py --step prefetch
  .venv/bin/modal run experiments/q1_emergence/261203_g5_olmo3_think/modal_g5.py --step smoke
  .venv/bin/modal run experiments/q1_emergence/261203_g5_olmo3_think/modal_g5.py --step full --prefill-suffix-name nl_close_nl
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
THIS_REL = "experiments/q1_emergence/261203_g5_olmo3_think"
GPU = "A100-80GB"
TIMEOUT_SEC = 5400

STAGES_THINK = json.loads((HERE / "stages_think.json").read_text())["7b"] if modal.is_local() else []

image = (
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
    .env({
        "HF_HOME": "/weights/hf",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_file(REPO / "src/manifold_persona/rows.py", f"{ROOT}/src/manifold_persona/rows.py")
    .add_local_file(REPO / THIS_REL / "stages_think.json", f"{ROOT}/{THIS_REL}/stages_think.json")
    .add_local_file(REPO / THIS_REL / "g5_config.py", f"{ROOT}/{THIS_REL}/g5_config.py")
    .add_local_file(REPO / THIS_REL / "g5_worker.py", f"{ROOT}/{THIS_REL}/g5_worker.py")
    .add_local_file(REPO / THIS_REL / "role_prompts.json", f"{ROOT}/{THIS_REL}/role_prompts.json")
    .add_local_file(REPO / THIS_REL / "scripts_4.json", f"{ROOT}/{THIS_REL}/scripts_4.json")
    .add_local_file(REPO / THIS_REL / "tasks.json", f"{ROOT}/{THIS_REL}/tasks.json")
    .add_local_file(REPO / THIS_REL / "pref_controls.json", f"{ROOT}/{THIS_REL}/pref_controls.json")
)

app = modal.App("persona-g5-olmo3-think-261203")
vol_weights = modal.Volume.from_name("persona-olmo3-think-weights-261203", create_if_missing=True, version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=3600,
    retries=0,
    volumes={"/weights": vol_weights},
)
def prefetch_ckpt(entry: dict) -> dict:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        entry["repo"],
        revision=entry["revision"],
        token=False,
        max_workers=8,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"],
    )
    vol_weights.commit()
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    return {"ckpt_id": entry["ckpt_id"], "repo": entry["repo"], "revision": entry["revision"], "path": path, "gb": round(size / 1e9, 2)}


@app.function(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT_SEC,
    retries=0,
    scaledown_window=10,
    max_containers=4,
    volumes={"/weights": vol_weights, "/out": vol_out},
)
def run_ckpt(
    ckpt_id: str,
    mode: str,
    prefill_suffix_name: str = "nl_close_nl",
    pref_batch_size: int = 16,
    gen_batch_size: int = 40,
    max_new_tokens: int = 512,
    out_tag: str = "",
    skip_part_a: bool = False,
) -> dict:
    sub = out_tag or mode
    out_dir = Path(f"/out/g5_olmo3_think/{sub}/{ckpt_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        sys.executable,
        "-I",
        f"{ROOT}/{THIS_REL}/g5_worker.py",
        "--ckpt", ckpt_id,
        "--mode", mode,
        "--out", str(out_dir),
        "--prefill-suffix-name", prefill_suffix_name,
        "--pref-batch-size", str(pref_batch_size),
        "--gen-batch-size", str(gen_batch_size),
        "--max-new-tokens", str(max_new_tokens),
    ] + (["--skip-part-a"] if skip_part_a else [])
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
        "seconds": manifest["seconds"],
        "part_a": manifest["part_a"],
        "part_b": manifest["part_b"],
    }


@app.local_entrypoint()
def main(
    step: str = "smoke",
    prefill_suffix_name: str = "nl_close_nl",
    pref_batch_size: int = 16,
    gen_batch_size: int = 40,
    max_new_tokens: int = 512,
    out_tag: str = "",
    ckpts_csv: str = "",
    skip_part_a: bool = False,
):
    if step == "prefetch":
        print(f"Prefetching {len(STAGES_THINK)} Olmo-3-7B-Think checkpoints to persona-olmo3-think-weights-261203...", flush=True)
        handles = [(e["ckpt_id"], prefetch_ckpt.spawn(e)) for e in STAGES_THINK]
        for cid, h in handles:
            res = h.get()
            print("PREFETCHED:", json.dumps(res), flush=True)
        return

    if ckpts_csv:
        ckpts = [c.strip() for c in ckpts_csv.split(",") if c.strip()]
    elif step == "smoke":
        ckpts = ["think_sft", "think"]
    elif step == "full":
        ckpts = ["think_sft", "think_dpo", "think"]
    else:
        raise SystemExit(f"Unsupported step: {step}")

    print(
        f"Launching G5 Modal step={step} | ckpts={ckpts} | prefill_suffix={prefill_suffix_name} | max_new_tokens={max_new_tokens}",
        flush=True,
    )
    handles = [
        (c, run_ckpt.spawn(c, step, prefill_suffix_name, pref_batch_size, gen_batch_size, max_new_tokens, out_tag, skip_part_a))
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

    total_sec = sum(r["seconds"] for r in results)
    est_usd = (total_sec / 60.0) * 0.057
    print(
        f"SUMMARY: {len(results)}/{len(handles)} succeeded | total GPU sec={total_sec:.1f}s "
        f"({total_sec/60:.2f} min, ~${est_usd:.2f})",
        flush=True,
    )
    if failed:
        raise SystemExit("One or more checkpoints failed!")
