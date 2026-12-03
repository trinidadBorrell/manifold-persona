"""Modal launcher for Wave 2.6 Step F2: Full 276-Persona Position, L2 Tightening, & Doc-2 Cloud Geometry.

Runs OLMo-2 7B (SFT, DPO, Instruct) on persona-olmo2-7b-weights-261112 and
OLMo-3 7B (SFT, DPO, Instruct) on persona-olmo3-7b-weights-261118 in parallel on A100-80GB.
Writes strictly to volume persona-gpu-runs-261112 under /out/f2_geom_pos_276/.

Usage:
  .venv/bin/modal run experiments/q1_emergence/261203_f2_geom_pos_276/modal_f2.py --step smoke
  .venv/bin/modal run experiments/q1_emergence/261203_f2_geom_pos_276/modal_f2.py --step full
  .venv/bin/modal run experiments/q1_emergence/261203_f2_geom_pos_276/modal_f2.py --step analyze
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
LOCAL = modal.is_local()
REPO = HERE.parents[2] if LOCAL else Path("/root/mp")
ROOT = "/root/mp"
THIS_REL = "experiments/q1_emergence/261203_f2_geom_pos_276"
GPU = "A100-80GB"
TIMEOUT_SEC = 2400  # 40 min hard cap per container (expected 2-5 min)
A100_80GB_USD_PER_MIN = 0.057  # ~$3.42/hr Modal A100-80GB


def attach_gpu_files(img: modal.Image) -> modal.Image:
    return (
        img.env(
            {
                "HF_HOME": "/weights/hf",
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONUNBUFFERED": "1",
            }
        )
        .add_local_file(REPO / "src/manifold_persona/rows.py", f"{ROOT}/src/manifold_persona/rows.py")
        .add_local_file(REPO / THIS_REL / "f2_config.py", f"{ROOT}/{THIS_REL}/f2_config.py")
        .add_local_file(REPO / THIS_REL / "f2_generate_extract.py", f"{ROOT}/{THIS_REL}/f2_generate_extract.py")
        .add_local_file(
            REPO / "refs/assistant-axis/extraction_questions.jsonl",
            f"{ROOT}/refs/assistant-axis/extraction_questions.jsonl",
        )
        .add_local_dir(
            REPO / "refs/assistant-axis/roles/instructions",
            f"{ROOT}/refs/assistant-axis/roles/instructions",
        )
    )


# Exact same pip installs as modal_g2.py for instant Modal image cache hits
olmo2_image = attach_gpu_files(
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

olmo3_image = attach_gpu_files(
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

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==1.26.4", "scipy==1.13.1")
    .env({"PYTHONUNBUFFERED": "1"})
)
if LOCAL:
    cpu_image = cpu_image.add_local_file(REPO / THIS_REL / "f2_config.py", f"{ROOT}/{THIS_REL}/f2_config.py")
    if (HERE / "f2_analyze.py").exists():
        cpu_image = cpu_image.add_local_file(REPO / THIS_REL / "f2_analyze.py", f"{ROOT}/{THIS_REL}/f2_analyze.py")

app = modal.App("persona-f2-geom-pos-276-261203")
vol_olmo2 = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
vol_olmo3 = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def _run_ckpt(ckpt_id: str, mode: str, gen_batch_size: int, extract_batch_size: int) -> dict:
    out_dir = Path(f"/out/f2_geom_pos_276/{mode}/{ckpt_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        sys.executable,
        "-I",
        f"{ROOT}/{THIS_REL}/f2_generate_extract.py",
        "--ckpt",
        ckpt_id,
        "--mode",
        mode,
        "--out",
        str(out_dir),
        "--gen-batch-size",
        str(gen_batch_size),
        "--extract-batch-size",
        str(extract_batch_size),
    ]
    stop = threading.Event()
    commit_errors: list[str] = []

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
            assert p.stdout is not None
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
    sample_txt = (out_dir / "rendered_prompts_sample.txt").read_text() if mode == "smoke" else ""
    return {
        "ckpt_id": ckpt_id,
        "mode": mode,
        "out": str(out_dir),
        "manifest": manifest,
        "sample_txt": sample_txt,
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
def run_olmo2(ckpt_id: str, mode: str, gen_batch_size: int = 128, extract_batch_size: int = 64) -> dict:
    return _run_ckpt(ckpt_id, mode, gen_batch_size, extract_batch_size)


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
def run_olmo3(ckpt_id: str, mode: str, gen_batch_size: int = 128, extract_batch_size: int = 64) -> dict:
    return _run_ckpt(ckpt_id, mode, gen_batch_size, extract_batch_size)


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=1800,
    retries=0,
    volumes={"/out": vol_out},
)
def run_cpu_analysis(mode: str = "full") -> dict:
    vol_out.reload()
    sys.path.insert(0, f"{ROOT}/{THIS_REL}")
    import f2_analyze

    data_root = Path(f"/out/f2_geom_pos_276/{mode}")
    res = f2_analyze.run_all(data_root)
    out_dir = Path("/out/f2_geom_pos_276/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"results_{mode}.tmp.json"
    final = out_dir / f"results_{mode}.json"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(final)
    vol_out.commit()
    return res


@app.local_entrypoint()
def main(step: str = "smoke", gen_batch_size: int = 128, extract_batch_size: int = 64, mode: str = "full"):
    if step in ("smoke", "full"):
        if step == "smoke":
            olmo2_ckpts = ["olmo2_sft"]
            olmo3_ckpts = ["olmo3_sft"]
        else:
            olmo2_ckpts = ["olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
            olmo3_ckpts = ["olmo3_sft", "olmo3_dpo", "olmo3_instruct"]

        print(
            f"Launching F2 Modal step={step} | OLMo-2={olmo2_ckpts} | OLMo-3={olmo3_ckpts} | "
            f"gen_bs={gen_batch_size} ext_bs={extract_batch_size}",
            flush=True,
        )
        handles = []
        for c in olmo2_ckpts:
            handles.append((c, run_olmo2.spawn(c, step, gen_batch_size, extract_batch_size)))
        for c in olmo3_ckpts:
            handles.append((c, run_olmo3.spawn(c, step, gen_batch_size, extract_batch_size)))

        results = []
        failed = False
        for c, h in handles:
            try:
                res = h.get()
                results.append(res)
                m = res["manifest"]
                print(
                    f"FINISHED {c}: items={m['n_items']} invalid={m['n_invalid']} "
                    f"nans=({m['n_nan_valid_with_prompt']},{m['n_nan_valid_reread_empty']}) "
                    f"tps={m['throughput_replies_per_sec']} replies/s "
                    f"vram=({m['peak_vram_gb']['generate']},{m['peak_vram_gb']['extract']})GB "
                    f"time={m['timings_sec']}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                failed = True
                print(f"FAILED {c}: {e!r}", flush=True)

        manifests_out = {r["ckpt_id"]: r["manifest"] for r in results}
        (HERE / f"{step}_manifests.json").write_text(json.dumps(manifests_out, indent=2) + "\n")
        if step == "smoke":
            sample_blob = "".join(r["sample_txt"] for r in results)
            (HERE / "smoke_samples.txt").write_text(sample_blob)

        total_sec = sum(r["manifest"]["timings_sec"]["total"] for r in results)
        est_usd = (total_sec / 60.0) * A100_80GB_USD_PER_MIN
        print(
            f"SUMMARY ({step}): {len(results)}/{len(handles)} succeeded | "
            f"total GPU sec={total_sec:.1f}s ({total_sec/60:.2f} min, ~${est_usd:.2f})",
            flush=True,
        )
        if step == "smoke" and len(results) == 2:
            # Extrapolate full 276-persona (5,520 items) 6-ckpt run time & cost
            scale = 5520.0 / 200.0
            proj_sec = 0.0
            for r in results:
                t = r["manifest"]["timings_sec"]
                per_ckpt_full = t["load"] + scale * (t["generate"] + t["extract_with_prompt"] + t["extract_reread_empty"])
                proj_sec += 3.0 * per_ckpt_full
                print(
                    f"  Extrapolated {r['manifest']['family']} (x3 ckpts): {per_ckpt_full:.1f}s/ckpt "
                    f"({3 * per_ckpt_full / 60:.2f} min for 3 ckpts)",
                    flush=True,
                )
            proj_usd = (proj_sec / 60.0) * A100_80GB_USD_PER_MIN
            verdict = "PASS" if proj_usd <= 4.50 else "OVER BUDGET"
            print(
                f"  PROJECTED FULL 6-CKPT UPPER BOUND: {proj_sec:.1f}s ({proj_sec/60:.2f} min) => ~${proj_usd:.2f} "
                f"(budget cap $4.50 -> {verdict})",
                flush=True,
            )
        if failed:
            raise SystemExit("One or more checkpoints failed!")

    elif step == "analyze":
        print(f"Launching F2 CPU analysis on Modal (mode={mode})...", flush=True)
        res = run_cpu_analysis.remote(mode=mode)
        out_path = HERE / "results.json"
        tmp = out_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(out_path)
        sz_mb = out_path.stat().st_size / 1e6
        print(f"Wrote {out_path} ({sz_mb:.3f} MB)", flush=True)
        if sz_mb >= 2.0:
            raise SystemExit(f"ERROR: results.json is {sz_mb:.3f} MB >= 2.0 MB limit!")
    else:
        raise SystemExit(f"Unsupported step: {step}")
