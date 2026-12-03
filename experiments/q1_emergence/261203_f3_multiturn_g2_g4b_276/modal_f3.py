"""Modal launcher for Wave 2.6 Step F3: Full 276-Persona Multi-Turn Generation (G2 + G4b).

Runs OLMo-2 7B (SFT, DPO, Instruct) on persona-olmo2-7b-weights-261112 and
OLMo-3 7B (SFT, DPO, Instruct) on persona-olmo3-7b-weights-261118 on A100-80GB,
strictly capping concurrency at <= 3 GPU containers at a time (two sequential waves of 3 in full mode).
Writes strictly to volume persona-gpu-runs-261112 under /out/f3_multiturn_g2_g4b_276/<mode>/<ckpt_id>/.

Usage:
  .venv/bin/modal run experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276/modal_f3.py --mode smoke
  .venv/bin/modal run experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276/modal_f3.py --mode full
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
THIS_REL = "experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276"
GPU = "A100-80GB"
TIMEOUT_SEC = 1800  # 30 min hard cap per container (expected 2-5 min)
A100_80GB_USD_PER_MIN = 0.057  # ~$3.42/hr Modal A100-80GB


def attach_files(img: modal.Image) -> modal.Image:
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
        .add_local_file(REPO / THIS_REL / "f3_config.py", f"{ROOT}/{THIS_REL}/f3_config.py")
        .add_local_file(REPO / THIS_REL / "f3_generate.py", f"{ROOT}/{THIS_REL}/f3_generate.py")
        .add_local_dir(
            REPO / "refs/assistant-axis/roles/instructions",
            f"{ROOT}/refs/assistant-axis/roles/instructions",
        )
    )


# Exact same pip installs as modal_g2.py / modal_g4b.py / modal_f2.py for instant Modal image cache hits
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

app = modal.App("persona-f3-multiturn-g2-g4b-276-261203")
vol_olmo2 = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
vol_olmo3 = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def _run_ckpt(ckpt_id: str, mode: str, batch_size: int) -> dict:
    out_dir = Path(f"/out/f3_multiturn_g2_g4b_276/{mode}/{ckpt_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        sys.executable,
        "-I",
        f"{ROOT}/{THIS_REL}/f3_generate.py",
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
    meta = json.loads((out_dir / "meta.json").read_text())
    sample_txt = (out_dir / "rendered_prompts_sample.txt").read_text()
    return {
        "ckpt_id": ckpt_id,
        "out": str(out_dir),
        "meta": meta,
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
    max_containers=3,
    volumes={"/weights": vol_olmo2, "/out": vol_out},
)
def run_olmo2(ckpt_id: str, mode: str, batch_size: int = 128) -> dict:
    return _run_ckpt(ckpt_id, mode, batch_size)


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
def run_olmo3(ckpt_id: str, mode: str, batch_size: int = 128) -> dict:
    return _run_ckpt(ckpt_id, mode, batch_size)


def _run_wave(wave_name: str, jobs: list[tuple[str, object]]) -> tuple[list[dict], bool]:
    print(f"=== Launching {wave_name} ({len(jobs)} concurrent GPU containers <= 3) ===", flush=True)
    handles = [(ckpt_id, fn.spawn(ckpt_id, mode, bs)) for ckpt_id, fn, mode, bs in jobs]
    results = []
    failed = False
    for ckpt_id, h in handles:
        try:
            res = h.get()
            results.append(res)
            m = res["meta"]
            print(
                f"FINISHED {ckpt_id}: G2={m['g2']['n_conversations']}c/{m['g2']['n_turns']}t(inv={m['g2']['n_invalid']}) "
                f"G4b={m['g4b']['n_conversations']}c/{m['g4b']['n_turns']}t(inv={m['g4b']['n_invalid']},T1_ai={m['g4b_t1_anchor_ai_regex_hits']}) "
                f"nan=({m['n_nan_logits']},{m['n_nan_fields']}) "
                f"eff_bs=(G2:{m['g2']['effective_batch_size_by_turn']},G4b:{m['g4b']['effective_batch_size_by_turn']}) "
                f"vram={m['peak_vram_gb']}GB time={m['timings_sec']}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            failed = True
            print(f"FAILED {ckpt_id}: {e!r}", flush=True)
    return results, failed


@app.local_entrypoint()
def main(mode: str = "smoke", batch_size: int = 128, wave: str = "all"):
    if mode == "smoke":
        waves = [
            (
                "smoke (2 ckpts)",
                [
                    ("olmo2_sft", run_olmo2, mode, batch_size),
                    ("olmo3_sft", run_olmo3, mode, batch_size),
                ],
            )
        ]
    elif mode == "full":
        all_waves = [
            (
                "Wave 1: OLMo-2 (3 ckpts)",
                [
                    ("olmo2_sft", run_olmo2, mode, batch_size),
                    ("olmo2_dpo", run_olmo2, mode, batch_size),
                    ("olmo2_instruct", run_olmo2, mode, batch_size),
                ],
            ),
            (
                "Wave 2: OLMo-3 (3 ckpts)",
                [
                    ("olmo3_sft", run_olmo3, mode, batch_size),
                    ("olmo3_dpo", run_olmo3, mode, batch_size),
                    ("olmo3_instruct", run_olmo3, mode, batch_size),
                ],
            ),
        ]
        if wave == "all":
            waves = all_waves
        elif wave == "olmo2":
            waves = [all_waves[0]]
        elif wave == "olmo3":
            waves = [all_waves[1]]
        else:
            raise SystemExit(f"Unsupported wave: {wave}")
    else:
        raise SystemExit(f"Unsupported mode: {mode}")

    all_results: list[dict] = []
    any_failed = False
    for wname, jobs in waves:
        res_list, failed = _run_wave(wname, jobs)
        all_results.extend(res_list)
        any_failed = any_failed or failed

    manifests_out = {r["ckpt_id"]: r["meta"] for r in all_results}
    (HERE / f"{mode}_manifests.json").write_text(json.dumps(manifests_out, indent=2) + "\n")
    sample_blob = "".join(r["sample_txt"] for r in all_results)
    (HERE / f"{mode}_samples.txt").write_text(sample_blob)

    total_sec = sum(r["meta"]["timings_sec"]["total"] for r in all_results)
    est_usd = (total_sec / 60.0) * A100_80GB_USD_PER_MIN
    print(
        f"SUMMARY ({mode}): {len(all_results)} succeeded | "
        f"total GPU sec={total_sec:.1f}s ({total_sec/60:.2f} min, ~${est_usd:.2f})",
        flush=True,
    )

    if mode == "smoke" and len(all_results) == 2:
        # Compute BOTH batch-count-aware realistic projection and conservative upper bound
        # Smoke has 13 G2 convs (1 batch) and 9 G4b convs (1 batch).
        # Full has 295 G2 convs (~3-5 batches) and 275 G4b convs (~3-5 batches), with ~1.5-2.5x per-batch compute.
        # Worst-case conservative upper bound: linear scaling by 10x (realistic max) and linear turn ratio (22.7x/30.6x)
        proj_batch_sec = 0.0
        proj_linear_sec = 0.0
        for r in all_results:
            t = r["meta"]["timings_sec"]
            # Realistic batch scaling: ~6 batches at ~1.8x batch cost -> ~10.8x smoke single-batch gen time
            per_ckpt_batch = t["load"] + 10.8 * (t["g2"] + t["g4b"])
            # Ultra-conservative pure-linear upper bound (ignoring GPU batch parallelism!)
            per_ckpt_lin = t["load"] + (295.0 / 13.0) * t["g2"] + (275.0 / 9.0) * t["g4b"]
            proj_batch_sec += 3.0 * per_ckpt_batch
            proj_linear_sec += 3.0 * per_ckpt_lin
            print(
                f"  Projected {r['meta']['family']} (x3 ckpts): "
                f"batch-scaled={per_ckpt_batch:.1f}s/ckpt ({3*per_ckpt_batch/60:.2f} min), "
                f"pure-linear-worst={per_ckpt_lin:.1f}s/ckpt ({3*per_ckpt_lin/60:.2f} min)",
                flush=True,
            )
        usd_batch = (proj_batch_sec / 60.0) * A100_80GB_USD_PER_MIN
        usd_lin = (proj_linear_sec / 60.0) * A100_80GB_USD_PER_MIN
        print(
            f"  PROJECTED FULL 6-CKPT COST: batch-scaled ~${usd_batch:.2f} ({proj_batch_sec/60:.2f} min) | "
            f"pure-linear worst-case ~${usd_lin:.2f} ({proj_linear_sec/60:.2f} min) | cap=$3.00 -> "
            f"{'PASS' if usd_batch <= 3.00 else 'OVER CAP'}",
            flush=True,
        )

    if any_failed:
        raise SystemExit("One or more checkpoints failed!")
