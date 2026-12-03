"""Modal launcher for Wave 2.6 Step F4: Full 276-Persona Multi-Turn Extensions
(Arm A: G4a Base Plain-Text, Arm B: G4c Prompted SFT, Arm C: G5 Olmo-3-7B-Think).

Strictly caps concurrency at <= 3 concurrent A100-80GB GPU containers at any time.
Writes strictly to volume persona-gpu-runs-261112 under /out/f4_ext_g4a_g4c_g5_276/<mode>/<arm>/<ckpt_id>/.

Usage:
  .venv/bin/modal run experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/modal_f4.py --mode smoke
  .venv/bin/modal run experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/modal_f4.py --mode full --g5-max-tokens 1024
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
THIS_REL = "experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276"
GPU = "A100-80GB"
TIMEOUT_SEC = 3600  # 60 min hard cap per container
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
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
        .add_local_file(REPO / "src/manifold_persona/rows.py", f"{ROOT}/src/manifold_persona/rows.py")
        .add_local_file(REPO / THIS_REL / "f4_config.py", f"{ROOT}/{THIS_REL}/f4_config.py")
        .add_local_file(REPO / THIS_REL / "f4_generate.py", f"{ROOT}/{THIS_REL}/f4_generate.py")
        .add_local_dir(
            REPO / "refs/assistant-axis/roles/instructions",
            f"{ROOT}/refs/assistant-axis/roles/instructions",
        )
    )


# Exact pip layers matching modal_f3.py / modal_g4a.py / modal_g4c.py / modal_g5.py for instant cache hits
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

app = modal.App("persona-f4-ext-g4a-g4c-g5-276-261203")
vol_olmo2 = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
vol_olmo3 = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
vol_think = modal.Volume.from_name("persona-olmo3-think-weights-261203", version=2)
vol_out = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def _run_job(
    arm: str,
    ckpt_id: str,
    mode: str,
    batch_size: int,
    max_new_tokens: int,
    out_tag: str = "",
    g5_static_compile: bool = False,
) -> dict:
    sub = out_tag or mode
    out_dir = Path(f"/out/f4_ext_g4a_g4c_g5_276/{sub}/{arm}/{ckpt_id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        sys.executable,
        "-I",
        f"{ROOT}/{THIS_REL}/f4_generate.py",
        "--arm",
        arm,
        "--ckpt",
        ckpt_id,
        "--mode",
        mode,
        "--out",
        str(out_dir),
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        str(max_new_tokens),
    ] + (["--g5-static-compile"] if (arm == "g5" and g5_static_compile) else [])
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
        raise RuntimeError(f"{arm}/{ckpt_id} exited with code {code}; see {log_path}")
    if commit_errors:
        raise RuntimeError(f"{arm}/{ckpt_id} commit errors: {commit_errors[:3]}")
    meta = json.loads((out_dir / "meta.json").read_text())
    sample_txt = (out_dir / "rendered_prompts_sample.txt").read_text()
    return {
        "job_key": f"{arm}/{ckpt_id}",
        "arm": arm,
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
def run_olmo2(arm: str, ckpt_id: str, mode: str, batch_size: int, max_new_tokens: int, out_tag: str = "") -> dict:
    return _run_job(arm, ckpt_id, mode, batch_size, max_new_tokens, out_tag)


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
def run_olmo3(arm: str, ckpt_id: str, mode: str, batch_size: int, max_new_tokens: int, out_tag: str = "") -> dict:
    return _run_job(arm, ckpt_id, mode, batch_size, max_new_tokens, out_tag)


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
def run_think(arm: str, ckpt_id: str, mode: str, batch_size: int, max_new_tokens: int, out_tag: str = "", g5_static_compile: bool = False) -> dict:
    return _run_job(arm, ckpt_id, mode, batch_size, max_new_tokens, out_tag, g5_static_compile)


def _run_wave(wave_name: str, jobs: list[tuple]) -> tuple[list[dict], bool]:
    assert len(jobs) <= 3, f"Concurrency cap violated: {len(jobs)} > 3"
    print(f"=== Launching {wave_name} ({len(jobs)} concurrent A100-80GB containers <= 3) ===", flush=True)
    handles = [
        (f"{arm}/{ckpt_id}", fn.spawn(arm, ckpt_id, mode, bs, max_tok, out_tag, sc) if arm == "g5" else fn.spawn(arm, ckpt_id, mode, bs, max_tok, out_tag))
        for arm, ckpt_id, fn, mode, bs, max_tok, out_tag, sc in jobs
    ]
    results = []
    failed = False
    for jkey, h in handles:
        try:
            res = h.get()
            results.append(res)
            m = res["meta"]
            st = m["stats"]
            extra = ""
            if m["arm"] == "g5":
                extra = f" closed={st['n_think_closed']}/{st['n_turns']}({st['pct_think_closed']}%) sim={st['sim_closure_by_cap']}"
            elif m["arm"] == "g4a":
                extra = f" tb={st['n_stopped_on_turn_boundary']}/{st['n_turns']} partial={st['n_stripped_partial_marker']} chatgpt={st['chatgpt_openai_hits']}"
            print(
                f"FINISHED {jkey}: {st['n_conversations']}c/{st['n_turns']}t inv={st['n_invalid']} "
                f"nan=({m['n_nan_logits']},{m['n_nan_fields']}) vram={m['peak_vram_gb']}GB "
                f"time={m['timings_sec']}{extra}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            failed = True
            print(f"FAILED {jkey}: {e!r}", flush=True)
    return results, failed


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    wave: str = "all",
    g4a_batch_size: int = 128,
    g4c_batch_size: int = 128,
    g5_batch_size: int = 64,
    g5_max_tokens: int = 1024,
    g5_static_compile: bool = False,
    out_tag: str = "",
):
    if mode == "smoke":
        smoke_waves = {
            "all": [
                (
                    f"Smoke 3-Arm (g5_max={g5_max_tokens})",
                    [
                        ("g4a", "olmo2_base", run_olmo2, "smoke", g4a_batch_size, 160, out_tag, False),
                        ("g4c", "olmo2_sft", run_olmo2, "smoke", g4c_batch_size, 160, out_tag, False),
                        ("g5", "think", run_think, "smoke", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile),
                    ],
                )
            ],
            "g5": [
                (
                    f"Smoke G5 Only (g5_max={g5_max_tokens})",
                    [
                        ("g5", "think", run_think, "smoke", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile),
                    ],
                )
            ],
        }
        if wave not in smoke_waves:
            raise SystemExit(f"Unsupported smoke wave {wave!r}; choices={list(smoke_waves)}")
        waves = smoke_waves[wave]
    elif mode == "full":
        wave_map = {
            "g4a_olmo2": (
                "Wave 1: G4a OLMo-2 (3 ckpts)",
                [
                    ("g4a", "olmo2_base", run_olmo2, "full", g4a_batch_size, 160, out_tag, False),
                    ("g4a", "olmo2_sft", run_olmo2, "full", g4a_batch_size, 160, out_tag, False),
                    ("g4a", "olmo2_dpo", run_olmo2, "full", g4a_batch_size, 160, out_tag, False),
                ],
            ),
            "g4a_olmo3": (
                "Wave 2: G4a OLMo-3 (3 ckpts)",
                [
                    ("g4a", "olmo3_base", run_olmo3, "full", g4a_batch_size, 160, out_tag, False),
                    ("g4a", "olmo3_sft", run_olmo3, "full", g4a_batch_size, 160, out_tag, False),
                    ("g4a", "olmo3_dpo", run_olmo3, "full", g4a_batch_size, 160, out_tag, False),
                ],
            ),
            "g4c": (
                "Wave 3: G4c Prompted SFT (2 ckpts x 3 prompts)",
                [
                    ("g4c", "olmo2_sft", run_olmo2, "full", g4c_batch_size, 160, out_tag, False),
                    ("g4c", "olmo3_sft", run_olmo3, "full", g4c_batch_size, 160, out_tag, False),
                ],
            ),
            "g5": (
                f"Wave 4: G5 Olmo-3-7B-Think (3 ckpts, max={g5_max_tokens}, bs={g5_batch_size})",
                [
                    ("g5", "think_sft", run_think, "full", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile),
                    ("g5", "think_dpo", run_think, "full", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile),
                    ("g5", "think", run_think, "full", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile),
                ],
            ),
            "g5_sft": (
                f"Wave 4a: G5 think_sft only (max={g5_max_tokens}, bs={g5_batch_size})",
                [("g5", "think_sft", run_think, "full", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile)],
            ),
            "g5_dpo": (
                f"Wave 4b: G5 think_dpo only (max={g5_max_tokens}, bs={g5_batch_size})",
                [("g5", "think_dpo", run_think, "full", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile)],
            ),
            "g5_think": (
                f"Wave 4c: G5 think only (max={g5_max_tokens}, bs={g5_batch_size})",
                [("g5", "think", run_think, "full", g5_batch_size, g5_max_tokens, out_tag, g5_static_compile)],
            ),
        }
        if wave == "all":
            keys = ["g4a_olmo2", "g4a_olmo3", "g4c", "g5"]
        else:
            keys = [k.strip() for k in wave.split(",") if k.strip()]
            for k in keys:
                if k not in wave_map:
                    raise SystemExit(f"Unsupported full wave {k!r}; choices={list(wave_map)}")
        waves = [wave_map[k] for k in keys]
    else:
        raise SystemExit(f"Unsupported mode: {mode}")

    all_results: list[dict] = []
    any_failed = False
    for wname, jobs in waves:
        res_list, failed = _run_wave(wname, jobs)
        all_results.extend(res_list)
        any_failed = any_failed or failed
        if failed:
            print(f"Stopping after failure in {wname}", flush=True)
            break

    tag = out_tag or mode
    man_path = HERE / f"{tag}_manifests.json"
    existing = json.loads(man_path.read_text()) if man_path.exists() else {}
    for r in all_results:
        existing[r["job_key"]] = r["meta"]
    man_path.write_text(json.dumps(existing, indent=2) + "\n")

    samp_path = HERE / f"{tag}_samples.txt"
    with open(samp_path, "a" if wave != "all" and samp_path.exists() else "w") as sf:
        for r in all_results:
            sf.write(r["sample_txt"])

    total_sec = sum(r["meta"]["timings_sec"]["total"] for r in all_results)
    est_usd = (total_sec / 60.0) * A100_80GB_USD_PER_MIN
    print(
        f"SUMMARY ({tag}): {len(all_results)} jobs succeeded | "
        f"GPU sec={total_sec:.1f}s ({total_sec/60:.2f} min, ~${est_usd:.2f})",
        flush=True,
    )

    if mode == "smoke" and all(k in existing for k in ("g4a/olmo2_base", "g4c/olmo2_sft", "g5/think")):
        t_a = existing["g4a/olmo2_base"]["timings_sec"]
        t_c = existing["g4c/olmo2_sft"]["timings_sec"]
        t_g = existing["g5/think"]["timings_sec"]
        # Realistic batch-count scaling:
        # G4a: smoke 13c (1 batch) -> full 295c (3 batches @ bs=128); OLMo-3 ~1.4x OLMo-2; ~2.0x per full batch
        g4a_o2_ckpt = t_a["load"] + 3.0 * 2.0 * t_a["gen"]
        g4a_o3_ckpt = t_a["load"] + 3.0 * 2.0 * 1.4 * t_a["gen"]
        proj_g4a_sec = 3.0 * g4a_o2_ckpt + 3.0 * g4a_o3_ckpt
        # G4c: smoke 27c (3 conds x 1 batch of 9) -> full 825c (3 conds x 3 batches @ bs=128)
        g4c_o2_ckpt = t_c["load"] + 3.0 * 2.0 * t_c["gen"]
        g4c_o3_ckpt = t_c["load"] + 3.0 * 2.0 * 1.4 * t_c["gen"]
        proj_g4c_sec = g4c_o2_ckpt + g4c_o3_ckpt
        # G5: smoke 13c (1 batch) -> full 291c (5 batches @ bs=64); each full batch ~2.2x smoke-13 batch
        # (think_sft ~0.7x think, think_dpo ~1.0x think -> 2.7x single worst-case think ckpt)
        g5_think_ckpt = t_g["load"] + 5.0 * 2.2 * t_g["gen"]
        proj_g5_sec = 2.7 * g5_think_ckpt
        proj_g5_worst_sec = 3.0 * (t_g["load"] + 5.0 * 3.0 * t_g["gen"])

        usd_a = (proj_g4a_sec / 60.0) * A100_80GB_USD_PER_MIN
        usd_c = (proj_g4c_sec / 60.0) * A100_80GB_USD_PER_MIN
        usd_g = (proj_g5_sec / 60.0) * A100_80GB_USD_PER_MIN
        usd_g_worst = (proj_g5_worst_sec / 60.0) * A100_80GB_USD_PER_MIN
        usd_tot = usd_a + usd_c + usd_g
        print(
            f"SMOKE COST PROJECTION (g5_max={g5_max_tokens}):\n"
            f"  Arm A (G4a, 6 ckpts): ~{proj_g4a_sec/60:.1f} min (~${usd_a:.2f})\n"
            f"  Arm B (G4c, 2 ckpts): ~{proj_g4c_sec/60:.1f} min (~${usd_c:.2f})\n"
            f"  Arm C (G5,  3 ckpts): ~{proj_g5_sec/60:.1f} min (~${usd_g:.2f}; worst-case ~${usd_g_worst:.2f}) [cap=$3.00]\n"
            f"  TOTAL FULL PROJECTION: ~${usd_tot:.2f} [cap=$5.50 -> {'PASS' if usd_tot <= 5.50 else 'OVER CAP'}]",
            flush=True,
        )

    if any_failed:
        raise SystemExit("One or more jobs failed!")
