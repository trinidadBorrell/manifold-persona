"""Modal launcher for Wave 2 Task G3: OLMo-2 Base-Subtracted Self Entropy (D).

Runs a live A100-80GB verification pass of allenai/OLMo-2-1124-7B (rev 7df9a82518afdecae4e8c026b27adccc8c1f0032)
from cached weights on persona-olmo2-7b-weights-261112 across all 30 base cells (2 sets x 3 formats x 5 writers),
saving rendered inputs (smoke_inputs.txt) and verifying float32-consistent reproduction against the stored
full cells under /out/self_entropy/full/read/ and /out/self_formats/full/read/.

Writes strictly under /out/g3_olmo2_self_base/{smoke,full}/ on persona-gpu-runs-261112.
Hard cost cap: $5 (expected smoke ~$0.15, ~2-3 min on 1 A100-80GB).

  .venv/bin/modal run experiments/q1_emergence/261203_g3_olmo2_self_base/modal_olmo2_self_base.py --mode smoke --limit 4
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565"
ROOT = "/root/mp"
E = "experiments/q1_emergence"
SELF = f"{E}/261113_self_entropy"
FMT = f"{E}/261114_self_formats"
G3 = f"{E}/261203_g3_olmo2_self_base"

WT_FILES = [
    "src/manifold_persona/rows.py",
    "refs/assistant-axis/extraction_questions.jsonl",
    f"{E}/261112_coinflip_stages/stages.json",
    f"{E}/261113_reply_length_control/length_control.py",
    f"{E}/261008_base_persona_map/gen_extract.py",
    f"{E}/261008_base_persona_map/questions_40.json",
    f"{SELF}/QUESTIONS_REPEAT.json",
    f"{SELF}/self_common.py",
    f"{SELF}/self_read.py",
    f"{FMT}/formats_read.py",
]

GPU = "A100-80GB"
TIMEOUT = dict(smoke=900, full=1500)
CAP_USD = 5.0
USD_PER_GPU_MIN = 0.057


def build_image():
    img = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
        .pip_install(
            "transformers==4.47.1",
            "tokenizers==0.21.0",
            "numpy==2.5.2",
            "huggingface_hub==0.36.2",
            "safetensors==0.8.0",
            "hf-xet==1.7.1",
            "sentencepiece==0.2.0",
            "protobuf==5.29.3",
        )
        .env({
            "HF_HOME": "/weights/hf",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        })
    )
    for f in WT_FILES:
        img = img.add_local_file(WT / f, f"{ROOT}/{f}")
    img = img.add_local_file(HERE / "olmo2_self_base_verify.py", f"{ROOT}/{G3}/olmo2_self_base_verify.py")
    return img


gpu_image = build_image()
app = modal.App("persona-g3-olmo2-self-base-261203", image=gpu_image)
weights = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def run_cmd(cmd, log_path):
    import subprocess
    import sys
    import threading

    stop, errors = threading.Event(), []

    def committer():
        while not stop.wait(300):
            try:
                outputs.commit()
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    t = threading.Thread(target=committer, daemon=True)
    t.start()
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), flush=True)
    try:
        with open(log_path, "a") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                if "warn" not in line.lower():
                    sys.stdout.write(line)
                f.write(line)
            code = p.wait()
    finally:
        stop.set()
        t.join(timeout=60)
        outputs.commit()
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(cmd)}; log {log_path}")
    if errors:
        raise RuntimeError(f"volume commit failed: {errors[:3]}")


@app.function(
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT["smoke"],
    retries=0,
    scaledown_window=10,
    max_containers=1,
    volumes=VOL,
)
def smoke_job(limit: int = 4, show: int = 2, batch_size: int = 32):
    import sys
    outputs.reload()
    weights.reload()
    out_dir = Path("/out/g3_olmo2_self_base/smoke")
    log = out_dir / "logs/verify_base.log"
    run_cmd(
        [
            sys.executable,
            "-I",
            f"{ROOT}/{G3}/olmo2_self_base_verify.py",
            "--root",
            "/out",
            "--mode",
            "smoke",
            "--limit",
            str(limit),
            "--show",
            str(show),
            "--batch_size",
            str(batch_size),
        ],
        str(log),
    )
    summary = json.loads((out_dir / "smoke_verify.json").read_text())
    shown_path = out_dir / "smoke_inputs.txt"
    return dict(
        summary=summary,
        smoke_inputs=shown_path.read_text() if shown_path.exists() else "",
        sha256sums=(out_dir / "SHA256SUMS.txt").read_text(),
    )


@app.function(
    gpu=GPU,
    cpu=8,
    memory=65536,
    timeout=TIMEOUT["full"],
    retries=0,
    scaledown_window=10,
    max_containers=1,
    volumes=VOL,
)
def full_job(batch_size: int = 32):
    import sys
    outputs.reload()
    weights.reload()
    out_dir = Path("/out/g3_olmo2_self_base/full")
    log = out_dir / "logs/verify_base.log"
    run_cmd(
        [
            sys.executable,
            "-I",
            f"{ROOT}/{G3}/olmo2_self_base_verify.py",
            "--root",
            "/out",
            "--mode",
            "full",
            "--limit",
            "0",
            "--show",
            "2",
            "--batch_size",
            str(batch_size),
        ],
        str(log),
    )
    summary = json.loads((out_dir / "full_verify.json").read_text())
    return dict(summary=summary, sha256sums=(out_dir / "SHA256SUMS.txt").read_text())


@app.local_entrypoint()
def main(mode: str = "smoke", limit: int = 4, show: int = 2, batch_size: int = 32):
    if mode not in ("smoke", "full"):
        raise SystemExit("mode must be smoke or full")
    est_min = 3.0 if mode == "smoke" else 6.0
    worst_min = TIMEOUT[mode] / 60.0
    est_usd = est_min * USD_PER_GPU_MIN
    worst_usd = worst_min * USD_PER_GPU_MIN
    print(
        f"Cost guard [{mode}]: est ~{est_min:.1f} GPU min (${est_usd:.2f}), "
        f"hard stop {worst_min:.1f} GPU min (${worst_usd:.2f}); cap ${CAP_USD:.2f}.",
        flush=True,
    )
    if worst_usd > CAP_USD:
        raise SystemExit("hard stop exceeds $5 cap; refusing to launch")

    if mode == "smoke":
        res = smoke_job.remote(limit=limit, show=show, batch_size=batch_size)
        dest = HERE / "results" / "smoke"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "smoke_verify.json").write_text(json.dumps(res["summary"], indent=1))
        (dest / "smoke_inputs.txt").write_text(res["smoke_inputs"])
        (dest / "SHA256SUMS.txt").write_text(res["sha256sums"])
        s = res["summary"]
        print(
            f"\nLOCAL SAVED: {dest}\n"
            f"cells={s['n_cells']} rows={s['total_rows']} tokens={s['total_tokens']} "
            f"max_row_diff={s['overall_max_abs_row_mean_diff']:.6f} "
            f"max_tok_diff={s['overall_max_abs_token_diff']:.6f} "
            f"passed={s['all_30_cells_reproduced_stored']} "
            f"seconds={s['seconds']}s (~${s['seconds']/60*USD_PER_GPU_MIN:.3f})",
            flush=True,
        )
    else:
        res = full_job.remote(batch_size=batch_size)
        dest = HERE / "results" / "full"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "full_verify.json").write_text(json.dumps(res["summary"], indent=1))
        (dest / "SHA256SUMS.txt").write_text(res["sha256sums"])
        print(f"LOCAL SAVED: {dest}", flush=True)
