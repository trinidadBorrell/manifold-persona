"""Modal launcher for the cross-read with no role prompt (rules: THRESHOLDS.md v1.0). SFT and DPO each read SFT's and
DPO's own replies with the system message removed, on two A100-80GB. Outputs: the shared outputs volume under
cross_read_no_role_prompt/.

  .venv/bin/modal run experiments/q1_emergence/261113_cross_read_no_role_prompt/modal_noprompt.py --step smoke            # G0, G1
  .venv/bin/modal run --detach experiments/q1_emergence/261113_cross_read_no_role_prompt/modal_noprompt.py --step full    # 21,000 rows per cell
  .venv/bin/modal run --detach experiments/q1_emergence/261113_cross_read_no_role_prompt/modal_noprompt.py --step analyse # CPU; checks and the reading
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
SCRIPT = f"{ROOT}/{E}/261113_cross_read_no_role_prompt/noprompt_read.py"
ANALYSIS = f"{ROOT}/{E}/261113_cross_read_no_role_prompt/noprompt_analysis.py"
GPU_FILES = ["src/manifold_persona/rows.py", f"{E}/261112_coinflip_stages/stages.json",
             f"{E}/261113_reply_length_control/length_control.py", f"{E}/261113_cross_read/cross_read.py",
             "refs/assistant-axis/extraction_questions.jsonl", f"{E}/261113_cross_read_no_role_prompt/noprompt_read.py"]
CPU_FILES = [f"{E}/261112_stage_own_replies/analysis_v12.py", f"{E}/261112_free_checks/check_role_count.py",
             f"{E}/261112_free_checks/check3_lu_scale.py", f"{E}/261112_free_checks/check_default_readers.py",
             f"{E}/261029_instruct_persona_map/analysis.py", f"{E}/261029_fixed_text_read_through/maps.py",
             f"{E}/261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py",
             f"{E}/261113_cross_read/cross_analysis.py", f"{E}/261113_cross_read_no_role_prompt/noprompt_analysis.py"]
GPU = "A100-80GB"
RUNS = {"sft": "/out/own_replies/sft_full", "dpo": "/out/own_replies/dpo_full"}
OTHER = {"sft": "dpo", "dpo": "sft"}
BASE = "/out/cross_read_no_role_prompt"


def with_files(img, files):
    for f in files:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img


# The same two images as ../261113_cross_read/modal_cross.py.
gpu_image = with_files(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
    .pip_install("transformers==4.47.1", "tokenizers==0.21.0", "numpy==2.5.2", "huggingface_hub==0.36.2",
                 "safetensors==0.8.0", "hf-xet==1.7.1")
    .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}), GPU_FILES)
cpu_image = with_files(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.2.2", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy==1.26.4", "scipy==1.13.1", "scikit-learn==1.9.0", "pandas==3.0.5", "transformers==4.46.3",
                 "tokenizers==0.20.3")
    .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}), CPU_FILES)
app = modal.App("persona-cross-read-no-role-prompt-261113", image=gpu_image)
weights = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def code_now():
    return dict(noprompt_read_py=sha256(SCRIPT), cross_read_py=sha256(f"{ROOT}/{GPU_FILES[3]}"),
                length_control_py=sha256(f"{ROOT}/{GPU_FILES[2]}"), rows_py=sha256(f"{ROOT}/{GPU_FILES[0]}"))


def cell_dir(step, writer, reader):
    return Path(f"{BASE}/{step}/{writer}_text__{reader}_reader")


def run(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume at the end. A non-zero exit raises."""
    import os
    import subprocess
    import sys
    print("$", " ".join(cmd), flush=True)
    try:
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env={**os.environ, "HF_HUB_OFFLINE": "1"})
            for line in p.stdout:
                if "warn" not in line.lower():
                    sys.stdout.write(line)
                f.write(line)
            code = p.wait()
    finally:
        outputs.commit()
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:9])}; log {log}")


def job(reader, step, smoke):
    """One reader reads its own stage's replies (G1) and the other stage's. The full run needs this reader's smoke,
    passed, with the same code."""
    import sys
    cells = [(reader, reader), (OTHER[reader], reader)]
    if step == "full":
        for writer, rd in cells:
            p = cell_dir(smoke, writer, rd) / "manifest.json"
            if not p.exists():
                raise RuntimeError(f"{reader}: no smoke for {writer} text; run --step smoke first")
            man = json.loads(p.read_text())
            if man["code"] != code_now():
                raise RuntimeError(f"{reader}: the smoke ran other code; run --step smoke again")
            if man["g0_passed"] is not True or (writer == rd and man["own_check_passed"] is not True):
                raise RuntimeError(f"{reader}: G0 or G1 did not pass in the smoke")
    step_dir = smoke if step == "smoke" else "full"
    res = []
    for writer, rd in cells:
        out = cell_dir(step_dir, writer, rd)
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f"{out} is not empty")
        out.mkdir(parents=True, exist_ok=True)
        run([sys.executable, "-I", SCRIPT, "--reader", rd, "--writer", writer, "--run", RUNS[writer], "--out", str(out)]
            + (["--limit", "64"] if step == "smoke" else []), str(out.parent / f"{out.name}.log"))
        man = json.loads((out / "manifest.json").read_text())
        rec = dict(writer=writer, reader=rd, step=step, n_rows=man["n_rows"], n_finite_rows=man["n_finite_rows"],
                   g0_passed=man["g0_passed"], n_unchanged_rows=man["n_unchanged_rows"], seconds=man["seconds"],
                   own_check_passed=man["own_check_passed"], device=man["versions"]["device"])
        if writer == rd:
            chk = json.loads((out / "check.json").read_text())
            rec["G1"] = {k: {m: round(v[m], 5) for m in ("min_cos", "median_cos", "median_rel_norm")}
                         for k, v in chk["cells"].items()}
        res.append(rec)
    return res


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=1800, retries=0, max_containers=2, volumes=VOL)
def smoke_job(reader, smoke):
    return job(reader, "smoke", smoke)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=3600, retries=0, max_containers=2, volumes=VOL)
def full_job(reader, smoke):
    return job(reader, "full", smoke)


def analysis_module():
    import importlib.util
    import sys
    if "noprompt_analysis" in sys.modules:
        return sys.modules["noprompt_analysis"]
    spec = importlib.util.spec_from_file_location("noprompt_analysis", ANALYSIS)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["noprompt_analysis"] = mod
    spec.loader.exec_module(mod)
    return mod


@app.function(image=cpu_image, cpu=2, memory=16384, timeout=3600, retries=0, max_containers=16, volumes={"/out": outputs})
def cell_job(args):
    N = analysis_module()
    try:
        return N.cell("/out", *args)
    finally:
        outputs.commit()


@app.function(image=cpu_image, cpu=1, memory=4096, timeout=7200, retries=0, volumes={"/out": outputs})
def analyse():
    """Runs every cell job, then the checks and the reading. Returns the small result files."""
    N = analysis_module()
    outputs.reload()
    if Path("/out", N.OUT).exists() and any(Path("/out", N.OUT).iterdir()):
        raise RuntimeError(f"/out/{N.OUT} is not empty")
    failed = []
    for r in cell_job.map(N.cross().JOBS, return_exceptions=True):
        if isinstance(r, BaseException):
            failed.append(repr(r))
        print("cell:", r if not isinstance(r, BaseException) else repr(r), flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} cells failed: {failed[:3]}")
    outputs.reload()
    try:
        N.combine("/out")
    finally:
        outputs.commit()
    out = {}
    for p in sorted(Path("/out", N.OUT).rglob("*.json")):
        out[str(p.relative_to(Path("/out", N.OUT)))] = p.read_text()
    return out


@app.local_entrypoint()
def main(step: str = "smoke", readers: str = "sft,dpo", smoke: str = "smoke"):
    if step == "analyse":
        res = analyse.remote()
        dest = HERE / "results"
        for name, text in res.items():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            (dest / name).write_text(text)
        print(f"wrote {len(res)} files to {dest}")
        return
    fn = {"smoke": smoke_job, "full": full_job}[step]
    failed = False
    for r in fn.starmap([(rd, smoke) for rd in readers.split(",")], return_exceptions=True):
        failed |= isinstance(r, BaseException)
        print(json.dumps(r, indent=1, default=repr))
    if failed:
        raise SystemExit("at least one reader failed; see above")
