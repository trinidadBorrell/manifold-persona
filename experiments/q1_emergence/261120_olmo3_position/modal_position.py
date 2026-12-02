"""Modal launcher for OLMo-3 Position (wrapper: olmo3_position.py; rules: the OLMo-2 THRESHOLDS.md v1.2, unchanged).

  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_position/modal_position.py --step length-smoke  # GPU, 64 rows
  .venv/bin/modal run --detach experiments/q1_emergence/261120_olmo3_position/modal_position.py --step length   # GPU
  .venv/bin/modal run --detach experiments/q1_emergence/261120_olmo3_position/modal_position.py --step power    # CPU
  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_position/modal_position.py --step measure           # CPU
  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_position/modal_position.py --step bare              # CPU

length: one A100 per stage; each job re-reads the main run, then the bare run. power and measure follow the OLMo-2
launcher (../261112_stage_own_replies/modal_analysis_v12.py): prep once, 30 sources, P1-P3; measure refuses unless
the power check passed.
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261120_olmo3_position"
FILES = [f"{THIS}/olmo3_position.py",
         f"{E}/261112_stage_own_replies/analysis_v12.py",
         f"{E}/261113_reply_length_control/length_control.py",
         f"{E}/261112_free_checks/check_role_count.py",
         f"{E}/261112_free_checks/check3_lu_scale.py",
         f"{E}/261112_free_checks/check_default_readers.py",
         f"{E}/261029_instruct_persona_map/analysis.py",
         f"{E}/261029_fixed_text_read_through/maps.py",
         f"{E}/261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py",
         f"{E}/261112_coinflip_stages/stages.json",  # read by length_control.py at import; replaced by the wrapper
         f"{E}/261118_olmo3_stages/stages_olmo3.json",
         f"{E}/261118_olmo3_stages/hf_receipt_261119.json",
         "src/manifold_persona/rows.py"]
STAGES = ("sft", "dpo", "instruct")
GPU = "A100-80GB"
CAP_USD, USD_PER_GPU_MIN, EST_GPU_MIN = 6.0, 0.057, dict(smoke=6.0, full=25.0)  # per stage
OUT = "/out/olmo3_position/analysis"


def with_files(img):
    for f in FILES:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img


ENV = {"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
       "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
gpu_image = with_files(modal.Image.debian_slim(python_version="3.12")
                       .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
                       .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2",
                                    "huggingface_hub==0.36.2", "safetensors==0.8.0", "hf-xet==1.7.1")
                       .env(ENV))
# The OLMo-2 analysis image, except transformers and tokenizers, which must read OLMo-3's tokenizers.
cpu_image = with_files(modal.Image.debian_slim(python_version="3.12")
                       .pip_install("torch==2.2.2", index_url="https://download.pytorch.org/whl/cpu")
                       .pip_install("numpy==1.26.4", "scipy==1.13.1", "scikit-learn==1.9.0", "pandas==3.0.5",
                                    "transformers==4.57.1", "tokenizers==0.22.1")
                       .env(dict(ENV, HF_HUB_OFFLINE="1")))
app = modal.App("persona-olmo3-position-261120")
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "olmo3_position" in sys.modules:
        return sys.modules["olmo3_position"]
    spec = importlib.util.spec_from_file_location("olmo3_position", f"{ROOT}/{THIS}/olmo3_position.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_position"] = mod
    spec.loader.exec_module(mod)
    return mod


def run(cmd, log):
    import os
    import subprocess
    import sys
    print("$", " ".join(cmd), flush=True)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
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
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:])}; log {log}")


def length(stage, limit):
    import sys
    outputs.reload()
    res = {}
    for v in ("main", "bare"):
        cmd = [sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_position.py", "length", "--stage", stage, "--variant", v,
               "--root", "/out"] + (["--limit", str(limit)] if limit else [])
        run(cmd, f"/out/olmo3_position/logs/length_{v}_{stage}{'_smoke' if limit else ''}.log")
        d = Path("/out/olmo3_position/length") / v / (f"{stage}_smoke" if limit else stage)
        res[v] = dict(manifest=json.loads((d / "manifest.json").read_text()),
                      check=json.loads((d / "check.json").read_text()), support=json.loads((d / "support.json").read_text()))
    return stage, res


@app.function(image=gpu_image, gpu=GPU, cpu=8, memory=65536, timeout=1500, retries=0, max_containers=3, volumes=VOL)
def length_smoke_job(stage):
    return length(stage, 64)


@app.function(image=gpu_image, gpu=GPU, cpu=8, memory=65536, timeout=3600, retries=0, max_containers=3, volumes=VOL)
def length_job(stage):
    return length(stage, 0)


def analysis():
    W = wrapper()
    return W, W.analysis_module("/out")


def versions():
    import numpy, scipy, sklearn, pandas, torch, transformers, tokenizers, platform
    return dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, pandas=pandas.__version__, torch=torch.__version__,
                transformers=transformers.__version__, tokenizers=tokenizers.__version__)


@app.function(image=cpu_image, cpu=8, memory=65536, timeout=7200, retries=0, volumes=VOL)
def prep_job():
    from transformers import AutoTokenizer
    W, A = analysis()
    st = W.entries()
    toks = {s: AutoTokenizer.from_pretrained(st[s]["repo"], revision=st[s]["revision"], local_files_only=True)
            for s in A.STAGES}
    runtime = dict(versions=versions(), tokenizers={s: dict(repo=st[s]["repo"], revision=st[s]["revision"]) for s in A.STAGES})
    try:
        return A.prep("/out", OUT, [], toks, runtime=runtime)
    finally:
        outputs.commit()


@app.function(image=cpu_image, cpu=2, memory=16384, timeout=3600, retries=0, max_containers=30, volumes=VOL)
def source_job(args):
    _, A = analysis()
    try:
        return A.source("/out", OUT, *args, runtime=dict(versions=versions()))
    finally:
        outputs.commit()


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=1800, retries=0, volumes=VOL)
def power_job():
    _, A = analysis()
    try:
        return A.power(OUT)
    finally:
        outputs.commit()


@app.function(image=cpu_image, cpu=2, memory=16384, timeout=1800, retries=0, volumes=VOL)
def measure_job():
    _, A = analysis()
    try:
        A.measure(OUT)
    finally:
        outputs.commit()
    return {str(p.relative_to(OUT)): p.read_text() for p in sorted(Path(OUT).rglob("*.json")) if p.name != "meta.json"}


@app.function(image=cpu_image, cpu=4, memory=32768, timeout=3600, retries=0, volumes=VOL)
def bare_job():
    import sys
    outputs.reload()
    run([sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_position.py", "bare", "--root", "/out"],
        "/out/olmo3_position/logs/bare.log")
    return Path(OUT, "bare_report.json").read_text()


def power_summary(pw):
    gated = {k: dict(P1=all(x["within_10pct"] and x["spread_unchanged"] for x in pw["P1"][k].values()),
                     P2=all(x["within_001"] for x in pw["P2"][k].values())) for k in pw["gated_sources"]}
    return dict(passed=pw["passed"], gated=gated,
                P3={k: dict(rates=v["rates"], smallest_with_80pct=v["smallest_with_80pct"]) for k, v in pw["P3"].items()})


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=10800, retries=0, volumes=VOL)
def orchestrate(step):
    _, A = analysis()
    if step == "power":
        outputs.reload()
        prep = None
        if not Path(OUT, "prep.json").exists():
            prep = prep_job.remote()
            print("prep:", json.dumps(prep, default=str), flush=True)
        outputs.reload()
        if not json.loads(Path(OUT, "prep.json").read_text())["first16"]["support"]["passed"]:
            raise RuntimeError("first16 support failed; see prep.json")
        prep_rec = A.read_prep(OUT)
        todo = [s for s in A.all_sources() if A.source_problem(OUT, prep_rec, *s)]
        print(f"sources to run: {len(todo)} of {len(A.all_sources())}", flush=True)
        failed = [repr(r) for r in source_job.map(todo, return_exceptions=True) if isinstance(r, BaseException)]
        if failed:
            raise RuntimeError(f"{len(failed)} sources failed: {failed[:3]}")
        pw = power_job.remote()
        outputs.reload()
        return dict(power=power_summary(pw), power_json=Path(OUT, "power.json").read_text(),
                    prep_json=Path(OUT, "prep.json").read_text())
    if step == "measure":
        return measure_job.remote()
    raise ValueError(step)


def cost_guard(step):
    est = len(STAGES) * EST_GPU_MIN[step]
    print(f"cost guard: about {est:.0f} GPU minutes (${est * USD_PER_GPU_MIN:.2f}); cap ${CAP_USD:.0f}", flush=True)
    if est * USD_PER_GPU_MIN > CAP_USD:
        raise SystemExit("the estimate is above the cap; no job was started")


@app.local_entrypoint()
def main(step: str = "length-smoke"):
    dest = HERE / "results"
    dest.mkdir(parents=True, exist_ok=True)
    if step in ("length-smoke", "length"):
        cost_guard("smoke" if step == "length-smoke" else "full")
        fn = length_smoke_job if step == "length-smoke" else length_job
        out = {}
        for r in fn.map(STAGES, return_exceptions=True):
            if isinstance(r, BaseException):
                print("failed:", repr(r))
                continue
            stage, res = r
            out[stage] = res
            for v, x in res.items():
                c = {k: (round(y["min_cos"], 4), round(y["median_cos"], 4)) for k, y in x["check"]["cells"].items()}
                print(f"{stage} {v}: {x['manifest']['n_rows']} rows, C0 {'PASS' if x['check']['passed'] else 'FAIL'} {c}, "
                      f"first16 available {x['support']['first16']['available']} "
                      f"(lowest {x['support']['first16']['lowest']}), {x['manifest']['seconds']}s")
        (dest / f"{step}.json").write_text(json.dumps(out, indent=1))
        if len(out) < len(STAGES):
            raise SystemExit("at least one stage failed")
    elif step == "power":
        res = orchestrate.remote("power")
        (dest / "power.json").write_text(res["power_json"])
        (dest / "prep.json").write_text(res["prep_json"])
        print(json.dumps(res["power"], indent=1))
    elif step == "measure":
        for name, text in orchestrate.remote("measure").items():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            (dest / name).write_text(text)
        print("results:", dest / "results_v12.json")
    elif step == "bare":
        (dest / "bare_report.json").write_text(bare_job.remote())
        print("bare report:", dest / "bare_report.json")
    else:
        raise SystemExit("step must be length-smoke, length, power, measure or bare")
