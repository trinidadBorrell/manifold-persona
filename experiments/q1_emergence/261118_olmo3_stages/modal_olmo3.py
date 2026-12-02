"""Modal launcher for the OLMo-3 7B stage runs. Same GPU card and torch as the OLMo-2 runs; transformers 4.57.1,
because OLMo-3 needs 4.57 or newer. OLMo-3 weights go to their own volume; outputs go to the shared outputs volume
under olmo3_stages/. Public models, anonymous download; no HF token is used.

  .venv/bin/modal run experiments/q1_emergence/261118_olmo3_stages/modal_olmo3.py --step prefetch    # CPU, SFT/DPO/Instruct
  .venv/bin/modal run experiments/q1_emergence/261118_olmo3_stages/modal_olmo3.py --step envcheck    # GPU, OLMo-2 SFT
  .venv/bin/modal run experiments/q1_emergence/261118_olmo3_stages/modal_olmo3.py --step smoke       # GPU, 3 stages
  .venv/bin/modal run --detach experiments/q1_emergence/261118_olmo3_stages/modal_olmo3.py --step full
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
EXP = f"{ROOT}/experiments/q1_emergence"
GPU = "A100-80GB"
TIMEOUT = {"envcheck": 1800, "smoke": 1800, "full": 10800}
POD_A = "experiments/q1_emergence/261029_instruct_persona_map"
THIS = "experiments/q1_emergence/261118_olmo3_stages"
OLD = "experiments/q1_emergence/261112_stage_own_replies"
STAGES3 = json.loads((REPO / THIS / "stages_olmo3.json").read_text())["7b"] if modal.is_local() else []

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                      "safetensors==0.8.0", "hf-xet==1.7.1")
         .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
         .add_local_file(REPO / "src/manifold_persona/rows.py", f"{ROOT}/src/manifold_persona/rows.py")
         .add_local_file(REPO / POD_A / "gen_extract.py", f"{ROOT}/{POD_A}/gen_extract.py")
         .add_local_file(REPO / POD_A / "gates.py", f"{ROOT}/{POD_A}/gates.py")
         .add_local_file(REPO / "experiments/q1_emergence/261008_base_persona_map/questions_40.json",
                         f"{EXP}/261008_base_persona_map/questions_40.json")
         .add_local_file(REPO / "experiments/q1_emergence/261112_coinflip_stages/stages.json",
                         f"{EXP}/261112_coinflip_stages/stages.json")
         .add_local_file(REPO / "refs/assistant-axis/extraction_questions.jsonl",
                         f"{ROOT}/refs/assistant-axis/extraction_questions.jsonl")
         .add_local_dir(REPO / "refs/assistant-axis/roles/instructions", f"{ROOT}/refs/assistant-axis/roles/instructions")
         .add_local_file(REPO / OLD / "stage_run.py", f"{ROOT}/{OLD}/stage_run.py")
         .add_local_file(REPO / THIS / "stages_olmo3.json", f"{ROOT}/{THIS}/stages_olmo3.json")
         .add_local_file(REPO / THIS / "olmo3_run.py", f"{ROOT}/{THIS}/olmo3_run.py")
         .add_local_file(REPO / THIS / "env_check.py", f"{ROOT}/{THIS}/env_check.py"))
app = modal.App("persona-olmo3-stages-261118", image=image)
weights3 = modal.Volume.from_name("persona-olmo3-7b-weights-261118", create_if_missing=True, version=2)
weights2 = modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
OUT = "/out/olmo3_stages"
SMOKE_LIMIT = 40
SMOKE_TAG = "smoke2"  # the code test for <|endoftext|> as the stop; the first smoke stays in *_smoke


@app.function(cpu=4, memory=8192, timeout=3600, retries=0, volumes={"/weights": weights3})
def prefetch(entry):
    import os
    from huggingface_hub import snapshot_download
    path = snapshot_download(entry["repo"], revision=entry["revision"], token=False, max_workers=8,
                             allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt"])
    weights3.commit()
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    return dict(stage=entry["stage"], path=path, gb=round(size / 1e9, 2))


def run(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 5 minutes. Any non-zero
    exit, or a failed commit, raises."""
    import os
    import subprocess
    import sys
    import threading
    stop, errors = threading.Event(), []

    def committer():
        while not stop.wait(300):
            try:
                outputs.commit()
            except Exception as e:  # noqa: BLE001  (reported after the child ends)
                errors.append(repr(e))

    t = threading.Thread(target=committer, daemon=True)
    t.start()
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
        stop.set()
        t.join(timeout=60)
        outputs.commit()
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:7])}; log {log}")
    if errors:
        raise RuntimeError(f"volume commit failed during the run: {errors[:3]}")


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["envcheck"], retries=0, max_containers=1,
              volumes={"/weights": weights2, "/out": outputs})
def envcheck_job():
    import sys
    Path(OUT).mkdir(parents=True, exist_ok=True)
    res = f"{OUT}/env_check_sft.json"
    run([sys.executable, "-I", f"{ROOT}/{THIS}/env_check.py", "--stage", "sft", "--run", "/out/own_replies/sft_full",
         "--out", res], f"{OUT}/env_check_sft.log")
    return json.loads(Path(res).read_text())


def gate_summary(out):
    g = json.loads((out / "gates.json").read_text())
    return g["passed"], {name: v["pass"] for name, v in g["gates"].items()}


def wrapper_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("olmo3_run_check", f"{ROOT}/{THIS}/olmo3_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def require_smoke(stage, variant):
    """A full run needs a passed smoke of the same stage and variant, with the same code and runtime."""
    smoke = Path(f"{OUT}/{stage}_{variant}_{SMOKE_TAG}")
    receipt = smoke.parent / f"{smoke.name}.stage_receipt.json"
    if not (smoke / "gates.json").exists() or not receipt.exists():
        raise RuntimeError(f"no smoke result for {stage} {variant}; run --step smoke first")
    passed, gates = gate_summary(smoke)
    if not passed:
        raise RuntimeError(f"{stage} {variant} smoke gates failed: {gates}")
    M = wrapper_module()
    W = M.load_wrapper()
    rec = json.loads(receipt.read_text())
    bad = (["code"] if rec.get("code") != M.code_hashes(W) else []) + M.runtime_mismatch(rec.get("runtime", {}),
                                                                                       W.runtime())
    if bad:
        raise RuntimeError(f"{stage} {variant}: the smoke ran with different {bad}; run the smoke again")


def job(stage, step):
    """Both variants of one stage in one container: the main grid, then the bare default. A gate failure in one
    variant does not stop the other; the job raises at the end with every variant's gate results."""
    import sys
    results, failed = [], []
    for variant in ("main", "bare"):
        if step == "full":
            require_smoke(stage, variant)
        tag = SMOKE_TAG if step == "smoke" else step
        out = Path(f"{OUT}/{stage}_{variant}_{tag}")
        out.parent.mkdir(parents=True, exist_ok=True)
        log = str(out.parent / f"{stage}_{variant}_{tag}.log")
        wrapper = f"{ROOT}/{THIS}/olmo3_run.py"
        extra = []
        if step == "smoke":
            extra = (["--roles", "canary"] if variant == "main" else []) + ["--limit", str(SMOKE_LIMIT)]
        base = [sys.executable, "-I", wrapper, "--stage", stage, "--variant", variant]
        run(base + ["gen", "--out", str(out)] + extra, log)
        error = None
        try:
            run(base + ["gates", "--run", str(out)], log)
        except RuntimeError as e:  # exit 3 is a failed gate; the gate results are read below
            error = str(e)
        passed, gates = gate_summary(out) if (out / "gates.json").exists() else (False, None)
        man = json.loads((out / "manifest.json").read_text())
        results.append(dict(stage=stage, variant=variant, step=step, out=str(out), n_rows=man["n_rows"],
                            n_invalid=man["n_invalid"], seconds=man["seconds"], stop_reasons=man["stop_reasons"],
                            gates_passed=passed, gates=gates, gates_error=error))
        if not passed:
            failed.append(f"{variant}: {gates if gates is not None else error}")
    if failed:
        raise RuntimeError(f"{stage} {step}: gates did not pass: {failed}; results {json.dumps(results)}")
    return results


VOL3 = {"/weights": weights3, "/out": outputs}


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, max_containers=3, volumes=VOL3)
def smoke_job(stage):
    return job(stage, "smoke")


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, max_containers=3, volumes=VOL3)
def full_job(stage):
    return job(stage, "full")


@app.local_entrypoint()
def main(step: str = "smoke", stages: str = "sft,dpo,instruct"):
    if step == "prefetch":  # only the stages asked for; base joins later, for Reach
        for r in prefetch.map([e for e in STAGES3 if e["stage"] in stages.split(",")]):
            print(r)
        return
    if step == "envcheck":
        res = envcheck_job.remote()
        print(json.dumps({k: v for k, v in res.items() if k != "g4_rows"}, indent=1))
        if not res["passed"]:
            raise SystemExit("env check failed: the new image does not reproduce the OLMo-2 states or replies")
        return
    fn = {"smoke": smoke_job, "full": full_job}[step]
    failed = False
    for r in fn.map(stages.split(","), return_exceptions=True):
        failed |= isinstance(r, BaseException)
        print(json.dumps(r, indent=1, default=repr))
    if failed:
        raise SystemExit("at least one stage failed; see above")
