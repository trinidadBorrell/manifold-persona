"""Modal CPU launcher for measure 2, the position on in-role replies (wrapper in_role.py; rules THRESHOLDS.md here).
No GPU. The states and the v1.2 prep files are read on the volume; the pass mask comes from the local `rates` step.

  .venv/bin/modal run          experiments/q1_emergence/261127_position_in_role/modal_in_role.py --model olmo2 --step smoke
  .venv/bin/modal run --detach experiments/q1_emergence/261127_position_in_role/modal_in_role.py --model olmo2 --step full

Guards and safety:
- It refuses while approved_hashes.json says PENDING, or when THRESHOLDS.md differs from the approved hash.
- smoke: the inputs dump (kept roles, rows of every cloud in every set) and one source (SFT, in-role, full replies,
  state 17) with 200 draws. full refuses unless the smoke of the same model wrote its files.
- full: every (stage, set, view) source with 4,000 draws, then the combination. A source whose JSON and arrays carry
  this run's fingerprint is skipped, so a second start resumes. The orchestrator runs remote (use --detach), and
  every job commits the volume every 300 seconds and at its end.
"""
import json
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL = modal.is_local()
REPO = HERE.parents[2] if LOCAL else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261127_position_in_role"
OUTSIDE = Path("/Users/brendon/persona-manifolds/judge_validation_261029")
MODELS = ("olmo2", "olmo3")
OUT = "/out/position_in_role/{model}/{step}"
SMOKE_DRAWS, FULL_DRAWS = 200, 4000
COMMIT_EVERY = 300


def files():
    if not LOCAL:
        return []
    import importlib.util
    spec = importlib.util.spec_from_file_location("in_role_local", HERE / "in_role.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    return sorted(set(W.PINS) | {f"{THIS}/in_role.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json",
                                 f"{E}/261113_reply_length_control/length_control.py"})


image = (modal.Image.debian_slim(python_version="3.12")  # the OLMo-2 analysis image (modal_analysis_v12.py)
         .pip_install("torch==2.2.2", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("numpy==1.26.4", "scipy==1.13.1", "scikit-learn==1.9.0", "pandas==3.0.5",
                      "transformers==4.46.3", "tokenizers==0.20.3")
         .env({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}))
for f in files():
    image = image.add_local_file(REPO / f, f"{ROOT}/{f}")
if LOCAL:
    for m in MODELS:
        pm = OUTSIDE / f"{m}_inrole_passmask.json"
        if pm.exists():
            image = image.add_local_file(pm, f"{ROOT}/passmask/{m}_inrole_passmask.json")
app = modal.App("persona-position-in-role-261127", image=image)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "in_role" in sys.modules:
        return sys.modules["in_role"]
    spec = importlib.util.spec_from_file_location("in_role", f"{ROOT}/{THIS}/in_role.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["in_role"] = mod
    spec.loader.exec_module(mod)
    return mod


def committer():
    """Commit the volume every 300 seconds while a job runs (a dropped client or a crash loses at most 5 minutes)."""
    stop = threading.Event()

    def loop():
        while not stop.wait(COMMIT_EVERY):
            try:
                outputs.commit()
            except Exception as e:  # a failed periodic commit is logged; the final commit still runs
                print("periodic commit failed:", repr(e), flush=True)
    threading.Thread(target=loop, daemon=True).start()
    return stop


def passmask(model):
    return f"{ROOT}/passmask/{model}_inrole_passmask.json"


@app.function(cpu=2, memory=16384, timeout=3600, retries=0, max_containers=24, volumes=VOL)
def source_job(args):
    model, step, stage, which, view, n = args
    W = wrapper()
    stop = committer()
    try:
        outputs.reload()
        return W.source_job(model, "/out", OUT.format(model=model, step=step), passmask(model), stage, which, view, n)
    finally:
        stop.set()
        outputs.commit()


@app.function(cpu=2, memory=16384, timeout=1800, retries=0, volumes=VOL)
def dump_job(model, step):
    W = wrapper()
    d = Path(OUT.format(model=model, step=step))
    d.mkdir(parents=True, exist_ok=True)
    try:
        rec = W.inputs_dump(model, "/out", passmask(model))
        W.write_json(d / "inputs.json", rec)
    finally:
        outputs.commit()
    return rec


@app.function(cpu=2, memory=16384, timeout=1800, retries=0, volumes=VOL)
def combine_job(model):
    W = wrapper()
    outputs.reload()
    try:
        W.combine_dir(model, OUT.format(model=model, step="full"), FULL_DRAWS)
    finally:
        outputs.commit()
    return small_files(model, "full")


def small_files(model, step):
    d = Path(OUT.format(model=model, step=step))
    return {p.name: p.read_text() for p in sorted(d.glob("*.json"))}


@app.function(cpu=1, memory=2048, timeout=4 * 3600, retries=0, volumes=VOL)
def orchestrate(model, step):
    W = wrapper()
    stop = committer()
    try:
        rec = dump_job.remote(model, step)
        if not rec["enough_roles"]:
            return dict(stopped=f"{rec['n_kept']} kept roles, fewer than {W.MIN_KEPT}: no reading", files=small_files(model, step))
        if step == "smoke":
            jobs = [(model, step, "sft", "in", W.PRIMARY, SMOKE_DRAWS)]
        else:
            if not Path(OUT.format(model=model, step="smoke"), "sft_in_full_s17.json").exists():
                raise RuntimeError("no smoke output for this model; run --step smoke first")
            jobs = [(model, step, st, s, v, FULL_DRAWS) for st in W.MODELS[model]["stages"] for s in ("in", "all")
                    for v in W.VIEWS]
        failed = []
        for r in source_job.map(jobs, return_exceptions=True):
            print("source:", r if not isinstance(r, BaseException) else repr(r), flush=True)
            if isinstance(r, BaseException):
                failed.append(repr(r))
        if failed:
            raise RuntimeError(f"{len(failed)} sources failed: {failed[:3]}")
        return dict(files=combine_job.remote(model) if step == "full" else small_files(model, step))
    finally:
        stop.set()
        outputs.commit()


def approval_guard():
    import hashlib
    a = json.loads((HERE / "approved_hashes.json").read_text())
    if str(a.get("approved", "")).startswith("PENDING"):
        raise SystemExit("approved_hashes.json says PENDING: the owner has not approved THRESHOLDS.md; no job starts")
    got = hashlib.sha256((HERE / "THRESHOLDS.md").read_bytes()).hexdigest()
    if got != a["thresholds_sha256"]:
        raise SystemExit("THRESHOLDS.md differs from the approved hash; no job starts")


@app.local_entrypoint()
def main(model: str = "olmo2", step: str = "smoke"):
    if model not in MODELS or step not in ("smoke", "full"):
        raise SystemExit("--model olmo2|olmo3 --step smoke|full")
    approval_guard()
    if not (OUTSIDE / f"{model}_inrole_passmask.json").exists():
        raise SystemExit(f"no pass mask for {model}; run `in_role.py rates --model {model}` first")
    res = orchestrate.remote(model, step)
    dest = HERE / "results" / model / step
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in res.get("files", {}).items():
        (dest / name).write_text(text)
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))
    print(f"wrote {len(res.get('files', {}))} files to {dest}")
