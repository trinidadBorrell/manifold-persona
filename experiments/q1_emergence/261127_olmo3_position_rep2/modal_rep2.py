"""Modal launcher of the OLMo-3 Position second run (inner-loop order position_olmo3_rep2; rules: THRESHOLDS.md here,
DRAFT until the owner approves it; wrapper: rep2_position.py). Outputs: volume persona-gpu-runs-261112 under
olmo3_position_rep2/ only. Run 1 (olmo3_stages/, olmo3_position/) is read, never written.

Guards before any container starts (every step):
- THRESHOLDS.md is approved: approved_hashes.json holds the owner's words, not PENDING, and the rule files match.
- Cost guard: the step's estimate and the whole run's high estimate; stop above the cap (rep2_position.CAP_USD).
- The step's inputs exist: a passed check file of the step before, or the HF receipt it needs.
In the containers: retries=0; a hard timeout per job; a volume commit every 300 s from a thread and one at the end;
every output path is under olmo3_position_rep2/; a finished cell (same code, passed checks) is skipped, so a step can
start again after a stop. full, length, power and measure run inside one remote orchestrator, so `--detach` keeps
the whole step alive when the client disconnects.

  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step power-design   # CPU
  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step smoke          # GPU
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step full  # GPU
  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step hf-gen         # CPU, HF
  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step length-smoke   # GPU
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step length  # GPU
  .venv/bin/modal run experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step hf-length      # CPU, HF
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step power # CPU
  .venv/bin/modal run --detach experiments/q1_emergence/261127_olmo3_position_rep2/modal_rep2.py --step measure  # CPU
Fetch the small files of a step (never the arrays):
  .venv/bin/modal volume get persona-gpu-runs-261112 olmo3_position_rep2/small/<gen_smoke|gen_full|length|power_design|analysis> \
      experiments/q1_emergence/261127_olmo3_position_rep2/fetched/
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261127_olmo3_position_rep2"
WT = f".claude/worktrees/privileged-axis-training-stage-693565/{E}"
FILES = ["src/manifold_persona/rows.py", "refs/assistant-axis/extraction_questions.jsonl",
         f"{E}/261029_instruct_persona_map/gen_extract.py", f"{E}/261029_instruct_persona_map/gates.py",
         f"{E}/261029_instruct_persona_map/analysis.py", f"{E}/261029_fixed_text_read_through/maps.py",
         f"{E}/261008_base_persona_map/questions_40.json", f"{E}/261112_coinflip_stages/stages.json",
         f"{E}/261112_stage_own_replies/stage_run.py", f"{E}/261112_stage_own_replies/analysis_v12.py",
         f"{E}/261112_stage_own_replies/THRESHOLDS.md", f"{E}/261113_reply_length_control/length_control.py",
         f"{E}/261113_reply_length_control/THRESHOLDS.md", f"{E}/261112_free_checks/check_role_count.py",
         f"{E}/261112_free_checks/check3_lu_scale.py", f"{E}/261112_free_checks/check_default_readers.py",
         f"{E}/261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py",
         f"{E}/261118_olmo3_stages/stages_olmo3.json", f"{E}/261118_olmo3_stages/hf_receipt_261119.json",
         f"{E}/261118_olmo3_stages/olmo3_run.py", f"{E}/261120_olmo3_position/olmo3_position.py",
         f"{WT}/261113_self_entropy/QUESTIONS_REPEAT.json",
         f"{THIS}/rep2_position.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json"]
RECEIPTS = [f"{THIS}/hf_receipt_gen.json", f"{THIS}/hf_receipt_length.json"]  # added when they exist
LOCAL_FOR_HF = ["NOTE.md", "THRESHOLDS.md", "approved_hashes.json", "rep2_position.py", "modal_rep2.py", "test_rep2.py"]
GPU = "A100-80GB"
STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("main", "bare")
VIEWS = ("full", "first16")
COMMIT_EVERY_S = 300
TIMEOUT = {"smoke": 1800, "full": 10800, "length-smoke": 1500, "length": 3600}  # = rep2_position.TIMEOUT_S
HF_REPO = "brend0nc/manifold-persona-experiment-artifacts"
HF_DST = THIS
SKIP = {"acts_parts", "rows.partial.jsonl"}  # working files of pod A's generator; not uploaded (as run 1)


def with_files(img):
    for f in FILES + [r for r in RECEIPTS if (REPO / r).exists()]:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img.add_local_dir(REPO / "refs/assistant-axis/roles/instructions",
                             f"{ROOT}/refs/assistant-axis/roles/instructions")


ENV = {"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
       "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
# The images of run 1: generation (modal_olmo3.py) and analysis (modal_position.py).
gpu_image = with_files(modal.Image.debian_slim(python_version="3.12")
                       .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
                       .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2",
                                    "huggingface_hub==0.36.2", "safetensors==0.8.0", "hf-xet==1.7.1")
                       .env(ENV))
cpu_image = with_files(modal.Image.debian_slim(python_version="3.12")
                       .pip_install("torch==2.2.2", index_url="https://download.pytorch.org/whl/cpu")
                       .pip_install("numpy==1.26.4", "scipy==1.13.1", "scikit-learn==1.9.0", "pandas==3.0.5",
                                    "transformers==4.57.1", "tokenizers==0.22.1")
                       .env(dict(ENV, HF_HUB_OFFLINE="1")))
hf_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.2", "hf-xet==1.7.1")
for _f in LOCAL_FOR_HF:
    hf_image = hf_image.add_local_file(HERE / _f, f"/local/{_f}")
app = modal.App("persona-olmo3-position-rep2-261127")
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "rep2_position" in sys.modules:
        return sys.modules["rep2_position"]
    spec = importlib.util.spec_from_file_location("rep2_position", REPO / THIS / "rep2_position.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rep2_position"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 300 s from a thread and
    once at the end. A non-zero exit, or a failed commit, raises."""
    import os
    import subprocess
    import sys
    import threading
    stop, errors = threading.Event(), []

    def committer():
        while not stop.wait(COMMIT_EVERY_S):
            try:
                outputs.commit()
            except Exception as e:  # noqa: BLE001  (reported after the child ends)
                errors.append(repr(e))

    t = threading.Thread(target=committer, daemon=True)
    t.start()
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
        stop.set()
        t.join(timeout=60)
        outputs.commit()
    if code:
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:10])}; log {log}")
    if errors:
        raise RuntimeError(f"volume commit failed during the run: {errors[:3]}")


def py():
    import sys
    return [sys.executable, "-I", f"{ROOT}/{THIS}/rep2_position.py"]


def small_copy(src, dst, names):
    """Copy the small files of a run folder for the fetch; the arrays stay where they are."""
    import shutil
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        if (Path(src) / n).exists():
            shutil.copyfile(Path(src) / n, dst / n)


def code_now():
    W = wrapper()
    M = W.gen_module()
    Wr = M.load_wrapper()
    return M, Wr, M.code_hashes(Wr)


def gen_finished(out, code):
    receipt = out.parent / f"{out.name}.stage_receipt.json"
    if not (out / "gates.json").exists() or not receipt.exists():
        return False
    return bool(json.loads((out / "gates.json").read_text())["passed"]) and json.loads(receipt.read_text())["code"] == code


def require_smoke(stage, variant, smoke):
    """A full run needs a passed smoke of the same stage and variant, with the same code and runtime."""
    W = wrapper()
    M, Wr, code = code_now()
    out = Path("/out") / W.GEN.format(stage=stage, variant=variant, tag=smoke)
    receipt = out.parent / f"{out.name}.stage_receipt.json"
    if not (out / "gates.json").exists() or not receipt.exists():
        raise RuntimeError(f"no smoke result for {stage} {variant} at {out}; run --step smoke first")
    if not json.loads((out / "gates.json").read_text())["passed"]:
        raise RuntimeError(f"{stage} {variant}: the smoke gates failed")
    rec = json.loads(receipt.read_text())
    bad = (["code"] if rec.get("code") != code else []) + M.runtime_mismatch(rec.get("runtime", {}), Wr.runtime())
    if bad:
        raise RuntimeError(f"{stage} {variant}: the smoke ran with different {bad}; run a new smoke")


def stage_lock(name, timeout_s):
    """A lock file on the volume for one stage of one step: a second launch (for example after a client disconnect,
    while the first orchestrator still runs) refuses to work on the same folder. A lock older than the job's hard
    stop is stale and is replaced."""
    import contextlib
    import os
    import time

    @contextlib.contextmanager
    def held():
        W = wrapper()
        outputs.reload()
        lock = Path("/out") / W.OUT / "locks" / f"{name}.json"
        if lock.exists() and time.time() - json.loads(lock.read_text())["time"] < timeout_s:
            raise RuntimeError(f"{lock} exists: another job works on {name}; wait for it or check it")
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text(json.dumps(dict(time=time.time(), call=os.environ.get("MODAL_TASK_ID"))))
        outputs.commit()
        try:
            yield
        finally:
            lock.unlink(missing_ok=True)
            outputs.commit()
    return held()


def gen_stage(stage, step, smoke):
    """Both variants of one stage: the input dump (smoke), generation, pod A's gates G1-G5, small copies."""
    W = wrapper()
    W.require_approval(REPO / THIS)
    outputs.reload()
    tag = smoke if step == "smoke" else "full"
    small = Path("/out") / W.SMALL / f"gen_{tag}"
    logs = f"/out/{W.OUT}/logs"
    if step == "smoke":
        run_cmd(py() + ["inputs", "--stage", stage, "--out", str(small / "inputs")], f"{logs}/inputs_{stage}.log")
    _, _, code = code_now()
    res, failed = {}, []
    for v in VARIANTS:
        out = W.assert_new_path(Path("/out") / W.GEN.format(stage=stage, variant=v, tag=tag))
        log = f"{logs}/gen_{stage}_{v}_{tag}.log"
        if step == "full":
            require_smoke(stage, v, smoke)
        skipped = gen_finished(out, code)
        error = None
        if not skipped:
            if not (out / "manifest.json").exists():
                extra = ((["--roles", "canary"] if v == "main" else []) + ["--limit", str(W.SMOKE_LIMIT)]
                         if step == "smoke" else [])
                run_cmd(py() + ["gen", "--stage", stage, "--variant", v, "--out", str(out)] + extra, log)
            if not (out / "gates.json").exists():
                try:
                    run_cmd(py() + ["gates", "--stage", stage, "--variant", v, "--run", str(out)], log)
                except RuntimeError as e:  # exit 3 is a failed gate; gates.json is read below
                    error = str(e)
        dst = small / f"{stage}_{v}"
        small_copy(out, dst, ["gates.json", "manifest.json", "grid.json", "SHA256SUMS.txt", "raw_read.md",
                              "olmo3_run.json"])
        small_copy(out.parent, dst, [f"{out.name}.stage_receipt.json", f"{out.name}.rep2.json"])
        for a, b in ((f"{out.name}.stage_receipt.json", "stage_receipt.json"), (f"{out.name}.rep2.json", "rep2.json")):
            if (dst / a).exists():
                (dst / a).replace(dst / b)
        gates = json.loads((out / "gates.json").read_text()) if (out / "gates.json").exists() else None
        man = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
        res[v] = dict(out=str(out), skipped=skipped, n_rows=man.get("n_rows"), n_invalid=man.get("n_invalid"),
                      seconds=man.get("seconds"), gates_passed=bool(gates and gates["passed"]),
                      gates={k: x["pass"] for k, x in gates["gates"].items()} if gates else None, error=error)
        if not res[v]["gates_passed"]:
            failed.append(v)
    outputs.commit()
    if failed:
        raise RuntimeError(f"{stage} {step}: gates did not pass for {failed}: {json.dumps(res)}")
    return stage, res


@app.function(image=gpu_image, gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, scaledown_window=10,
              max_containers=3, volumes=VOL)
def smoke_job(stage, smoke):
    with stage_lock(f"gen_{smoke}_{stage}", TIMEOUT["smoke"]):
        return gen_stage(stage, "smoke", smoke)


@app.function(image=gpu_image, gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, scaledown_window=10,
              max_containers=3, volumes=VOL)
def full_job(stage, smoke):
    with stage_lock(f"gen_full_{stage}", TIMEOUT["full"]):
        return gen_stage(stage, "full", smoke)


def length_finished(out):
    W = wrapper()
    if not (out / "check.json").exists() or not (out / "manifest.json").exists():
        return False
    man = json.loads((out / "manifest.json").read_text())
    code = dict(length_control_py=W.CODE_PINS[W.Q / "261113_reply_length_control/length_control.py"],
                rows_py=W.ROWS_PY_WORKING_SHA256)
    return bool(json.loads((out / "check.json").read_text())["passed"]) and man["code"] == code


def length_stage(stage, step):
    """Both variants of one stage: the run-1 length control (C0, first16 and first32 states) on this run's replies."""
    W = wrapper()
    W.require_approval(REPO / THIS)
    outputs.reload()
    limit = W.LENGTH_SMOKE_LIMIT if step == "length-smoke" else 0
    res = {}
    for v in VARIANTS:
        base = W.assert_new_path(Path("/out") / W.LENGTH.format(variant=v, stage=stage))
        out = base.parent / f"{stage}_smoke" if limit else base
        if step == "length" and not length_finished(base.parent / f"{stage}_smoke"):
            raise RuntimeError(f"{stage} {v}: no passed length smoke; run --step length-smoke first")
        skipped = length_finished(out)
        if not skipped:
            run_cmd(py() + ["length", "--stage", stage, "--variant", v, "--root", "/out"]
                    + (["--limit", str(limit)] if limit else []), f"/out/{W.OUT}/logs/length_{v}_{stage}_{step}.log")
        small_copy(out, Path("/out") / W.SMALL / ("length_smoke" if limit else "length") / v / stage,
                   ["check.json", "manifest.json", "support.json", "SHA256SUMS.txt", "wrapper.json", "rep2.json"])
        man = json.loads((out / "manifest.json").read_text())
        res[v] = dict(out=str(out), skipped=skipped, n_rows=man["n_rows"], check_passed=man["check_passed"],
                      seconds=man["seconds"])
    outputs.commit()
    return stage, res


@app.function(image=gpu_image, gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["length-smoke"], retries=0,
              scaledown_window=10, max_containers=3, volumes=VOL)
def length_smoke_job(stage):
    with stage_lock(f"length_smoke_{stage}", TIMEOUT["length-smoke"]):
        return length_stage(stage, "length-smoke")


@app.function(image=gpu_image, gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["length"], retries=0,
              scaledown_window=10, max_containers=3, volumes=VOL)
def length_job(stage):
    with stage_lock(f"length_{stage}", TIMEOUT["length"]):
        return length_stage(stage, "length")


@app.function(image=cpu_image, cpu=4, memory=32768, timeout=3600, retries=0, max_containers=6, volumes=VOL)
def design_source_job(args):
    W = wrapper()
    W.require_approval(REPO / THIS)
    stage, view = args
    run_cmd(py() + ["power-design", "source", "--stage", stage, "--view", view, "--root", "/out"],
            f"/out/{W.OUT}/logs/power_design_{stage}_{view}.log")
    return args


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=1800, retries=0, volumes=VOL)
def design_combine_job():
    W = wrapper()
    out = Path("/out") / W.POWER_DESIGN
    run_cmd(py() + ["power-design", "combine", "--root", "/out"], f"/out/{W.OUT}/logs/power_design_combine.log")
    small_copy(out, Path("/out") / W.SMALL / "power_design",
               ["power_design.json"] + [f"{s}_{v}.json" for s in STAGES for v in VIEWS])
    outputs.commit()
    return (out / "power_design.json").read_text()


@app.function(image=cpu_image, cpu=8, memory=65536, timeout=7200, retries=0, volumes=VOL)
def prep_job():
    W = wrapper()
    W.require_approval(REPO / THIS)
    run_cmd(py() + ["analysis", "prep", "--root", "/out"], f"/out/{W.OUT}/logs/analysis_prep.log")


@app.function(image=cpu_image, cpu=2, memory=16384, timeout=3600, retries=0, max_containers=30, volumes=VOL)
def source_job(args):
    W = wrapper()
    st, v, f = args
    run_cmd(py() + ["analysis", "source", "--stage", st, "--view", v, "--feature", f, "--root", "/out"],
            f"/out/{W.OUT}/logs/analysis_source_{st}_{v}_{f}.log")
    return args


@app.function(image=cpu_image, cpu=4, memory=32768, timeout=7200, retries=0, volumes=VOL)
def analysis_cmd_job(what):
    W = wrapper()
    W.require_approval(REPO / THIS)
    outputs.reload()
    run_cmd(py() + ["analysis", what, "--root", "/out"], f"/out/{W.OUT}/logs/analysis_{what}.log")


def copy_analysis_small():
    W = wrapper()
    out = Path("/out") / W.ANALYSIS
    dst = Path("/out") / W.SMALL / "analysis"
    small_copy(out, dst, ["prep.json", "power.json", "results_v12.json", "bare_report.json", "control.json"])
    for sub in ("sources", "control"):
        if (out / sub).exists():
            small_copy(out / sub, dst / sub, sorted(p.name for p in (out / sub).glob("*.json")))
    outputs.commit()


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=14400, retries=0, volumes=VOL)
def orchestrate(step, smoke="smoke"):
    """One remote function for each long step, so that `modal run --detach` keeps every job of the step alive."""
    W = wrapper()
    W.require_approval(REPO / THIS)
    outputs.reload()
    summary_dir = Path("/out") / W.SMALL / "steps"
    summary_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    if step in ("full", "length"):
        fn = full_job if step == "full" else length_job
        args = [(s, smoke) for s in STAGES] if step == "full" else [(s,) for s in STAGES]
        for r in fn.starmap(args, return_exceptions=True):
            if isinstance(r, BaseException):
                out.setdefault("failed", []).append(repr(r))
            else:
                out[r[0]] = r[1]
    elif step == "power-design":
        jobs = [(s, v) for s in STAGES for v in VIEWS]
        failed = [repr(r) for r in design_source_job.map(jobs, return_exceptions=True) if isinstance(r, BaseException)]
        if failed:
            out["failed"] = failed
        else:
            out["power_design"] = json.loads(design_combine_job.remote())
    elif step == "power":
        if not (Path("/out") / W.ANALYSIS / "prep.json").exists():
            prep_job.remote()
        outputs.reload()
        A = W.position_module().analysis_module("/out")
        an = Path("/out") / W.ANALYSIS
        prep = A.read_prep(an)
        if not prep["first16"]["support"]["passed"]:
            raise RuntimeError("first16 support failed; see prep.json")
        todo = [s for s in A.all_sources() if A.source_problem(an, prep, *s)]
        print(f"sources to run: {len(todo)} of {len(A.all_sources())}", flush=True)
        failed = [repr(r) for r in source_job.map(todo, return_exceptions=True) if isinstance(r, BaseException)]
        if failed:
            out["failed"] = failed
        else:
            analysis_cmd_job.remote("power")
            out["power"] = "done"
        copy_analysis_small()
    elif step == "measure":
        for what in ("measure", "bare", "control"):
            analysis_cmd_job.remote(what)
        copy_analysis_small()
        out["measure"] = "done"
    else:
        raise ValueError(step)
    (summary_dir / f"{step}.json").write_text(json.dumps(out, indent=1, default=repr))
    outputs.commit()
    if out.get("failed"):
        raise RuntimeError(f"{step}: {len(out['failed'])} jobs failed: {out['failed'][:3]}")
    return out


@app.function(image=hf_image, secrets=[modal.Secret.from_name("hf-write")], volumes={"/out": outputs}, cpu=4,
              memory=16384, timeout=10800, retries=0)
def hf_upload(batch):
    """One commit to the private HF dataset, then the remote SHA-256 and size of every file, and each run folder's
    SHA256SUMS.txt against the files (the checks of ../261118_olmo3_stages/hf_upload.py). Token never printed."""
    import hashlib
    import os
    from huggingface_hub import CommitOperationAdd, HfApi

    def sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    dirs = {"gen": [("olmo3_position_rep2/gen", "runs/gen")],
            "length": [("olmo3_position_rep2/length", "runs/length")],
            "length-run1": [("olmo3_position/length", "run1_length")]}[batch]
    local = {}
    for vol, dst in dirs:
        root = Path("/out") / vol
        for f in sorted(root.rglob("*")):
            rel = f.relative_to(root)
            if f.is_file() and not SKIP & set(rel.parts) and not f.name.endswith(".tmp"):
                local[f"{HF_DST}/{dst}/{rel.as_posix()}"] = f
    for f in LOCAL_FOR_HF:
        local[f"{HF_DST}/code_{batch}/{f}"] = Path("/local") / f
    meta = {k: (p, sha(p), p.stat().st_size) for k, p in local.items()}
    by_path = {str(p): h for p, h, _ in meta.values()}
    bad = []
    for vol, _ in dirs:
        for s in sorted((Path("/out") / vol).rglob("SHA256SUMS.txt")):
            for line in s.read_text().splitlines():
                h, name = line.split(maxsplit=1)
                if by_path.get(str(s.parent / name.strip())) != h:
                    bad.append(str(s.parent / name.strip()))
    if bad:
        raise SystemExit(f"files differ from their run's SHA256SUMS.txt: {bad[:5]}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    rev = api.create_commit(repo_id=HF_REPO, repo_type="dataset",
                            commit_message=f"OLMo-3 Position second run ({batch}), order position_olmo3_rep2",
                            operations=[CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(p))
                                        for k, (p, _, _) in meta.items()]).oid
    remote = {x.path: x for x in api.get_paths_info(HF_REPO, list(local), repo_type="dataset", revision=rev, expand=True)}
    rows, ok = [], True
    for k, (p, h, n) in meta.items():
        r = remote.get(k)
        rh = r.lfs.sha256 if r is not None and getattr(r, "lfs", None) is not None else None
        if r is not None and rh is None:
            rh = sha(api.hf_hub_download(HF_REPO, k, repo_type="dataset", revision=rev))
        good = r is not None and rh == h and r.size == n
        ok &= good
        rows.append(dict(path=k, source=str(p), sha256=h, size=n, remote_sha256=rh, match=good))
    receipt = dict(repo=HF_REPO, revision=rev, batch=batch, verified=ok, sha256sums_checked=True, n_files=len(rows),
                   n_match=sum(r["match"] for r in rows), bytes=sum(r["size"] for r in rows), files=rows)
    Path(f"/out/olmo3_position_rep2/hf_receipt_{batch}.json").write_text(json.dumps(receipt, indent=1))
    outputs.commit()
    return receipt


def require_local(path, what):
    if not Path(path).exists():
        raise SystemExit(f"{what}: {path} is missing; no job was started")


def require_check(name):
    p = HERE / "results" / f"check_{name}.json"
    require_local(p, f"the check file of step {name}")
    if not json.loads(p.read_text())["all_passed"]:
        raise SystemExit(f"{p}: the checks of step {name} did not pass; no job was started")


@app.local_entrypoint()
def main(step: str = "smoke", smoke: str = "smoke"):
    steps = ("power-design", "smoke", "full", "hf-gen", "length-smoke", "length", "hf-length", "hf-length-run1",
             "power", "measure")
    if step not in steps:
        raise SystemExit(f"step must be one of {steps}")
    W = wrapper()
    words = W.require_approval(HERE)
    print(f"THRESHOLDS.md approved: {words!r}", flush=True)
    if step in W.EST_USD:
        W.cost_guard(step)
    if step == "power-design":
        res = orchestrate.remote("power-design")
        print(json.dumps({k: {n: x["smallest_with_80pct"] for n, x in v["designs"].items()}
                          for k, v in res["power_design"]["pairs"].items()}, indent=1))
    elif step == "smoke":
        shown = HERE / "results" / f"inputs_shown_{smoke}.txt"
        if shown.exists():
            raise SystemExit(f"{shown} exists; use a new --smoke name")
        failed = False
        for r in smoke_job.starmap([(s, smoke) for s in STAGES], return_exceptions=True):
            failed |= isinstance(r, BaseException)
            print(json.dumps(r, indent=1, default=repr))
        print("Fetch the small files, then run the check: rep2_position.py check --step smoke. The exact inputs are "
              "in fetched/gen_smoke/inputs/; the owner reads them and the smoke replies (raw_read.md).")
        if failed:
            raise SystemExit("at least one stage failed; see above")
    elif step == "full":
        require_check("smoke")
        print(json.dumps(orchestrate.remote("full", smoke), indent=1, default=repr))
    elif step in ("hf-gen", "hf-length", "hf-length-run1"):
        batch = {"hf-gen": "gen", "hf-length": "length", "hf-length-run1": "length-run1"}[step]
        dest = HERE / f"hf_receipt_{batch.replace('-', '_')}.json"
        if dest.exists():
            raise SystemExit(f"{dest} exists; the upload of this batch is done")
        if batch != "length-run1":  # run 1's length outputs were checked by run 1 (C0, its SHA256SUMS.txt)
            require_check("full" if batch == "gen" else "length")
        rec = hf_upload.remote(batch)
        dest.write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: rec[k] for k in ("repo", "revision", "verified", "n_files", "n_match", "bytes")}, indent=1))
        if not rec["verified"]:
            raise SystemExit(3)
    elif step in ("length-smoke", "length"):
        require_local(HERE / "hf_receipt_gen.json", "the HF receipt of the generation")
        if step == "length-smoke":
            failed = False
            for r in length_smoke_job.map(STAGES, return_exceptions=True):
                failed |= isinstance(r, BaseException)
                print(json.dumps(r, indent=1, default=repr))
            if failed:
                raise SystemExit("at least one stage failed; see above")
        else:
            print(json.dumps(orchestrate.remote("length"), indent=1, default=repr))
    else:  # power, measure
        for r in ("hf_receipt_gen.json", "hf_receipt_length.json"):
            require_local(HERE / r, "the HF receipts that the input check reads (rules v1.2 line 66)")
        print(json.dumps(orchestrate.remote(step), indent=1, default=repr))
