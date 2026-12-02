"""Modal launcher of the common-frame role test (rules: THRESHOLDS.md here; job: common_frame.py gen, which runs E3's
gen_extract.py unchanged with each stage's model). One A100-80GB container for each stage, in parallel. Outputs:
volume persona-gpu-runs-261112 under common_frame_roles/<family>/{smoke,pilot}/<stage>/ and
common_frame_roles/<family>/full/<stage>/<cell>/.

Guards, before any container starts:
- THRESHOLDS.md must be approved (approved_hashes.json: the owner's words and the rule file's SHA-256).
- Every pinned old file must match (common_frame.check_pins).
- Cost guard: the estimate of this step and of all steps is printed; a launch stops above GPU_CAP_USD.
- pilot and full, in the container: a smoke of the same stage with the same code must exist on the volume.
- full, locally: the precondition gate of the order must have passed, or the owner must have overridden it
  (../261126_inner_loop/state/<order>/precondition.gate.json or precondition.override.json).
In the container: the volume is committed every 300 s and at the end; a finished cell (cfr_manifest.json) is
skipped; a broken cell resumes through E3's own resume code.

  .venv/bin/python -I experiments/q1_emergence/261127_common_frame_roles/common_frame.py estimate   # no Modal call
  .venv/bin/modal run experiments/q1_emergence/261127_common_frame_roles/modal_common_frame.py --step smoke
  .venv/bin/modal run experiments/q1_emergence/261127_common_frame_roles/modal_common_frame.py --step pilot
  .venv/bin/modal run --detach experiments/q1_emergence/261127_common_frame_roles/modal_common_frame.py --step full
  .venv/bin/modal run experiments/q1_emergence/261127_common_frame_roles/modal_common_frame.py --step check     # CPU
  .venv/bin/modal run --detach experiments/q1_emergence/261127_common_frame_roles/modal_common_frame.py --step analyse  # CPU
OLMo-2 (stages sft, dpo, instruct; base is E3): add --family olmo2 (image with transformers 4.47.1, as E3).
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261127_common_frame_roles"
ORDER = {"olmo3": "common_frame_roles_olmo3", "olmo2": "common_frame_roles_olmo2"}
FILES = [f"{E}/261008_base_persona_map/{f}" for f in ("gen_extract.py", "questions_40.json",
                                                      "pilot_examples_final.json", "descriptions_third_person.json",
                                                      "judge2.py")]
FILES += [f"{E}/261118_base_default_axis/{f}" for f in ("base_default_axis.py", "repeat_analysis.py", "repeat_gen.py",
                                                       "THRESHOLDS.md", "THRESHOLDS_repeat.md")]
FILES += [f"{E}/261029_judge_validation/{f}" for f in ("or_judge.py", "sample.py", "RUBRIC.md", "THRESHOLDS.md")]
FILES += [f"{E}/261029_base_role_vs_format/gen_extract.py", f"{E}/261113_own_reply_judge/build_items.py",
          f"{E}/261113_own_reply_judge/THRESHOLDS.md", f"{E}/261118_olmo3_stages/stages_olmo3.json",
          f"{E}/261112_coinflip_stages/stages.json", "refs/assistant-axis/extraction_questions.jsonl",
          f"{THIS}/common_frame.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json"]
GPU = "A100-80GB"
STAGES = ("base", "sft", "dpo", "instruct")
TIMEOUT = {"smoke": 1200, "pilot": 2400, "full": 4 * 3600, "analyse": 2 * 3600}  # hard stop in seconds per container
ENV = {"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
       "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}


def with_files(img):
    for f in FILES:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img.add_local_dir(REPO / "refs/assistant-axis/roles/instructions",
                             f"{ROOT}/refs/assistant-axis/roles/instructions")


TORCH = ("torch==2.13.0+cu129", "https://download.pytorch.org/whl/cu129")
image_olmo3 = with_files(  # the image of ../261120_olmo3_identity (OLMo-3 needs transformers 4.57)
    modal.Image.debian_slim(python_version="3.12").pip_install(TORCH[0], index_url=TORCH[1])
    .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                 "safetensors==0.8.0", "hf-xet==1.7.1").env(ENV))
image_olmo2 = with_files(  # the image of ../261118_base_default_axis/modal_repeat.py (E3's transformers 4.47.1)
    modal.Image.debian_slim(python_version="3.12").pip_install(TORCH[0], index_url=TORCH[1])
    .pip_install("transformers==4.47.1", "tokenizers==0.21.0", "numpy==2.5.2", "huggingface_hub==0.36.2",
                 "safetensors==0.8.0", "hf-xet==1.7.1").env(ENV))
app = modal.App("persona-common-frame-roles-261127")
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
WEIGHTS = {"olmo3": modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2),
           "olmo2": modal.Volume.from_name("persona-olmo2-7b-weights-261112", version=2)}


def wrapper():
    import importlib.util
    import sys
    if "common_frame" in sys.modules:
        return sys.modules["common_frame"]
    spec = importlib.util.spec_from_file_location("common_frame", REPO / THIS / "common_frame.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["common_frame"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 5 minutes. A non-zero
    exit, or a failed commit, raises. (The pattern of ../261120_olmo3_identity/modal_identity_olmo3.py.)"""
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
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ))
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
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:])}; log {log}")
    if errors:
        raise RuntimeError(f"volume commit failed during the run: {errors[:3]}")


def cell_dir(family, step, stage, cell):
    base = Path(f"/out/common_frame_roles/{family}")
    return base / step / stage if step in ("smoke", "pilot") else base / "full" / stage / cell


def require_smoke(family, stage):
    W = wrapper()
    f = cell_dir(family, "smoke", stage, "smoke") / "cfr_manifest.json"
    if not f.exists():
        raise RuntimeError(f"no smoke result for {stage}; run --step smoke first")
    if json.loads(f.read_text())["code"] != W.code_hashes():
        raise RuntimeError(f"{stage}: the smoke ran with other code; run the smoke again")


def job(family, step, stage):
    import sys
    W = wrapper()
    outputs.reload()
    if step != "smoke":
        require_smoke(family, stage)
    done = []
    for cell in W.STEP_CELLS[step]:
        out = cell_dir(family, step, stage, cell)
        out.parent.mkdir(parents=True, exist_ok=True)
        run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/common_frame.py", "gen", "--family", family, "--stage", stage,
                 "--cell", cell, "--out", str(out)], str(out.parent / f"{stage}_{cell}.log"))
        m = json.loads((out / "cfr_manifest.json").read_text())
        done.append(dict(cell=cell, out=str(out), n_rows=m["n_rows"], n_valid=m["n_valid"], ended_by=m["ended_by"],
                         markup_in_reply=m["markup_in_reply"], seconds=m["seconds"]))
    shown = (cell_dir(family, step, stage, "smoke") / "g1_inputs.txt").read_text() if step == "smoke" else None
    return dict(stage=stage, step=step, cells=done, g1_inputs=shown)


def fn_kwargs(family, step):
    return dict(image=image_olmo3 if family == "olmo3" else image_olmo2, gpu=GPU, cpu=8, memory=65536,
                timeout=TIMEOUT[step], retries=0, scaledown_window=10, max_containers=4,
                volumes={"/weights": WEIGHTS[family], "/out": outputs})


@app.function(**fn_kwargs("olmo3", "pilot"))
def short_olmo3(step, stage):
    return job("olmo3", step, stage)


@app.function(**fn_kwargs("olmo3", "full"))
def full_olmo3(step, stage):
    return job("olmo3", step, stage)


@app.function(**fn_kwargs("olmo2", "pilot"))
def short_olmo2(step, stage):
    return job("olmo2", step, stage)


@app.function(**fn_kwargs("olmo2", "full"))
def full_olmo2(step, stage):
    return job("olmo2", step, stage)


@app.function(image=image_olmo3, cpu=8, memory=32768, timeout=TIMEOUT["analyse"], retries=0,
              volumes={"/out": outputs})
def analyse_job(family, base_dir=""):
    import sys
    outputs.reload()
    work = f"/out/common_frame_roles/{family}"
    cmd = [sys.executable, "-I", f"{ROOT}/{THIS}/common_frame.py", "analyse", "--family", family, "--work", work,
           "--out", f"{work}/analysis_raw.json"] + (["--base-dir", base_dir] if base_dir else [])
    run_cmd(cmd, f"{work}/analyse.log")
    return f"{work}/analysis_raw.json"


@app.function(image=image_olmo3, cpu=2, memory=4096, timeout=600, retries=0, volumes={"/out": outputs})
def check_job(family):
    """The gate file of the full generation, from every cell's cfr_manifest.json on the volume."""
    import sys
    outputs.reload()
    work = f"/out/common_frame_roles/{family}"
    run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/common_frame.py", "full-check", "--gen", f"{work}/full",
             "--out", f"{work}/full_check.json"], f"{work}/full_check.log")
    return f"{work}/full_check.json"


def require_precondition(family):
    """The full step starts only after the order's precondition gate passed or the owner overrode it."""
    st = HERE.parent / "261126_inner_loop/state" / ORDER[family]
    gate = st / "precondition.gate.json"
    if (st / "precondition.override.json").exists():
        return "override"
    if gate.exists() and json.loads(gate.read_text()).get("passed"):
        return "passed"
    raise SystemExit(f"the precondition gate of {ORDER[family]} has not passed and has no owner override; "
                     "the full generation does not start")


def cost_guard(W, family, step):
    est = W.estimate(family)
    rate = est["usd_per_gpu_min"]
    if step in est["steps"]:
        s = est["steps"][step]
        print(f"{family} {step}: {s['gpu_min'][0]:.0f} to {s['gpu_min'][1]:.0f} GPU minutes on {GPU} "
              f"(${s['usd'][0]:.2f} to ${s['usd'][1]:.2f} at ${rate:.4f}/min)", flush=True)
    print(f"all generation steps: {est['gpu_min'][0]:.0f} to {est['gpu_min'][1]:.0f} GPU minutes "
          f"(${est['gpu_usd'][0]:.2f} to ${est['gpu_usd'][1]:.2f}); cap ${W.GPU_CAP_USD:.0f}", flush=True)
    if est["gpu_usd"][1] > W.GPU_CAP_USD:
        raise SystemExit("the generation estimate is above the cap; no job was started")


@app.local_entrypoint()
def main(step: str = "smoke", family: str = "olmo3", stages: str = "", base_dir: str = ""):
    if step not in ("smoke", "pilot", "full", "check", "analyse") or family not in ORDER:
        raise SystemExit("step: smoke, pilot, full, check or analyse; family: olmo3 or olmo2")
    W = wrapper()
    W.require_approval()
    W.check_pins()
    if step == "check":
        print("full check written to", check_job.remote(family))
        return
    if step == "analyse":
        print("analysis written to", analyse_job.remote(family, base_dir))
        return
    cost_guard(W, family, step)
    if step == "full":
        print("precondition:", require_precondition(family), flush=True)
    stage_list = stages.split(",") if stages else list(W.FAMILIES[family]["generate"])
    if not set(stage_list) <= set(W.FAMILIES[family]["generate"]):
        raise SystemExit(f"{family} generates only {W.FAMILIES[family]['generate']}")
    fn = {("olmo3", True): full_olmo3, ("olmo3", False): short_olmo3,
          ("olmo2", True): full_olmo2, ("olmo2", False): short_olmo2}[(family, step == "full")]
    failed, shown = False, []
    for r in fn.starmap([(step, s) for s in stage_list], return_exceptions=True):
        failed |= isinstance(r, BaseException)
        if isinstance(r, dict) and r.get("g1_inputs"):
            shown.append(f"########## {r['stage']}\n" + r.pop("g1_inputs"))
        print(json.dumps(r, indent=1, default=repr))
    if shown:
        dest = HERE / "runs" / family / f"g1_inputs_{step}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(shown))
        print(f"G1: the exact inputs are in {dest}; read them before the next step")
    if failed:
        raise SystemExit("at least one stage failed; see above")
