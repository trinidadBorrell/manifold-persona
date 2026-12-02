"""Modal launcher of the OLMo-3 Identity generation (rules: THRESHOLDS.md here; job: olmo3_identity.py gen, which runs
the OLMo-2 iq_gen.py with the OLMo-3 settings). One A100-80GB container for each stage, in parallel. Weights: volume
persona-olmo3-7b-weights-261118 (HF_HOME=/weights/hf). Outputs: volume persona-gpu-runs-261112 under
olmo3_identity/<mode>_<run>/<stage>/.

Guards, before any container starts:
- THRESHOLDS.md must be approved (approved_hashes.json, field "approved").
- Cost guard: the rows and GPU minutes of this step and of all generation steps are printed; a launch stops if the
  high estimate of all generation is above GEN_CAP_USD.
- gen: a pilot verdict under the cap must exist locally (check G2, iq_judge.require_pilot).
- gen, in the container: a smoke of the same stage, code and rule files must exist on the volume.

  .venv/bin/python -I experiments/q1_emergence/261120_olmo3_identity/olmo3_identity.py estimate     # no Modal call
  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_identity/modal_identity_olmo3.py --step smoke
  .venv/bin/modal run experiments/q1_emergence/261120_olmo3_identity/modal_identity_olmo3.py --step pilot
  .venv/bin/modal run --detach experiments/q1_emergence/261120_olmo3_identity/modal_identity_olmo3.py --step gen --run-name A
  .venv/bin/modal run --detach experiments/q1_emergence/261120_olmo3_identity/modal_identity_olmo3.py --step gen --run-name B
Fetch a finished step into the work folder (default: runs/ in this folder):
  .venv/bin/modal volume get persona-gpu-runs-261112 olmo3_identity/smoke_A <work>/gen/
  .venv/bin/modal volume get persona-gpu-runs-261112 olmo3_identity/pilot_A <work>/gen/
  .venv/bin/modal volume get persona-gpu-runs-261112 olmo3_identity/full_A <work>/gen/
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2] if modal.is_local() else Path("/root/mp")
ROOT = "/root/mp"
E = "experiments/q1_emergence"
THIS = f"{E}/261120_olmo3_identity"
OLD = f".claude/worktrees/privileged-axis-training-stage-693565/{E}/261113_identity_questions"
OLD_FILES = ["iq_common.py", "iq_items.py", "iq_gen.py", "iq_judge.py", "iq_judge_prompt.py", "iq_analysis.py",
             "iq_labels.py", "check2_ai_position.py", "controls_g6.json", "descriptions_third_person_b.json",
             "judge_prompt_rendered.txt", "approved_hashes.json", "THRESHOLDS.md", "QUESTIONS.md", "ROLES_B.md",
             "JUDGE_PROMPT.md"]
FILES = ([f"{OLD}/{f}" for f in OLD_FILES]
         + ["src/manifold_persona/rows.py", f"{E}/261008_base_persona_map/gen_extract.py",
            f"{E}/261008_base_persona_map/descriptions_third_person.json", f"{E}/261029_judge_validation/or_judge.py",
            f"{E}/261118_olmo3_stages/stages_olmo3.json",
            f"{THIS}/olmo3_identity.py", f"{THIS}/THRESHOLDS.md", f"{THIS}/approved_hashes.json"])
GPU = "A100-80GB"
STAGES = ("base", "sft", "dpo", "instruct")
TIMEOUT = {"smoke": 1200, "pilot": 1200, "full": 3600}  # hard stop in seconds for one stage
MODES = {"smoke": "smoke", "pilot": "pilot", "gen": "full"}


def with_files(img):
    for f in FILES:
        img = img.add_local_file(REPO / f, f"{ROOT}/{f}")
    return img.add_local_dir(REPO / "refs/assistant-axis/roles/instructions", f"{ROOT}/refs/assistant-axis/roles/instructions")


image = with_files(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.13.0+cu129", index_url="https://download.pytorch.org/whl/cu129")
    .pip_install("transformers==4.57.1", "tokenizers==0.22.1", "numpy==2.5.2", "huggingface_hub==0.36.2",
                 "safetensors==0.8.0", "hf-xet==1.7.1")
    .env({"HF_HOME": "/weights/hf", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
          "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}))
app = modal.App("persona-olmo3-identity-261120", image=image)
weights = modal.Volume.from_name("persona-olmo3-7b-weights-261118", version=2)
outputs = modal.Volume.from_name("persona-gpu-runs-261112", version=2)
VOL = {"/weights": weights, "/out": outputs}


def wrapper():
    import importlib.util
    import sys
    if "olmo3_identity" in sys.modules:
        return sys.modules["olmo3_identity"]
    spec = importlib.util.spec_from_file_location("olmo3_identity", REPO / THIS / "olmo3_identity.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["olmo3_identity"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_cmd(cmd, log):
    """Stream a child process to the Modal log and a file; commit the outputs volume every 5 minutes. A non-zero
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
        raise RuntimeError(f"exit {code}: {' '.join(cmd[2:])}; log {log}")
    if errors:
        raise RuntimeError(f"volume commit failed during the run: {errors[:3]}")


def out_dir(mode, run, stage):
    return Path(f"/out/olmo3_identity/{mode}_{run}/{stage}")


def require_smoke(stage):
    """The full step needs a finished smoke of the same stage (run A), made with the same code and rule files."""
    W = wrapper()
    f = out_dir("smoke", "A", stage) / "manifest.json"
    if not f.exists():
        raise RuntimeError(f"no smoke result for {stage}; run --step smoke first")
    m = json.loads(f.read_text())
    if m["code"] != W.code_hashes() or m["frozen"] != W.frozen_hashes() or not m["g1"]["passed"]:
        raise RuntimeError(f"{stage}: the smoke ran with other code or files; run the smoke again")


def job(stage, mode, run):
    import sys
    outputs.reload()
    if mode == "full":
        require_smoke(stage)
    out = out_dir(mode, run, stage)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, "-I", f"{ROOT}/{THIS}/olmo3_identity.py", "gen", "--stage", stage, "--run", run,
             "--mode", mode, "--out", str(out)], str(out.parent / f"{stage}.log"))
    m = json.loads((out / "manifest.json").read_text())
    shown = (out / "g1_inputs.txt").read_text() if mode != "full" else None
    return dict(stage=stage, mode=mode, run=run, out=str(out), n_rows=m["n_rows"], n_invalid=m["n_invalid"],
                seconds=m["seconds"], g1=m["g1"], stop_reasons=m["stop_reasons"], g1_inputs=shown)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["smoke"], retries=0, scaledown_window=10,
              max_containers=4, volumes=VOL)
def short_job(stage, mode, run):
    return job(stage, mode, run)


@app.function(gpu=GPU, cpu=8, memory=65536, timeout=TIMEOUT["full"], retries=0, scaledown_window=10,
              max_containers=4, volumes=VOL)
def full_job(stage, mode, run):
    return job(stage, mode, run)


def cost_guard(mode, run, stage_list):
    """Print the estimate of this step and of all generation; stop above the guard."""
    W = wrapper()
    n, (lo, hi) = W.estimate(mode, run, stage_list)
    worst = len(stage_list) * TIMEOUT[mode] / 60
    rate = W.USD_PER_GPU_MIN
    print(f"{mode} run {run}: rows {n} = {sum(n.values())}; estimate {lo:.0f} to {hi:.0f} GPU minutes on {GPU} "
          f"(${lo * rate:.2f} to ${hi * rate:.2f} at ${rate}/min); hard stop {worst:.0f} GPU minutes "
          f"(${worst * rate:.2f})", flush=True)
    _, all_lo, all_hi = W.estimate_all()
    print(f"all generation (smoke, pilot, full A, full B): {all_lo:.0f} to {all_hi:.0f} GPU minutes "
          f"(${all_lo * rate:.2f} to ${all_hi * rate:.2f}); guard ${W.GEN_CAP_USD:.0f}", flush=True)
    if all_hi * rate > W.GEN_CAP_USD:
        raise SystemExit("the generation estimate is above the guard; no job was started")


@app.local_entrypoint()
def main(step: str = "smoke", run_name: str = "A", stages: str = "base,sft,dpo,instruct", work: str = ""):
    if step not in MODES or run_name not in ("A", "B") or (step != "gen" and run_name != "A"):
        raise SystemExit("step must be smoke, pilot or gen; run-name A or B; smoke and pilot use run A")
    stage_list = stages.split(",")
    if not set(stage_list) <= set(STAGES):
        raise SystemExit(f"stages must be from {STAGES}")
    W = wrapper()
    W.require_approval()
    mode = MODES[step]
    cost_guard(mode, run_name, stage_list)
    if step == "gen":  # G2: the full run starts only with a pilot verdict under the cap
        v = W.judge_module().require_pilot(work or W.WORK)
        print(f"pilot verdict: projected ${v['projected_usd']:.2f}, cap ${v['cap_usd']:.0f}", flush=True)
    fn, failed = (full_job if mode == "full" else short_job), False
    shown = []
    for r in fn.starmap([(s, mode, run_name) for s in stage_list], return_exceptions=True):
        failed |= isinstance(r, BaseException)
        if isinstance(r, dict) and r.get("g1_inputs"):
            shown.append(r.pop("g1_inputs"))
        print(json.dumps(r, indent=1, default=repr))
    if shown:
        dest = HERE / "runs" / f"g1_inputs_{mode}_{run_name}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("".join(shown))
        print(f"G1: the exact inputs are in {dest}; read them before the next step")
    if failed:
        raise SystemExit("at least one stage failed; see above")
