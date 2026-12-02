"""Modal CPU launcher for Wave 1 Tasks A3 + A1-Geometry (OLMo-2 and OLMo-3).

NO GPU. Uses cpu=4, memory=16384 only.
Read-only on ALL existing volume directories; writes temporary backup ONLY under /out/wave1_a3_261203/.
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOCAL = modal.is_local()
REPO = HERE.parents[3] if LOCAL else Path("/root/mp")
E = "experiments/q1_emergence"
OUTSIDE = Path.home() / "persona-manifolds/judge_validation_261029"
VOL_OUT_DIR = "/out/wave1_a3_261203"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy==1.26.4", "scipy==1.13.1")
    .env({"PYTHONUNBUFFERED": "1"})
)
if LOCAL:
    image = image.add_local_file(HERE / "a3_analysis.py", "/root/a3_analysis.py")
    for m in ("olmo2", "olmo3"):
        pm = OUTSIDE / f"{m}_inrole_passmask.json"
        if not pm.exists():
            raise FileNotFoundError(f"Missing passmask: {pm}")
        image = image.add_local_file(pm, f"/root/passmask/{m}_inrole_passmask.json")

app = modal.App("wave1-a3-position-spread-261203", image=image)
vol = modal.Volume.from_name("persona-gpu-runs-261112", version=2)


def load_gate_r1_targets(repo_root: Path):
    """Read exact stored values (read-only) for Gate R1 (< 1e-6) verification."""
    q = repo_root / E
    targets = {}
    v12_paths = {
        "olmo2": q / "261112_stage_own_replies/results/analysis_v12b/results_v12.json",
        "olmo3": q / "261120_olmo3_position/results/results_v12.json",
    }
    for m in ("olmo2", "olmo3"):
        t = {"all_20": {}, "in_kept": {}}
        src = json.loads(v12_paths[m].read_text())["report_only"]["sources"]
        for st in ("sft", "dpo", "instruct"):
            t["all_20"][st] = {}
            for L in (9, 17, 23):
                s = src[f"{st}_full_s{L}"]
                t["all_20"][st][str(L)] = {
                    "lu_scaled_position": float(s["lu"]["scaled_position"]),
                    "lu_dist": float(s["lu"]["distance_to_nearer_end"]),
                    "pc1_share": float(s["pc1_share"]),
                    "profile_corr": float(s["profile_corr"]),
                    "spread_log_ratio": float(s["spread"]["point"]),
                }
        ir_path = q / f"261127_position_in_role/results/{m}/full/results.json"
        ir = json.loads(ir_path.read_text())["views"]
        for st in ("sft", "dpo", "instruct"):
            t["in_kept"][st] = {}
            for L in (9, 17, 23):
                vd = ir[f"full_s{L}"]
                s = vd["report_only_sources"][f"{st}_in"]
                t["in_kept"][st][str(L)] = {
                    "lu_scaled_position": float(s["lu"]["scaled_position"]),
                    "lu_dist": float(s["lu"]["distance_to_nearer_end"]),
                    "spread_log_ratio": float(s["spread"]),
                }
        targets[m] = t
    return targets


@app.function(cpu=4, memory=16384, timeout=3600, retries=0, volumes={"/out": vol})
def run_one_model(model: str, targets: dict):
    import sys
    sys.path.insert(0, "/root")
    import a3_analysis

    vol.reload()
    res = a3_analysis.run_model_analysis(
        model=model,
        root="/out",
        passmask_path=f"/root/passmask/{model}_inrole_passmask.json",
        targets=targets,
    )
    out_dir = Path(VOL_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{model}.tmp.json"
    final = out_dir / f"{model}.json"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(final)
    vol.commit()
    return res


@app.local_entrypoint()
def main(models: str = "olmo2,olmo3"):
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    targets = load_gate_r1_targets(REPO)
    handles = [(m, run_one_model.spawn(m, targets[m])) for m in model_list]
    combined = {"models": {}}
    for m, h in handles:
        print(f"Waiting for {m} ...", flush=True)
        res = h.get()
        combined["models"][m] = res
        print(f"Received {m}: Gate R1 all_passed={res['gate_r1']['all_passed']} ({res['gate_r1']['n_checks']} checks), {res['seconds']}s", flush=True)
    out_path = HERE / "results.json"
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(combined, indent=1))
    tmp.replace(out_path)
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
