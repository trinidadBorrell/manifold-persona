"""OLMo-3 Position: the OLMo-2 own-reply analysis (../261112_stage_own_replies/analysis_v12.py, rules THRESHOLDS.md
v1.2) and the OLMo-2 length control (../261113_reply_length_control/length_control.py) on the OLMo-3 7B stage runs
(../261118_olmo3_stages). The OLMo-2 files are loaded unchanged (pinned by SHA-256); this file sets only the model
pins, the run paths and the input check.

native: the main grid as it is (the default's wording 0 carries the system prompt that OLMo-3's template adds).
bare (report only): the main grid's 20 roles with the bare default (no system block; wording 0, 200 replies),
through the same statistics function, the native prep's reference profile and the native prep's draws.

  python -I olmo3_position.py length --stage sft --variant main --root /out [--limit 64]   # GPU
  python -I olmo3_position.py prep|power|measure ...                                       # via modal_position.py
  python -I olmo3_position.py bare --root /out                                             # CPU, after measure
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
REPO = HERE.parents[2]
STAGES_JSON = Q / "261118_olmo3_stages/stages_olmo3.json"
HF_RECEIPT = Q / "261118_olmo3_stages/hf_receipt_261119.json"
OLD_CODE = {  # the hashes that the OLMo-2 runs recorded (analysis_v12b prep.json, length-control manifests)
    Q / "261112_stage_own_replies/analysis_v12.py": "8b7865e3fd213f2dbf84f3984a1586a803e9748ab4960f7a3bfad8da23c84fb5",
    Q / "261113_reply_length_control/length_control.py": "1107661644e086278d331030e61040c0a11303ca6169606d0c8afd146e1c32eb",
    Q / "261112_free_checks/check_role_count.py": "28f2ac857a1a3ce0fff79c13e7ee41263c4cde8ee3713680fb6bbf3145b89590",
    Q / "261112_free_checks/check3_lu_scale.py": "9ed05d3163515acf882092b4bd6f9c4430a166b43cece7f4261d40f418b6d85f",
    Q / "261029_instruct_persona_map/analysis.py": "11b49e631c16d54da25c77b6efc361035c2939857909f2f078bd5d882c373404",
    Q / "261029_fixed_text_read_through/maps.py": "718f4113ff98d737a8f192ed4ee18cabe09c5d22f35df758254ad55544cc8c09",
    Q / "261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py":
        "caa1c29f7c14dd1be050ddb8f2dd0a8e57b696b65aa30906fb05bb07a212b7f5",
}
RUN = "olmo3_stages/{stage}_{variant}_full"
OUT = "olmo3_position"
LENGTH = OUT + "/length/{variant}/{stage}"
ANALYSIS = OUT + "/analysis"
STAGES = ("sft", "dpo", "instruct")
VARIANTS = ("main", "bare")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_old_code():
    bad = [str(p) for p, h in OLD_CODE.items() if h and sha256(p) != h]
    if bad:
        raise SystemExit(f"the pinned OLMo-2 code changed: {bad}")


def entries():
    return {e["stage"]: e for e in json.loads(STAGES_JSON.read_text())["7b"]}


def receipt_sums():
    """SHA-256 of each OLMo-3 run's SHA256SUMS.txt, from the verified HF receipt: {volume dir: sha256}."""
    out = {}
    for f in json.loads(HF_RECEIPT.read_text())["files"]:
        if f["source"].endswith("/SHA256SUMS.txt") and f["match"]:
            out[str(Path(f["source"]).parent)] = f["sha256"]
    return out


def check_dir(d, names, pinned=None):
    """Every named file against the folder's SHA256SUMS.txt; that file against a pinned hash when given."""
    d = Path(d)
    if pinned is not None and sha256(d / "SHA256SUMS.txt") != pinned:
        raise RuntimeError(f"{d}/SHA256SUMS.txt differs from the HF receipt")
    sums = dict(reversed(line.split("  ", 1)) for line in (d / "SHA256SUMS.txt").read_text().splitlines())
    got = {}
    for n in names:
        h = sha256(d / n)
        if h != sums.get(n):
            raise RuntimeError(f"{d}/{n} differs from its SHA256SUMS.txt")
        got[str(d / n)] = h
    return got


# ---------- length control ----------

def length_module():
    check_old_code()
    LC = load("length_control", Q / "261113_reply_length_control/length_control.py")
    LC.STAGES = entries()

    def load_model(entry, device):
        """OLMo-2's load_model without its OLMo-2 chat-template pin: tokenizer.json SHA-256 and the commit stay
        checked. The stored replies are re-read as stored ids, so the template is not used; C0 checks the states."""
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        repo, rev = entry["repo"], entry["revision"]
        if sha256(hf_hub_download(repo, "tokenizer.json", revision=rev)) != entry["tokenizer_json_sha256"]:
            raise SystemExit("tokenizer.json differs from stages_olmo3.json")
        tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").to(device).eval()
        if getattr(model.config, "_commit_hash", None) != rev:
            raise SystemExit("loaded commit differs from the pinned revision")
        return model, tok

    LC.load_model = load_model
    return LC


def cmd_length(a):
    LC = length_module()
    run = Path(a.root) / RUN.format(stage=a.stage, variant=a.variant)
    pin = receipt_sums().get("/out/" + RUN.format(stage=a.stage, variant=a.variant))
    if pin is None:
        raise SystemExit(f"no HF receipt hash for {run}")
    check_dir(run, ["rows.jsonl", "manifest.json"], pin)  # the states file is checked inside cmd_extract
    out = Path(a.root) / LENGTH.format(variant=a.variant, stage=a.stage)
    if a.limit:
        out = out.parent / f"{a.stage}_smoke"
    ns = argparse.Namespace(stage=a.stage, run=str(run), out=str(out), device=a.device, batch_size=a.batch_size,
                            limit=a.limit)
    LC.cmd_extract(ns)
    (out / "wrapper.json").write_text(json.dumps(dict(wrapper_sha256=sha256(Path(__file__)), run_sums_pin=pin,
                                                      old_code={p.name: sha256(p) for p in OLD_CODE}), indent=1))


# ---------- the own-reply analysis ----------

def analysis_module(root):
    check_old_code()
    A = load("analysis_v12", Q / "261112_stage_own_replies/analysis_v12.py")
    A.RUN_DIRS = {s: RUN.format(stage=s, variant="main") for s in STAGES}
    A.lc_dir = lambda r, s: Path(r) / LENGTH.format(variant="main", stage=s)
    A.CODE = dict(A.CODE, olmo3_position_py=Path(__file__).resolve(), stages_olmo3_json=STAGES_JSON,
                  hf_receipt_261119_json=HF_RECEIPT)
    pins = receipt_sums()

    def check_inputs(r, receipts=None, volume_root="/out"):
        """Each OLMo-3 run against its SHA256SUMS.txt (pinned by the HF receipt); each length-control output
        against its own SHA256SUMS.txt."""
        got = {}
        for s in STAGES:
            d = A.run_dir(r, s)
            got.update(check_dir(d, ["rows.jsonl", "reply_mean_acts.npy", "manifest.json"],
                                 pins["/out/" + A.RUN_DIRS[s]]))
            got.update(check_dir(A.lc_dir(r, s), ["first16_acts.npy", "keys.json", "support.json", "manifest.json"]))
        return got

    A.check_inputs = check_inputs
    return A


def bare_rows(root, stage):
    d = Path(root) / RUN.format(stage=stage, variant="bare")
    pin = receipt_sums()["/out/" + RUN.format(stage=stage, variant="bare")]
    check_dir(d, ["rows.jsonl", "reply_mean_acts.npy", "manifest.json"], pin)
    lc = Path(root) / LENGTH.format(variant="bare", stage=stage)
    check_dir(lc, ["first16_acts.npy", "keys.json", "manifest.json"])
    rows = [json.loads(l) for l in open(d / "rows.jsonl")]
    if {r["role"] for r in rows} != {"default"} or {r["wording"] for r in rows} != {0}:
        raise RuntimeError(f"{d}: the bare run must hold the default's wording 0 only")
    return d, lc, rows


def cmd_bare(a):
    """Report only: the native statistics with the default cloud replaced by the bare default."""
    t0 = time.time()
    A = analysis_module(a.root)
    out = Path(a.root) / ANALYSIS
    prep = A.read_prep(out, ("valid.npy", "meta.json", "reference_profile.npy", "draws.npz", "mask_first16.npy"))
    meta = json.loads((out / "meta.json").read_text())
    valid_all = np.load(out / "valid.npy")
    m16 = np.load(out / "mask_first16.npy")
    ref = np.load(out / "reference_profile.npy")
    draws = dict(np.load(out / "draws.npz"))
    role = np.array([r["role"] != A.CR.DEFAULT for r in meta])
    res = dict(note="report only; bare default (no system block, wording 0, 200 replies) with the native roles",
               native_fingerprint=prep["fingerprint"], code=A.code_hashes(), stages={})
    for s in STAGES:
        d, lc, brows = bare_rows(a.root, s)
        bvalid = np.array([bool(r["valid"]) for r in brows])
        bmeta = [{k: r[k] for k in ("role", "format", "wording", "question", "replicate")} for r in brows]
        res["stages"][s] = {}
        for view in ("full", "first16"):
            Xm = A.load_features(a.root, out, s, view, f"s{A.STATE}")
            if view == "full":
                Xb = np.load(d / "reply_mean_acts.npy", mmap_mode="r")[:, A.STATE, :].astype(np.float64)
                bmask = bvalid
                mmask = valid_all[A.STAGES.index(s)]
            else:
                man = json.loads((lc / "manifest.json").read_text())
                B = np.load(lc / "first16_acts.npy", mmap_mode="r")
                Xb = np.asarray(B[:, man["states"].index(A.STATE), :], np.float64)
                bmask = bvalid & np.isfinite(Xb).all(1)
                mmask = valid_all[A.STAGES.index(s)] & m16
            X = np.concatenate([Xm[role], np.nan_to_num(Xb)])
            M = [m for m, k in zip(meta, role) if k] + bmeta
            mask = np.concatenate([mmask[role], bmask])
            rec, arr = A.source_stats(X, M, mask, ref, draws, map_check=False)
            p = rec["point"]
            res["stages"][s][view] = dict(
                n_default_rows=int(bmask.sum()), position=dict(point=p["position"], ci95=A.interval(arr["position"], 95.0)),
                spread=dict(point=p["spread"], ci95=A.interval(arr["spread"], 95.0)), lu=rec["lu"],
                profile_corr=rec["profile_corr"], dropped_share=rec["dropped_share"])
            print(s, view, "lu scaled position", round(rec["lu"]["scaled_position"], 4), flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    A.write_json(out / "bare_report.json", res)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("length")
    s.add_argument("--stage", required=True, choices=STAGES)
    s.add_argument("--variant", required=True, choices=VARIANTS)
    s.add_argument("--root", default="/out")
    s.add_argument("--device", default="cuda")
    s.add_argument("--batch_size", type=int, default=32)
    s.add_argument("--limit", type=int, default=0)
    b = sub.add_parser("bare")
    b.add_argument("--root", default="/out")
    a = ap.parse_args()
    {"length": cmd_length, "bare": cmd_bare}[a.cmd](a)


if __name__ == "__main__":
    main()
