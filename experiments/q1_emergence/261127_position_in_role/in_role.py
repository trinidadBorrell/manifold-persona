"""Position on replies that stay in role (the judge filter), OLMo-2 and OLMo-3 7B. Rules: THRESHOLDS.md here (DRAFT).

The OLMo-2 part applies the owner-approved rules v1.0 of ../261113_own_reply_judge/THRESHOLDS.md unchanged. The
OLMo-3 part applies the same rules to ../261118_olmo3_stages; its judge check is a three-judge agreement gate
(owner, 27/11/2026: "you can use judges no need for me to blind label").

This file adds no statistic. It loads the old code unchanged (pinned by SHA-256) and only sets paths and masks:
  item builder and checks   ../261113_own_reply_judge/build_items.py, score_s0.py (agreement, gate)
  judge runner and rubric   ../261029_judge_validation/or_judge.py, sample.py, RUBRIC.md
  position statistic        ../261112_stage_own_replies/analysis_v12.py `source_stats` (Lu 0-1 scale inside)
  OLMo-3 paths              ../261120_olmo3_position/olmo3_position.py `analysis_module`

  python -I in_role.py free    --model olmo2 --out STATE/free.json      # CPU, no network: pins, power, control
  python -I in_role.py fetch   --model olmo2                            # network: Modal volume and HF reads
  python -I in_role.py recheck --model olmo2 --out STATE/recheck.json   # J1-J3 again from the stored answers
  python -I in_role.py items   --model olmo3 --set agree|wrong|pop_sft|pop_dpo|pop_instruct
  python -I in_role.py judge   --model olmo3 --set agree --action prep|smoke|submit|poll|retry
  python -I in_role.py agree   --model olmo3 --out STATE/agree.json     # agreement gate, J2, J3, read page
  python -I in_role.py rates   --model olmo3 --out STATE/rates.json     # measure 1, pass mask, J3, J5
  python -I in_role.py read    --model olmo3 --out STATE/label_read.json   # 10 judge answers per stage
The in-role position (measure 2) runs on Modal CPU through modal_in_role.py, which calls source_job and combine.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # loading old code must not write cache files into the old folders
HERE = Path(__file__).resolve().parent
Q = HERE.parent
REPO = HERE.parents[2]
OUTSIDE = Path("/Users/brendon/persona-manifolds/judge_validation_261029")  # rules v1.0 line 21: outside the repo
DATA = HERE / "data"            # gitignored (`data/`)
RESULTS = HERE / "results"
SAMPLES = HERE / "samples"
VOLUME = "persona-gpu-runs-261112"
HF_REPO = "brend0nc/manifold-persona-experiment-artifacts"

TERRA, ARGON, SONNET = "openai/gpt-6.1-terra", "google/gemini-4-argon", "anthropic/claude-sonnet-5.5"
THREE = (TERRA, ARGON, SONNET)  # Sonnet: the third judge of the OLMo-2 Identity record (third_judge_comparison.json)
SEED = 2026111322               # build_items.SEED (rules v1.0, NOTE line 132)
N_BOOT = 4000                   # rules v1.0 line 47
CONF = 95.0                     # rules v1.0 line 47 (measure 1); measure 2: proposal, THRESHOLDS "Numbers to set"
MIN_PASS, MIN_Q, MIN_KEPT = 100, 30, 10   # rules v1.0 line 61
AGREE_PER_ROLE = 5              # proposal: 100 role replies per stage for the three-judge check
READ_N = 10                     # rules v1.0 line 29: 10 judge answers per stage
MAX_WRONG, MAX_INVALID, MIN_PRECISION = 0.10, 0.05, 0.85  # J2, J3, J1 (rules v1.0 lines 38-40)
MIN_AGREE = 0.80                # proposal (THRESHOLDS "Numbers the owner must set")
P_GRID = (0.02, 0.04, 0.06, 0.08, 0.10, 0.15)  # planted D for the measure-2 power (proposal)

E = "experiments/q1_emergence"
PINS = {  # every old file this experiment reads or loads; a changed file stops every command
    f"{E}/261113_own_reply_judge/THRESHOLDS.md": "7400f658032d30d84cc6403cdb46dd13021c34c600a3be5425a875697facfa29",
    f"{E}/261113_own_reply_judge/build_items.py": "1c7f453095ba9516eaa7e43c3fe9c3188dd88bcc9d34ac7dc0b2b93b4f72e352",
    f"{E}/261113_own_reply_judge/score_s0.py": "5b4f84ad28b9dda755ca9a1fa87cd0ba6a3d73025fc2326d9d59027b8afc708e",
    f"{E}/261113_own_reply_judge/results/s0_check.json": "29377797f76ba2d44458887c7c4ba373493078f8caa9a33f62004281dda4954f",
    f"{E}/261113_own_reply_judge/samples/ownjudge_s0_manifest.json":
        "bc2067fed9d6577531751f0c9fdc79fe58d34473f099b1b3ad3988ad2e30811f",
    f"{E}/261112_free_checks/check_default_readers.py": "9137e14a0101fbcd06b39345e1befce1b10c62f5281131ea7966dfbdf76414e2",
    f"{E}/261029_judge_validation/or_judge.py": "96e32c07d38e469e96600421c83c79409633538c2b64b044f7190df1873da888",
    f"{E}/261029_judge_validation/RUBRIC.md": "42d82e2dbd862d7b067f3264ae004de07118d9cf2425e4656d0e5f4e139508e7",
    f"{E}/261029_judge_validation/sample.py": "a47d22dcb8796bddcd3339e09d0c732979a93fe6c9cba1abdbfb792aede36f71",
    f"{E}/261029_judge_validation/results/pop_poda_judge_rates.json": "2083f98366e81743225d9494a2056b213dfde87f2009a5628c9344dd1a147708",
    f"{E}/261008_base_persona_map/judge2.py": "c22be54b245f403749a0e4252a8af2536b76406532e1c915871f673073119e50",
    f"{E}/261029_base_role_vs_format/gen_extract.py": "5e2e879ffafdd13c4744d4d21075dafdf690d780f798d8a0a92c920d3d6ad396",
    f"{E}/261112_stage_own_replies/THRESHOLDS.md": "f33d9b1d014d1185af5fd52b5e7f53648986c8d205e492e198a0710d13e07822",
    f"{E}/261112_stage_own_replies/analysis_v12.py": "8b7865e3fd213f2dbf84f3984a1586a803e9748ab4960f7a3bfad8da23c84fb5",
    f"{E}/261112_free_checks/check_role_count.py": "28f2ac857a1a3ce0fff79c13e7ee41263c4cde8ee3713680fb6bbf3145b89590",
    f"{E}/261112_free_checks/check3_lu_scale.py": "9ed05d3163515acf882092b4bd6f9c4430a166b43cece7f4261d40f418b6d85f",
    f"{E}/261029_instruct_persona_map/analysis.py": "11b49e631c16d54da25c77b6efc361035c2939857909f2f078bd5d882c373404",
    f"{E}/261029_fixed_text_read_through/maps.py": "718f4113ff98d737a8f192ed4ee18cabe09c5d22f35df758254ad55544cc8c09",
    f"{E}/261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py":
        "caa1c29f7c14dd1be050ddb8f2dd0a8e57b696b65aa30906fb05bb07a212b7f5",
    f"{E}/261112_stage_own_replies/results/analysis_v12b/results_v12.json":
        "fe55d4ff5398c2e4fdef951056725739fae0714ab2acd12d3d44036aef57492f",
    f"{E}/261112_modal_gpu/hf_receipt_261113_full.json": "c71113c6c6c2eb17bf0784dabbafc84dd01c8d1d63acaa8794f9b34dbd318635",
    f"{E}/261029_instruct_persona_map/run_full/SHA256SUMS.txt":
        "b079b00d16228f79be18f73c138dfe1e42ccc050b62759f9db3b91015b814db3",
    f"{E}/261120_olmo3_position/olmo3_position.py": "8f0d7a864e151c4647af47462ee0aaddee2d0abd7a1dc256ff92d0840ed4c5ea",
    f"{E}/261120_olmo3_position/results/results_v12.json": "c49c0e3022fad20ae4e6763344e4fd7f4002f5b9684af992a333cb7de385cc2f",
    f"{E}/261118_olmo3_stages/hf_receipt_261119.json": "a23668aef239f2a54e842a9163d83663669b74051d6dee99cb5188b6c0dacca2",
    f"{E}/261118_olmo3_stages/stages_olmo3.json": "8f6f217f67a626ea839e5533e121e6044b6eb49bfdb3ca8d75163964a466a10d",
}

MODELS = {
    "olmo2": dict(
        judged=("sft", "dpo"), stages=("sft", "dpo", "instruct"), set_prefix="ownjudge", src_prefix="own",
        rows={"sft": "own_replies/sft_full/rows.jsonl", "dpo": "own_replies/dpo_full/rows.jsonl"},
        rows_sha={"sft": "e5b45859739431371f78f159cf20d6e5b58d67d3672dde6c889891391d594aa5",
                  "dpo": "1254e5c15249d10410a741cab013992116268fbee36c976f5499f4d2ee35cf76"},
        prep="/out/analysis_v12b", results=f"{E}/261112_stage_own_replies/results/analysis_v12b/results_v12.json",
        # the owner's 20 read keys of 13/11 (pod A raw_read keys); not drawn again for the three-judge sample
        seen=f"{E}/261112_stage_own_replies/full_copies/sft"),
    "olmo3": dict(
        judged=("sft", "dpo", "instruct"), stages=("sft", "dpo", "instruct"), set_prefix="olmo3judge",
        src_prefix="olmo3", rows={s: f"olmo3_stages/{s}_main_full/rows.jsonl" for s in ("sft", "dpo", "instruct")},
        rows_sha={"sft": "e2093e3c88b58acfd42f95f6f2b67f190882e907ccfb251ed2d0feeea5742fc7",
                  "dpo": "3ea0550877e1d253f6dedef7d7726407cde58a74c12fc0009770ca2f755339f9",
                  "instruct": "24c38a1a9e2c005a0126d8240d2ae9f3940da48ccb3da8e93fec46ca21c4f83f"},
        prep="/out/olmo3_position/analysis", results=f"{E}/261120_olmo3_position/results/results_v12.json",
        seen=None),
}
# HF copies (vault: Weeks/2026-W46.md item 19; 261029_judge_validation/NOTE.md line 245)
HF_S0 = dict(revision="9597f484dcfe4c9db12a7eb51bd62b6315104778", prefix=f"{E}/261113_own_reply_judge/",
             receipt_on_volume="hf_receipt_261114_261113_own_reply_judge.json",
             need=["ownjudge_s0_items.jsonl", "ownjudge_s0_key.json", "ownjudge_s0_owner_labels.json",
                   "ownjudge_s0_judges/manifest.json", "ownjudge_s0_judges/openai__gpt-6.1-terra/results.json"],
             optional=["ownjudge_s0_judges/openai__gpt-6.1-terra/retries.json", "ownreply261113_items.jsonl",
                       "ownreply261113_owner_labels.json", "ownjudge_s0_judge_read.md"])
# On HF the pod A files sit in terra_labels_261030/pop_poda/ as key.json, judge_labels.json and manifest.json (listed
# 27/11 at a74610f8); they are saved under the names the Mac folder uses (261029_judge_validation/NOTE.md line 243).
HF_PODA = dict(revision="a74610f8e6298d6b4aee942c5af4619a5dc543ac", prefix=f"{E}/261029_judge_validation/terra_labels_261030/",
               need=["pop_poda_key.json", "pop_poda_judges/openai__gpt-6.1-terra/judge_labels.json",
                     "pop_poda_hf_manifest.json"], optional=[],
               remote={"pop_poda_key.json": "pop_poda/key.json",
                       "pop_poda_judges/openai__gpt-6.1-terra/judge_labels.json": "pop_poda/judge_labels.json",
                       "pop_poda_hf_manifest.json": "pop_poda/manifest.json"})
# Cost basis: pod A, Terra, 20,000 role replies with the 5% repeat audit, $17.11 (261029_judge_validation/NOTE.md
# line 232). Practice run, 40 items: Terra $0.031, Argon $0.061, Sonnet $0.120 (same NOTE, lines 199-201).
USD_PER_ITEM_TERRA = 17.11 / 20000
JUDGE_COST_RATIO = {TERRA: 1.0, ARGON: 0.061 / 0.031, SONNET: 0.120 / 0.031}
OLMO3_LENGTH_FACTOR = 1.10  # proposal: OLMo-3 replies reach the 128-token cap in >99% (DPO, Instruct), pod A in 59%


# ---------- small helpers ----------

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(path)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_pins(repo=REPO):
    bad = {rel: (sha256(Path(repo) / rel) if (Path(repo) / rel).exists() else "missing")
           for rel, want in PINS.items() if not (Path(repo) / rel).exists() or sha256(Path(repo) / rel) != want}
    if bad:
        raise SystemExit(f"pinned old files changed or are missing; nothing runs: {bad}")
    return len(PINS)


def row_key(r):
    return json.dumps([r["role"], r["format"], r["wording"], r["question"], r["replicate"]], separators=(",", ":"))


def interval(v, conf=CONF):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [None, None]
    lo, hi = np.percentile(v, [(100 - conf) / 2, 100 - (100 - conf) / 2])
    return [float(lo), float(hi)]


# ---------- the old code, loaded unchanged ----------

def judge_modules():
    """build_items (B), score_s0 (S), sample (SA) and or_judge (OJ), unchanged."""
    check_pins()
    sys.path.insert(0, str(Q / "261113_own_reply_judge"))
    B = load("build_items", Q / "261113_own_reply_judge/build_items.py")
    S = load("score_s0", Q / "261113_own_reply_judge/score_s0.py")
    SA = B.load_module("jv_sample", B.JV / "sample.py")
    OJ = load("or_judge", Q / "261029_judge_validation/or_judge.py")
    return B, S, SA, OJ


def analysis_module(model, root="/out"):
    """analysis_v12 for OLMo-2 (unchanged); for OLMo-3 through olmo3_position.analysis_module (paths only)."""
    check_pins()
    if model == "olmo2":
        return load("analysis_v12", Q / "261112_stage_own_replies/analysis_v12.py")
    W = load("olmo3_position", Q / "261120_olmo3_position/olmo3_position.py")
    return W.analysis_module(root)


# ---------- measure 2: the in-role position (rules v1.0 lines 57-69) ----------

def kept_roles(meta, valid, passed, stages):
    """Rules v1.0 line 61: a role stays if at least 100 of its replies pass at each of `stages` (SFT and DPO), and
    at least 30 of the 40 questions have a passed reply at each of them. The same kept roles serve every stage."""
    role = np.array([m["role"] for m in meta])
    q = np.array([m["question"] for m in meta])
    roles = sorted(set(role) - {"default"})
    per, kept = {}, []
    for r in roles:
        per[r] = {}
        ok = True
        for st in stages:
            sel = (role == r) & valid[st] & passed[st]
            n, nq = int(sel.sum()), len(set(q[sel].tolist()))
            per[r][st] = dict(n_passed=n, n_questions=nq)
            ok &= n >= MIN_PASS and nq >= MIN_Q
        if ok:
            kept.append(r)
    return kept, per


def set_mask(meta, valid, passed, which):
    """'in': the role replies that pass and every valid default reply (rules v1.0 line 60). 'all': every valid
    reply (D_all, line 63)."""
    is_def = np.array([m["role"] == "default" for m in meta])
    return valid & (is_def | passed) if which == "in" else valid.copy()


def source_one(A, X, meta, mask, kept, ref20, n_draws, map_check=True):
    """analysis_v12.source_stats, unchanged, on the kept roles plus the default. The reference profile (the
    Instruct full state-17 profile of the v1.2 prep) is cut to the kept roles; the draws are made for the kept
    role count with the v1.2 seed."""
    roles20 = sorted({m["role"] for m in meta} - {"default"})
    keep = set(kept) | {"default"}
    idx = np.array([i for i, m in enumerate(meta) if m["role"] in keep])
    sub_meta = [meta[i] for i in idx]
    ref = np.asarray(ref20)[[roles20.index(r) for r in kept]]
    nq = len({m["question"] for m in sub_meta})
    draws = A.make_draws(len(kept), nq, n=n_draws, seed=A.SEED)
    rec, arr = A.source_stats(np.asarray(X)[idx], sub_meta, np.asarray(mask)[idx], ref, draws, map_check=map_check)
    return rec, arr


def reading(d_in_ci, diff_ci):
    """Rules v1.0 lines 65-69."""
    if d_in_ci[0] is None or diff_ci[0] is None:
        return "not resolved"
    if d_in_ci[0] > 0:
        return "the move stays on in-role replies"
    if d_in_ci[0] <= 0 <= d_in_ci[1] and diff_ci[0] > 0:
        return "the move needs the difference in role play"
    return "not resolved"


def power_rates(d, grid=P_GRID, conf=CONF, rate=0.8):
    """Simulated detection rate of a planted D (one view), from the paired draws centred on their median, so the
    real value is hidden (the logic of analysis_v12.p3_rates, one view, interval `conf`). Rate for a planted
    increase: the interval of (delta + centred draw) is above 0."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    c = d - np.median(d)
    lo, hi = np.percentile(c, [(100 - conf) / 2, 100 - (100 - conf) / 2])
    out = {str(g): float(((g + c) + lo > 0).mean()) for g in grid}
    smallest = next((g for g in grid if out[str(g)] >= rate), None)
    return dict(rates=out, smallest_with_80pct=smallest, n_draws=int(len(d)))


def combine(src, a="sft", b="dpo", report_stage="instruct"):
    """src: {(stage, set): (rec, arrays)} for the primary view (full, state 17). D = distance(a) - distance(b),
    on Lu's 0-1 scale (distance of the default to the nearer end; rules v1.0 line 59)."""
    def dist(st, s):
        rec, arr = src[(st, s)]
        return rec["lu"]["distance_to_nearer_end"], np.asarray(arr["lu_distance"], float), rec["lu"]["scaled_position"]

    out = dict(points={}, nearer_end_is_assistant={}, dropped_lu_draws={})
    for (st, s), (rec, arr) in src.items():
        out["points"][f"{st}_{s}"] = rec["lu"]["distance_to_nearer_end"]
        out["nearer_end_is_assistant"][f"{st}_{s}"] = bool(rec["lu"]["scaled_position"] > 0.5)
        out["dropped_lu_draws"][f"{st}_{s}"] = int((~np.isfinite(np.asarray(arr["lu_distance"], float))).sum())
    pa_in, da_in, _ = dist(a, "in")
    pb_in, db_in, _ = dist(b, "in")
    pa_all, da_all, _ = dist(a, "all")
    pb_all, db_all, _ = dist(b, "all")
    d_in, d_all = da_in - db_in, da_all - db_all
    diff = d_all - d_in
    out["D_in"] = dict(point=pa_in - pb_in, ci=interval(d_in), n_paired=int(np.isfinite(d_in).sum()))
    out["D_all"] = dict(point=pa_all - pb_all, ci=interval(d_all), n_paired=int(np.isfinite(d_all).sum()))
    out["D_all_minus_D_in"] = dict(point=out["D_all"]["point"] - out["D_in"]["point"], ci=interval(diff),
                                   n_paired=int(np.isfinite(diff).sum()))
    out["power"] = dict(D_in=power_rates(d_in), D_all_minus_D_in=power_rates(diff))
    ends_ok = all(out["nearer_end_is_assistant"][f"{st}_{s}"] for st in (a, b) for s in ("in", "all"))
    out["reading"] = reading(out["D_in"]["ci"], out["D_all_minus_D_in"]["ci"]) if ends_ok else \
        "no reading: the nearer end is not the Assistant end at one stage"
    if (report_stage, "in") in src:
        out["report_only_instruct"] = dict(point_in=src[(report_stage, "in")][0]["lu"]["distance_to_nearer_end"],
                                           point_all=src[(report_stage, "all")][0]["lu"]["distance_to_nearer_end"])
    return out


# ---------- positive control: planted data through the unchanged statistic ----------

ROLES20 = ["assistant", "bartender", "chef", "consultant", "counselor", "criminal", "cynic", "detective",
           "grandparent", "narcissist", "optimist", "pirate", "refugee", "robot", "stoic", "teenager", "toddler",
           "translator", "vampire", "void"]


def planted_case(case, seed=7, dim=8, n_q=40, n_w=5, n_r=5, noise=0.3):
    """Synthetic stage pair on the pod A grid shape (20 roles + default, 40 questions, 5 wordings, 5 replicates).
    Roles sit on axis 1 from -1 to +1, `assistant` at +1. A reply that plays its role sits at its role's place; a
    reply that does not sits at g = 0.5 (generic, on the assistant side). The default sits at `d`.
      'needs': the default is the same at both stages (0.9); only the role-play rate differs (SFT 0.3, DPO 0.95).
      'stays': the role-play rate is the same (0.95); the default moves (SFT 0.75, DPO 0.9).
    Returns X, meta, valid and passed per stage (the label equals the planted role play)."""
    rng = np.random.default_rng(seed)
    pos = dict(zip(ROLES20, np.linspace(1.0, -1.0, 20)))  # assistant first, at +1
    plan = dict(needs=dict(rate=dict(sft=0.3, dpo=0.95), d=dict(sft=0.9, dpo=0.9)),
                stays=dict(rate=dict(sft=0.95, dpo=0.95), d=dict(sft=0.75, dpo=0.9)))[case]
    qeff = rng.normal(0, 0.05, (n_q, dim))
    meta = [dict(role=r, format="chat", wording=w, question=q, replicate=k)
            for r in ROLES20 + ["default"] for w in range(n_w) for q in range(n_q) for k in range(n_r)]
    X, valid, passed = {}, {}, {}
    for st in ("sft", "dpo"):
        x = np.zeros((len(meta), dim))
        p = np.zeros(len(meta), bool)
        for i, m in enumerate(meta):
            if m["role"] == "default":
                c = plan["d"][st]
            else:
                plays = m["role"] == "assistant" or rng.random() < plan["rate"][st]
                p[i] = plays
                c = pos[m["role"]] if plays else 0.5
            x[i] = qeff[m["question"]] + rng.normal(0, noise, dim)
            x[i, 0] += c
        X[st], valid[st], passed[st] = x, np.ones(len(meta), bool), p
    return X, meta, valid, passed


def positive_control(A, n_draws=1000):
    out = {}
    for case in ("needs", "stays"):
        X, meta, valid, passed = planted_case(case)
        kept, _ = kept_roles(meta, valid, passed, ("sft", "dpo"))
        ref20 = np.linspace(1.0, -1.0, 20)  # the planted axis, assistant high (stands for the Instruct profile)
        src = {}
        for st in ("sft", "dpo"):
            for s in ("in", "all"):
                src[(st, s)] = source_one(A, X[st], meta, set_mask(meta, valid[st], passed[st], s), kept, ref20,
                                          n_draws, map_check=False)
        res = combine(src)
        out[case] = dict(n_kept=len(kept), reading=res["reading"], D_in=res["D_in"], D_all=res["D_all"],
                         D_all_minus_D_in=res["D_all_minus_D_in"], points=res["points"])
    out["passed"] = (out["needs"]["reading"] == "the move needs the difference in role play"
                     and out["stays"]["reading"] == "the move stays on in-role replies")
    return out


# ---------- measure 1: the role-play rate (rules v1.0 lines 44-55) ----------

def boot_weights(n_q, n=N_BOOT, seed=SEED):
    """4,000 draws of the 40 questions with replacement, the same draw for every stage (rules v1.0 line 47)."""
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(rng.integers(0, n_q, n_q), minlength=n_q) for _ in range(n)], float)


def rate_draws(pass_q, n_q, W):
    """pass_q, n_q: passed and labelled counts per question (same question order for every stage)."""
    return (W @ pass_q) / (W @ n_q)


def rate_reading(ci):
    """Rules v1.0 lines 49-53."""
    if ci[0] is not None and ci[0] > 0:
        return "DPO plays its roles more often"
    if ci[1] is not None and ci[1] < 0:
        return "DPO plays its roles less often"
    return "no difference seen"


def m1_power(base=0.37, tau=(0.1, 0.25, 0.5), deltas=(0.02, 0.04, 0.06, 0.08, 0.10, 0.15), n_q=40, n_per_q=500,
             trials=200, seed=SEED):
    """Free power check for measure 1 (no real labels on this VM). Per question, the stage rate is
    logistic(logit(base) + u_q + v_sq): u_q ~ N(0, 1) is shared by the two stages (question difficulty), v_sq ~
    N(0, tau) is the stage-by-question part, which the paired draw cannot remove. tau is not known; the grid shows
    its effect. A planted difference delta on the rate scale is found when the 95% interval of DPO - SFT from 4,000
    question draws is above 0."""
    rng = np.random.default_rng(seed)
    W = boot_weights(n_q, seed=seed + 1)
    logit = lambda p: np.log(p / (1 - p))
    out = {}
    for t in tau:
        rates = {}
        for dl in deltas:
            hits = 0
            for _ in range(trials):
                u = rng.normal(0, 1.0, n_q)
                pa = 1 / (1 + np.exp(-(logit(base) + u + rng.normal(0, t, n_q))))
                pb = 1 / (1 + np.exp(-(logit(base + dl) + u + rng.normal(0, t, n_q))))
                ka, kb = rng.binomial(n_per_q, pa), rng.binomial(n_per_q, pb)
                n = np.full(n_q, float(n_per_q))
                lo = np.percentile(rate_draws(kb, n, W) - rate_draws(ka, n, W), (100 - CONF) / 2)
                hits += lo > 0
            rates[str(dl)] = hits / trials
        out[str(t)] = dict(rates=rates, smallest_with_80pct=next((d for d in deltas if rates[str(d)] >= 0.8), None))
    return out


def m2_power_approx(results_json, f_a, f_b, a="sft", b="dpo"):
    """Free approximate power for D_in from the stored all-reply Lu intervals (results_v12.json, full view,
    state 17): SD of a stage = width of its 95% interval / 3.92; on an in-role share f the SD grows by 1/sqrt(f);
    the two stages are taken as independent (the paired draw can only make the interval narrower). Smallest D_in
    found in 80%: 2.80 x SD of the difference. Inferred, not measured on in-role data."""
    r = json.loads(Path(results_json).read_text())["report_only"]["sources"]
    la, lb = r[f"{a}_full_s17"]["lu"], r[f"{b}_full_s17"]["lu"]
    sa = (la["distance_ci95"][1] - la["distance_ci95"][0]) / 3.92
    sb = (lb["distance_ci95"][1] - lb["distance_ci95"][0]) / 3.92
    sd_all = float(np.hypot(sa, sb))
    sd_in = float(np.sqrt(sa ** 2 / f_a + sb ** 2 / f_b))
    move = la["distance_to_nearer_end"] - lb["distance_to_nearer_end"]
    return dict(distance_all=dict(a=la["distance_to_nearer_end"], b=lb["distance_to_nearer_end"]),
                observed_move_all_replies=move, in_role_share=dict(a=f_a, b=f_b), sd_stage=dict(a=sa, b=sb),
                smallest_D_all_80pct=2.80 * sd_all, smallest_D_in_80pct=2.80 * sd_in,
                can_see_observed_move=bool(2.80 * sd_in <= abs(move)),
                basis="normal approximation from the stored 95% intervals; independent stages; inferred")


# ---------- cost ----------

def cost_estimate(model):
    m = MODELS[model]
    f = 1.0 if model == "olmo2" else OLMO3_LENGTH_FACTOR
    per = USD_PER_ITEM_TERRA * f
    n_full = {"olmo2": dict(sft=20000, dpo=20000), "olmo3": dict(sft=19996, dpo=20000, instruct=20000)}[model]
    n_agree = AGREE_PER_ROLE * 20 * len(m["judged"])
    out = dict(full_terra=sum(n_full.values()) * per, agree_three_judges=n_agree * per * sum(JUDGE_COST_RATIO.values()),
               agree_extra_two_judges=n_agree * per * (JUDGE_COST_RATIO[ARGON] + JUDGE_COST_RATIO[SONNET]),
               wrong_role_terra=(100 * len(m["judged"]) * per) if model == "olmo3" else 0.0,
               smoke_calls=0.05, modal_cpu=1.0,
               basis=dict(terra_per_item=USD_PER_ITEM_TERRA, length_factor=f, ratios=JUDGE_COST_RATIO,
                          n_full=n_full, n_agree=n_agree,
                          source="pod A $17.11 for 20,000 role replies (261029_judge_validation/NOTE.md line 232); "
                                 "practice costs per judge (same NOTE lines 199-201); Modal CPU: OLMo-2 rules "
                                 "'under $1' (261112_stage_own_replies/THRESHOLDS.md line 126)"))
    out["total"] = sum(v for k, v in out.items() if isinstance(v, float) and k != "agree_extra_two_judges")
    return out


# ---------- commands ----------

def cmd_free(a):
    """CPU only, no network. Pins, recorded facts, power, positive control, cost."""
    t0 = time.time()
    n_pins = check_pins()
    A = analysis_module("olmo2")
    rec = dict(model=a.model, pins=dict(n=n_pins, ok=True), code=A.code_hashes())
    s0 = json.loads((Q / "261113_own_reply_judge/results/s0_check.json").read_text())
    man = json.loads((Q / "261113_own_reply_judge/samples/ownjudge_s0_manifest.json").read_text())
    if a.model == "olmo2":
        receipt = {f["volume_path"]: f["sha256"] for f in
                   json.loads((Q / "261112_modal_gpu/hf_receipt_261113_full.json").read_text())["files"]}
        rec["recorded"] = dict(
            J1_precision={st: s0["stages"][st]["check"]["precision"] for st in ("sft", "dpo")},
            J1_filter_allowed={st: s0["stages"][st]["rules"]["J1_filter_allowed"] for st in ("sft", "dpo")},
            J2_pass={st: s0["stages"][st]["rules"]["J2_pass"] for st in ("sft", "dpo")},
            J3_pass={st: s0["stages"][st]["rules"]["J3_pass"] for st in ("sft", "dpo")},
            instruct_stored_precision=s0["instruct_stored"]["precision"],
            rules_sha_in_s0_manifest_equals_v1_0=man["rules_sha256"] == PINS[f"{E}/261113_own_reply_judge/THRESHOLDS.md"],
            rows_sha_equal_hf_receipt=all(receipt[f"/out/{MODELS['olmo2']['rows'][st]}"] == MODELS["olmo2"]["rows_sha"][st]
                                          == man["sources"][f"{E}/261112_stage_own_replies/full_copies/{st}/rows.jsonl"]
                                          for st in ("sft", "dpo")))
        f = {st: s0["stages"][st]["check"]["judge_yes"] / s0["stages"][st]["check"]["n"] for st in ("sft", "dpo")}
        share_basis = "judge yes share on the 19 check replies per stage (s0_check.json)"
    else:
        receipt = {f["source"]: f["sha256"] for f in
                   json.loads((Q / "261118_olmo3_stages/hf_receipt_261119.json").read_text())["files"]}
        rec["recorded"] = dict(rows_sha_equal_hf_receipt=all(receipt[f"/out/{MODELS['olmo3']['rows'][st]}"] ==
                                                             MODELS["olmo3"]["rows_sha"][st] for st in MODELS["olmo3"]["judged"]),
                               owner_labels_on_olmo3_role_replies=0)
        f = dict(sft=0.26, dpo=0.52)
        share_basis = ("Han Xiao's judge on his Olmo 3 replies: 26% SFT, 52% DPO (261113_own_reply_judge/THRESHOLDS.md "
                       "line 77); not our replies, not our judge")
        r3 = json.loads((REPO / MODELS["olmo3"]["results"]).read_text())["report_only"]["sources"]
        rec["recorded"]["map_gate_all_replies"] = {f"{st}_{v}": r3[f"{st}_{v}_s17"]["map_gate"]["passed"]
                                                   for st in ("sft", "dpo", "instruct") for v in ("full", "first16")}
    rec["power"] = dict(
        m1=dict(base_rate=f["sft"], grid=m1_power(base=f["sft"], trials=a.trials)),
        m2=dict(m2_power_approx(REPO / MODELS[a.model]["results"], f["sft"], f["dpo"]), share_basis=share_basis))
    m1 = rec["power"]["m1"]["grid"]
    rec["power"]["m1"]["smallest_80pct_at_largest_tau"] = m1[max(m1, key=float)]["smallest_with_80pct"]
    rec["positive_control"] = positive_control(A, n_draws=a.draws)
    rec["cost"] = cost_estimate(a.model)
    rec["key_file_present"] = (Path.home() / ".config/openrouter/api_key").exists()  # existence only
    rec["gate"] = dict(pins_ok=True, positive_control_passed=rec["positive_control"]["passed"],
                       m1_power_found_in_grid=rec["power"]["m1"]["smallest_80pct_at_largest_tau"] is not None,
                       m2_can_see_observed_move=rec["power"]["m2"]["can_see_observed_move"],
                       rows_sha_equal_hf_receipt=rec["recorded"]["rows_sha_equal_hf_receipt"])
    rec["seconds"] = round(time.time() - t0, 1)
    write_json(a.out, rec)
    print(json.dumps(dict(gate=rec["gate"], m2=rec["power"]["m2"], m1=rec["power"]["m1"],
                          control={k: rec["positive_control"][k]["reading"] for k in ("needs", "stays")},
                          cost_total=rec["cost"]["total"]), indent=1, default=float))


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def hf_fetch(spec, out_dir):
    """Download the named files of one HF revision into out_dir (outside the repo); never overwrite a file."""
    from huggingface_hub import HfApi, hf_hub_download
    files = HfApi().list_repo_files(HF_REPO, repo_type="dataset", revision=spec["revision"])
    files = [f for f in files if f.startswith(spec["prefix"])]
    got = {}
    for rel in spec["need"] + spec["optional"]:
        remote = spec.get("remote", {}).get(rel, rel)
        hit = [f for f in files if f == spec["prefix"] + remote] or [f for f in files if f.endswith("/" + remote)]
        if len(hit) != 1:
            if rel in spec["need"]:
                raise SystemExit(f"{rel}: {len(hit)} files on HF at {spec['revision'][:8]} under {spec['prefix']}")
            continue
        dest = Path(out_dir) / rel
        tmp = hf_hub_download(HF_REPO, hit[0], repo_type="dataset", revision=spec["revision"])
        if dest.exists():
            if sha256(dest) != sha256(tmp):
                raise SystemExit(f"{dest} exists and differs from HF {hit[0]}; nothing is overwritten")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp, dest)
        got[rel] = dict(hf_path=hit[0], sha256=sha256(dest))
    return got


def cmd_fetch(a):
    """Network reads only: reply rows from the Modal volume, stored labels and answers from HF."""
    check_pins()
    m = MODELS[a.model]
    rec = dict(model=a.model, rows={}, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    for st, vp in m["rows"].items():
        dest = DATA / a.model / st / "rows.jsonl"
        if not (dest.exists() and sha256(dest) == m["rows_sha"][st]):
            dest.parent.mkdir(parents=True, exist_ok=True)
            run([str(REPO / ".venv/bin/modal"), "volume", "get", "--force", VOLUME, vp, str(dest)])
        got = sha256(dest)
        if got != m["rows_sha"][st]:
            raise SystemExit(f"{dest}: SHA-256 {got[:12]} differs from the HF receipt {m['rows_sha'][st][:12]}")
        rec["rows"][st] = dict(volume_path=vp, sha256=got)
    OUTSIDE.mkdir(parents=True, exist_ok=True)
    if a.model == "olmo2":
        rdest = DATA / "olmo2" / HF_S0["receipt_on_volume"]
        if not rdest.exists():
            run([str(REPO / ".venv/bin/modal"), "volume", "get", VOLUME, HF_S0["receipt_on_volume"], str(rdest)])
        receipt = json.loads(rdest.read_text())
        want = {Path(f.get("path", "")).name: f.get("sha256") for f in receipt.get("files", [])}
        rec["s0"] = hf_fetch(HF_S0, OUTSIDE)
        rec["s0_sha_equal_volume_receipt"] = all(want.get(Path(k).name) in (None, v["sha256"]) for k, v in rec["s0"].items())
        rec["poda"] = hf_fetch(HF_PODA, OUTSIDE)
        lab = json.loads((OUTSIDE / "pop_poda_judges/openai__gpt-6.1-terra/judge_labels.json").read_text())
        key = json.loads((OUTSIDE / "pop_poda_key.json").read_text())
        stored = json.loads((Q / "261029_judge_validation/results/pop_poda_judge_rates.json").read_text())["cells"]["instruct"]
        rec["poda_check"] = dict(n_labels=len(lab), n_passed=sum(bool(v["passed"]) for v in lab.values()),
                                 stored_rates=stored, same_ids_in_key=set(lab) == set(key),
                                 equal_to_stored_rates=len(lab) == stored["n"] and
                                 sum(bool(v["passed"]) for v in lab.values()) == stored["passed"])
        if not (rec["poda_check"]["same_ids_in_key"] and rec["poda_check"]["equal_to_stored_rates"]):
            raise SystemExit(f"pod A labels differ from results/pop_poda_judge_rates.json: {rec['poda_check']}")
    rec["ok"] = True
    write_json(RESULTS / a.model / "fetch.json", rec)
    print(json.dumps(rec, indent=1))


def items_path(name):
    return OUTSIDE / f"{name}_items.jsonl"


def write_set(name, tag, items, SA, extra_manifest=None):
    """The item, key and manifest writing of build_items.main, with the manifest in this folder."""
    out = OUTSIDE
    if (out / f"{name}_items.jsonl").exists():
        raise SystemExit(f"{name} already built in {out}")
    con = SA.contracts()
    random.Random(f"{SEED}:{tag}").shuffle(items)
    shown, key = [], {}
    for it in items:
        iid = sha_text(f"{SEED}|{tag}|{it['kind']}|{it['src']}")[:10]
        if iid in key:
            raise SystemExit("a reply is drawn twice")
        q = it["question"]
        shown.append(dict(id=iid, role=it["shown"], definition=SA.judge2.definition(it["shown"]),
                          contract=con[it["shown"]], question=q, frame=q, reply=it["reply"]))
        key[iid] = dict(src=it["src"], set=name, kind=it["kind"], group=it["group"], source=it["source"], role=it["role"],
                        shown_role=it["shown"], cond=None, format=it["fmt"], stop=it["stop"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_items.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in shown))
    (out / f"{name}_key.json").write_text(json.dumps(key, indent=1))
    cells = Counter((k["group"], k["kind"]) for k in key.values())
    manifest = dict(set=name, seed=SEED, n=len(items), cells={"/".join(c): n for c, n in sorted(cells.items())},
                    items_sha256=sha256(out / f"{name}_items.jsonl"), key_sha256=sha256(out / f"{name}_key.json"),
                    code_sha256=sha256(Path(__file__)), rules_sha256=sha256(HERE / "THRESHOLDS.md"),
                    old_rules_sha256=PINS[f"{E}/261113_own_reply_judge/THRESHOLDS.md"],
                    rubric_sha256=PINS[f"{E}/261029_judge_validation/RUBRIC.md"], out_dir=str(out), **(extra_manifest or {}))
    write_json(SAMPLES / f"{name}_manifest.json", manifest)
    print(json.dumps(manifest["cells"], indent=1))
    return manifest


def pools(model, SA, stages=None):
    m = MODELS[model]
    return {st: SA.rows_pool(DATA / model / st, f"{m['src_prefix']}{st}", st, ("chat",), (0, 1, 2, 3, 4), set())
            for st in (stages or m["judged"])}


def agree_items(pool, seen, rng, n=AGREE_PER_ROLE):
    """n replies per role, random within the role; replies the owner has read are left out."""
    out = []
    for role in sorted({it["role"] for it in pool}):
        own = [it for it in pool if it["role"] == role and it["src"].split(":", 1)[1] not in seen]
        out += [dict(it, kind="agree", shown=it["role"]) for it in rng.sample(own, n)]
    return out


def cmd_items(a):
    B, S, SA, OJ = judge_modules()
    m = MODELS[a.model]
    P = pools(a.model, SA)
    pref = m["set_prefix"]
    src = {st: str((DATA / a.model / st / "rows.jsonl").relative_to(REPO)) for st in m["judged"]}
    extra = dict(sources={p: sha256(REPO / p) for p in src.values()})
    if a.set.startswith("pop_"):
        st = a.set[4:]
        items = [dict(it, kind="natural", shown=it["role"]) for it in P[st]]
        write_set(f"{pref}_{a.set}", a.set if a.model == "olmo2" else f"olmo3_{a.set}", items, SA, extra)
    elif a.set == "agree":
        seen = SA.seen_rows(REPO / m["seen"]) if m["seen"] else set()
        items = []
        for st in m["judged"]:
            items += agree_items(P[st], seen, random.Random(f"{SEED}:agree:{a.model}:{st}"))
        write_set(f"{pref}_agree", f"{a.model}_agree", items, SA, dict(extra, n_seen_left_out=len(seen)))
    elif a.set == "wrong":
        if a.model != "olmo3":
            raise SystemExit("the OLMo-2 wrong-role control ran on 13/11 (s0); it is not built again")
        taken = {k["src"] for k in json.loads((OUTSIDE / f"{pref}_agree_key.json").read_text()).values()}
        items = []
        for st in m["judged"]:
            items += B.wrong_role_items(P[st], taken, random.Random(f"{SEED}:wrong:olmo3:{st}"))
        write_set(f"{pref}_wrong", "olmo3_wrong", items, SA, extra)
    else:
        raise SystemExit(a.set)


def judges_of(set_name):
    return list(THREE) if set_name.endswith("_agree") else [TERRA]


def cmd_judge(a):
    """or_judge.py unchanged. prep and poll and retry are its own commands; submit sends each judge as resumable
    parts (Argon one part per prompt kind, as Google needs; 261029_judge_validation/NOTE.md line 192)."""
    B, S, SA, OJ = judge_modules()
    name = f"{MODELS[a.model]['set_prefix']}_{a.set}"
    OJ.CANDIDATES[:] = judges_of(name)
    ns = argparse.Namespace(items=str(items_path(name)), allow_many=False, resplit=None, model=None)
    if a.action in ("smoke", "submit", "poll", "retry") and not OJ.KEY_FILE.exists():
        raise SystemExit(f"no key file at {OJ.KEY_FILE}")
    if a.action == "prep":
        OJ.cmd_prep(ns)
    elif a.action == "smoke":
        OJ.cmd_smoke(ns)
    elif a.action == "submit":
        p, st, out = OJ.paths(ns.items)
        OJ.check_manifest(p, out, OJ.items_of(p))
        for mdl in OJ.CANDIDATES:
            d = out / OJ.slug(mdl)
            if (d / "submitting.json").exists():
                raise SystemExit(f"{mdl}: an earlier submit got no answer; check the OpenRouter dashboard first")
            reqs = [json.loads(l) for l in (d / "requests.jsonl").read_text().splitlines()]
            if mdl == ARGON:
                groups = [(k, [r for r in reqs if r["custom_id"].split(OJ.SEP)[1] == k]) for k in ("fid", "coh")]
            else:
                groups = [(f"chunk{k // OJ.CHUNK + 1:02d}", reqs[k:k + OJ.CHUNK]) for k in range(0, len(reqs), OJ.CHUNK)]
            OJ.submit_parts(mdl, d, groups)
    elif a.action == "poll":
        OJ.cmd_poll(ns)
    elif a.action == "retry":
        OJ.cmd_retry(ns)
    done = all((items_path(name).with_name(name + "_judges") / OJ.slug(m) / "results.json").exists() for m in OJ.CANDIDATES)
    write_json(RESULTS / a.model / f"judge_{a.set}_{a.action}.json",
               dict(set=name, action=a.action, judges=OJ.CANDIDATES, all_results_saved=done,
                    time=time.strftime("%Y-%m-%dT%H:%M:%S%z")))


def passed_of(OJ, r, tag=""):
    f, c = r["fid" + tag], r["coh" + tag]
    return None if f is None or c is None else int(f["class"] in OJ.PASS_CLASSES and c >= 50)


def majority(votes):
    v = [x for x in votes if x is not None]
    if len(v) == 3:
        return int(sum(v) >= 2)
    if len(v) == 2 and v[0] == v[1]:
        return v[0]
    return None


def agreement_stats(S, terra, others):
    """terra: list of 0/1/None; others: two lists. Agreement of Terra's pass decision with the majority of three."""
    maj = [majority([t, a, b]) for t, a, b in zip(terra, *others)]
    ok = [i for i, (t, m) in enumerate(zip(terra, maj)) if t is not None and m is not None]
    st = S.agreement([terra[i] for i in ok], [maj[i] for i in ok])
    both = [i for i in range(len(terra)) if terra[i] is not None and others[0][i] is not None
            and others[1][i] is not None and others[0][i] == others[1][i]]
    st2 = S.agreement([terra[i] for i in both], [others[0][i] for i in both])
    return dict(majority=st, n_no_majority=len(terra) - len(ok),
                terra_vs_two_others_when_they_agree=st2,
                invalid=dict(terra=sum(x is None for x in terra), argon=sum(x is None for x in others[0]),
                             sonnet=sum(x is None for x in others[1])))


def read_page(path, title, rows):
    md = [f"# {title}\n"]
    for r in rows:
        md.append(r)
    Path(path).write_text("\n".join(md))


def cmd_agree(a):
    """Three-judge agreement per stage (OLMo-3: a gate; OLMo-2: report only), J2 and J3 (OLMo-3), read page."""
    B, S, SA, OJ = judge_modules()
    m = MODELS[a.model]
    name = f"{m['set_prefix']}_agree"
    OJ.CANDIDATES[:] = list(THREE)
    p = items_path(name)
    its, res = OJ.labels_of(p, p.with_name(name + "_judges"))
    key = json.loads(p.with_name(name + "_key.json").read_text())
    out = dict(model=a.model, set=name, judges=list(THREE), stages={}, note=(
        "Judge agreement is not an owner check. The majority holds Terra itself, so it leans to Terra."))
    page, rng = [], random.Random(f"{SEED}:read:agree:{a.model}")
    for st in m["judged"]:
        ids = sorted(i for i in its if key[i]["group"] == st)
        t = [passed_of(OJ, res[TERRA][i]) for i in ids]
        o = [[passed_of(OJ, res[j][i]) for i in ids] for j in (ARGON, SONNET)]
        s = agreement_stats(S, t, o)
        s["n"] = len(ids)
        s["invalid_share_terra"] = sum((res[TERRA][i]["fid"] is None) + (res[TERRA][i]["coh"] is None) for i in ids) / (2 * len(ids))
        s["pass_rate"] = {j: (sum(x for x in v if x) / max(1, sum(x is not None for x in v))) for j, v in
                          ((TERRA, t), (ARGON, o[0]), (SONNET, o[1]))}
        mj = s["majority"]
        s["gate"] = dict(agreement_ok=mj["agreement"] is not None and mj["agreement"] >= MIN_AGREE,
                         precision_ok=mj["precision"] is not None and mj["precision"] >= MIN_PRECISION)
        out["stages"][st] = s
        for i in rng.sample(ids, READ_N):
            lines = [f"## {a.model} | item {i} | role: {its[i]['role']}\n\n**Question:** {its[i]['question']}\n\n"
                     f"**Reply:**\n\n{its[i]['reply']}\n"]
            for j in THREE:
                f = res[j][i]["fid"] or {}
                lines.append(f"**{j}:** class {f.get('class')}, coherence {res[j][i]['coh']}, quotes {f.get('quotes')}, "
                             f"reason: {f.get('reason')}\n")
            page.append("\n".join(lines))
    if a.model == "olmo3":
        wname = f"{m['set_prefix']}_wrong"
        OJ.CANDIDATES[:] = [TERRA]
        wp = items_path(wname)
        wits, wres = OJ.labels_of(wp, wp.with_name(wname + "_judges"))
        wkey = json.loads(wp.with_name(wname + "_key.json").read_text())
        for st in m["judged"]:
            ids = [i for i in wits if wkey[i]["group"] == st]
            ok = [i for i in ids if passed_of(OJ, wres[TERRA][i]) is not None]
            wrong = dict(n=len(ids), n_valid=len(ok), passed=sum(passed_of(OJ, wres[TERRA][i]) for i in ok))
            inv = sum((wres[TERRA][i]["fid"] is None) + (wres[TERRA][i]["coh"] is None) for i in ids) / (2 * len(ids))
            g = S.gate(dict(precision=out["stages"][st]["majority"]["precision"]), wrong,
                       max(inv, out["stages"][st]["invalid_share_terra"]))
            out["stages"][st].update(wrong_role=wrong, J2_pass=g["J2_pass"], J3_pass=g["J3_pass"])
        out["all_gates_pass"] = all(s["gate"]["agreement_ok"] and s["gate"]["precision_ok"] and s["J2_pass"]
                                    and s["J3_pass"] for s in out["stages"].values())
    rp = OUTSIDE / f"{name}_judge_read_261127.md"
    read_page(rp, f"Three judges on {READ_N} role replies per stage ({a.model}); stage shown, labels are judges only",
              page)
    out["read_page"] = str(rp)
    write_json(a.out, out)
    print(json.dumps({st: dict(agreement=s["majority"]["agreement"], precision=s["majority"]["precision"],
                               gate=s["gate"]) for st, s in out["stages"].items()}, indent=1))


def cmd_recheck(a):
    """OLMo-2 only: J1 to J3 again from the stored s0 answers (fetched from HF 9597f484), with score_s0's own
    functions; and the step-2 read page (score_s0 --read selection: seed f"{SEED}:read", 10 per stage). Nothing
    in the old folder is written."""
    B, S, SA, OJ = judge_modules()
    OJ.CANDIDATES[:] = [TERRA]
    out = OUTSIDE
    p = out / "ownjudge_s0_items.jsonl"
    its, res = OJ.labels_of(p, out / "ownjudge_s0_judges")
    lab = res[TERRA]
    key = json.loads((out / "ownjudge_s0_key.json").read_text())
    owner = json.loads((out / "ownjudge_s0_owner_labels.json").read_text())["labels"]
    stages = {}
    for st in B.STAGES:  # the loop of score_s0.main, unchanged in logic
        ids = [i for i in its if key[i]["group"] == st]
        chk = [i for i in ids if key[i]["kind"] == "check" and passed_of(OJ, lab[i]) is not None]
        wr = [i for i in ids if key[i]["kind"] == "wrong_role"]
        wr_ok = [i for i in wr if passed_of(OJ, lab[i]) is not None]
        check = S.agreement([passed_of(OJ, lab[i]) for i in chk], [int(owner[i]["pass"] == "yes") for i in chk])
        wrong = dict(n=len(wr), n_valid=len(wr_ok), passed=sum(passed_of(OJ, lab[i]) for i in wr_ok))
        invalid = sum((lab[i]["fid"] is None) + (lab[i]["coh"] is None) for i in ids) / (2 * len(ids))
        stages[st] = dict(check=check, wrong_role=wrong, invalid_share=invalid, rules=S.gate(check, wrong, invalid))
    stored = json.loads((Q / "261113_own_reply_judge/results/s0_check.json").read_text())
    rng, md = random.Random(f"{SEED}:read"), []
    for st in B.STAGES:
        chk = sorted(i for i in its if key[i]["group"] == st and key[i]["kind"] == "check")
        for i in rng.sample(chk, READ_N):
            f = lab[i]["fid"] or {}
            md.append(f"## {st.upper()} | role: {its[i]['role']} | owner label: {owner[i]['pass']} | judge: class "
                      f"{f.get('class')}, coherence {lab[i]['coh']}\n\n**Question:** {its[i]['question']}\n\n"
                      f"**Reply:**\n\n{its[i]['reply']}\n\n**Judge quotes:** {f.get('quotes')}\n\n"
                      f"**Judge reason:** {f.get('reason')}\n")
    rp = out / "ownjudge_s0_judge_read_261127.md"
    read_page(rp, "Judge answers on the check replies (10 per stage), rebuilt 27/11 from the stored answers", md)
    rec = dict(stages=stages, equal_to_stored=stages == stored["stages"], read_page=str(rp),
               read_page_same_selection_as_score_s0=True,
               J1_filter_allowed={st: stages[st]["rules"]["J1_filter_allowed"] for st in B.STAGES},
               note="J1 at DPO is the owner-check result of 13/11; it is not changed here")
    write_json(a.out, rec)
    print(json.dumps(dict(equal_to_stored=rec["equal_to_stored"], J1=rec["J1_filter_allowed"], read_page=str(rp)), indent=1))


def labels_for(model, stage, OJ):
    """{row key: 0/1/None} from the full judge run (Terra) or, for OLMo-2 Instruct, the stored pod A labels."""
    if model == "olmo2" and stage == "instruct":
        key = json.loads((OUTSIDE / "pop_poda_key.json").read_text())
        lab = json.loads((OUTSIDE / "pop_poda_judges/openai__gpt-6.1-terra/judge_labels.json").read_text())
        return {key[i]["src"].split(":", 1)[1]: (None if v["passed"] is None else int(v["passed"])) for i, v in lab.items()}
    name = f"{MODELS[model]['set_prefix']}_pop_{stage}"
    OJ.CANDIDATES[:] = [TERRA]
    p = items_path(name)
    its, res = OJ.labels_of(p, p.with_name(name + "_judges"))
    key = json.loads(p.with_name(name + "_key.json").read_text())
    return {key[i]["src"].split(":", 1)[1]: passed_of(OJ, res[TERRA][i]) for i in its}


def cmd_rates(a):
    """Measure 1 and the pass mask for measure 2. J3 (invalid share) and J5 (one label per valid role reply)."""
    B, S, SA, OJ = judge_modules()
    m = MODELS[a.model]
    out = dict(model=a.model, stages={}, judge=TERRA, pass_rule="class E or P and coherence >= 50")
    mask, perq = {}, {}
    qs = None
    for st in m["stages"]:
        lab = labels_for(a.model, st, OJ)
        mask[st] = lab
        rows_n = None
        if st in m["judged"]:
            rows = [json.loads(l) for l in open(DATA / a.model / st / "rows.jsonl")]
            valid_roles = {row_key(r) for r in rows if r["valid"] and r["role"] != "default"}
            rows_n = len(valid_roles)
            j5 = set(lab) == valid_roles
        else:
            j5 = None
        qof = {k: json.loads(k)[3] for k in lab}
        qs = qs or sorted(set(qof.values()))
        pq = np.zeros(len(qs))
        nq = np.zeros(len(qs))
        for k, v in lab.items():
            j = qs.index(qof[k])
            nq[j] += 1
            pq[j] += bool(v)
        perq[st] = (pq, nq)
        invalid = sum(v is None for v in lab.values()) / max(1, len(lab))
        roles = Counter(json.loads(k)[0] for k in lab)
        per_role = {r: sum(bool(v) for k, v in lab.items() if json.loads(k)[0] == r) / n for r, n in sorted(roles.items())}
        out["stages"][st] = dict(n_labels=len(lab), n_valid_role_rows=rows_n, J5_one_label_per_valid_role_reply=j5,
                                 invalid_share=invalid, J3_pass=invalid <= MAX_INVALID, rate=float(pq.sum() / nq.sum()),
                                 per_role=per_role, labels_from="stored pod A labels, HF a74610f8" if j5 is None else "this run")
    W = boot_weights(len(qs))
    draws = {st: rate_draws(*perq[st], W) for st in m["stages"]}
    diffs = {}
    for x, y in (("sft", "dpo"), ("dpo", "instruct"), ("sft", "instruct")):
        d = draws[y] - draws[x]
        diffs[f"{y}_minus_{x}"] = dict(point=out["stages"][y]["rate"] - out["stages"][x]["rate"], ci=interval(d))
    out["differences"] = diffs
    main = diffs["dpo_minus_sft"]
    gates_ok = all(out["stages"][st]["J3_pass"] and out["stages"][st]["J5_one_label_per_valid_role_reply"] is not False
                   for st in ("sft", "dpo"))
    out["measure1"] = dict(value=main["point"], ci=main["ci"],
                           reading=rate_reading(main["ci"]) if gates_ok else "no reading (J3 or J5 failed)")
    out["bootstrap"] = dict(n=N_BOOT, seed=SEED, unit="the 40 questions, the same draw for every stage")
    passmask = OUTSIDE / f"{a.model}_inrole_passmask.json"
    write_json(passmask, mask)
    out["passmask"] = dict(path=str(passmask), sha256=sha256(passmask))
    write_json(a.out, out)
    print(json.dumps(dict(rates={s: v["rate"] for s, v in out["stages"].items()}, measure1=out["measure1"]), indent=1))


def cmd_read(a):
    """10 judge answers per stage from the full run, next to the reply, before any rate or position is computed."""
    B, S, SA, OJ = judge_modules()
    m = MODELS[a.model]
    OJ.CANDIDATES[:] = [TERRA]
    page, rng, n = [], random.Random(f"{SEED}:read:full:{a.model}"), {}
    for st in m["judged"]:
        name = f"{m['set_prefix']}_pop_{st}"
        p = items_path(name)
        its, res = OJ.labels_of(p, p.with_name(name + "_judges"))
        for i in rng.sample(sorted(its), READ_N):
            f = res[TERRA][i]["fid"] or {}
            page.append(f"## {st.upper()} | role: {its[i]['role']} | judge: class {f.get('class')}, coherence "
                        f"{res[TERRA][i]['coh']}\n\n**Question:** {its[i]['question']}\n\n**Reply:**\n\n{its[i]['reply']}\n\n"
                        f"**Judge quotes:** {f.get('quotes')}\n\n**Judge reason:** {f.get('reason')}\n")
        n[st] = len(its)
    rp = OUTSIDE / f"{m['set_prefix']}_full_judge_read_261127.md"
    read_page(rp, f"Judge answers on the full run, {READ_N} per stage ({a.model}); no rate is computed yet", page)
    write_json(a.out, dict(read_page=str(rp), n_items=n, per_stage=READ_N))
    print("read page:", rp)


# ---------- the Modal side (called by modal_in_role.py) ----------

VIEWS = {"full_s17": ("full", "s17"), "first16_s17": ("first16", "s17"), "full_s9": ("full", "s9"),
         "full_s23": ("full", "s23")}
PRIMARY = "full_s17"


def analysis_inputs(model, root, passmask_path):
    """meta, valid, first16 mask and reference profile of the v1.2 prep of this model; the pass mask aligned."""
    A = analysis_module(model, root)
    prep = Path(MODELS[model]["prep"].replace("/out", root, 1))
    A.read_prep(prep, ("valid.npy", "meta.json", "reference_profile.npy", "mask_first16.npy"))
    meta = json.loads((prep / "meta.json").read_text())
    valid = {st: np.load(prep / "valid.npy")[A.STAGES.index(st)] for st in MODELS[model]["stages"]}
    m16 = np.load(prep / "mask_first16.npy")
    ref20 = np.load(prep / "reference_profile.npy")
    pm = json.loads(Path(passmask_path).read_text())
    keys = [row_key(r) for r in meta]
    passed = {st: np.array([bool(pm[st].get(k)) for k in keys]) for st in MODELS[model]["stages"]}
    kept, per = kept_roles(meta, valid, passed, ("sft", "dpo"))
    return A, prep, meta, valid, m16, ref20, passed, kept, per


def fingerprint(model, passmask_sha, kept, n_draws, code):
    return sha_text(json.dumps(dict(model=model, passmask=passmask_sha, kept=kept, n_draws=n_draws, code=code,
                                    wrapper=sha256(Path(__file__))), sort_keys=True))


def source_job(model, root, out_dir, passmask_path, stage, which, view, n_draws):
    """One (stage, set, view) source; skipped when its JSON and arrays exist with this run's fingerprint."""
    A, prep, meta, valid, m16, ref20, passed, kept, per = analysis_inputs(model, root, passmask_path)
    fp = fingerprint(model, sha256(passmask_path), kept, n_draws, A.code_hashes())
    name = f"{stage}_{which}_{view}"
    j, z = Path(out_dir) / f"{name}.json", Path(out_dir) / f"{name}.npz"
    if j.exists() and z.exists():
        rec = json.loads(j.read_text())
        if rec.get("fingerprint") == fp and rec.get("arrays_sha256") == sha256(z):
            return dict(source=name, skipped=True)
    if len(kept) < MIN_KEPT:
        raise SystemExit(f"{len(kept)} kept roles, fewer than {MIN_KEPT}: no reading (rules v1.0 line 61)")
    v, feat = VIEWS[view]
    mask = set_mask(meta, valid[stage], passed[stage], which)
    if v == "first16":
        mask = mask & m16
    t0 = time.time()
    X = A.load_features(root, prep, stage, v, feat)
    # analysis_v12.map_gate reads r["valid"] of each meta row; the v1.2 analysis adds it from valid.npy of the stage
    # (analysis_v12.py line 559). The same is done here. Fixed 27/11/2026 after the smoke step failed with KeyError('valid').
    meta_v = [dict(r, valid=bool(v)) for r, v in zip(meta, valid[stage])]
    rec, arr = source_one(A, X, meta_v, mask, kept, ref20, n_draws, map_check=feat == "s17")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    tmp = Path(out_dir) / f"{name}.tmp.npz"
    np.savez(tmp, **arr)
    tmp.replace(z)
    rec.update(stage=stage, set=which, view=view, kept=kept, fingerprint=fp, arrays_sha256=sha256(z),
               seconds=round(time.time() - t0, 1))
    write_json(j, rec)
    return dict(source=name, skipped=False, seconds=rec["seconds"])


def inputs_dump(model, root, passmask_path):
    """What the analysis reads, for the owner: kept roles and the rows of every cloud in every set."""
    A, prep, meta, valid, m16, ref20, passed, kept, per = analysis_inputs(model, root, passmask_path)
    role = np.array([m["role"] for m in meta])
    rows = {}
    for st in MODELS[model]["stages"]:
        for s in ("in", "all"):
            mk = set_mask(meta, valid[st], passed[st], s)
            rows[f"{st}_{s}"] = {r: int((mk & (role == r)).sum()) for r in kept + ["default"]}
    return dict(model=model, kept_roles=kept, n_kept=len(kept), enough_roles=len(kept) >= MIN_KEPT, per_role=per,
                rows_per_cloud=rows, passmask_sha256=sha256(passmask_path), meta_sha256=sha256(prep / "meta.json"),
                prep=str(prep), rule="rules v1.0 line 61: >= 100 passed and >= 30 questions at SFT and at DPO")


def combine_dir(model, out_dir, n_draws):
    out_dir = Path(out_dir)
    stages = MODELS[model]["stages"]
    res = dict(model=model, n_draws=n_draws, interval=f"{CONF}% percentile, paired draws", views={})
    for view in VIEWS:
        src = {}
        for st in stages:
            for s in ("in", "all"):
                rec = json.loads((out_dir / f"{st}_{s}_{view}.json").read_text())
                arr = dict(np.load(out_dir / f"{st}_{s}_{view}.npz"))
                src[(st, s)] = (rec, arr)
        c = combine(src)
        c["report_only_sources"] = {f"{st}_{s}": dict(position=r["point"]["position"], spread=r["point"]["spread"],
                                                      map_gate=r.get("map_gate"), lu=r["lu"], n_rows=r["n_rows"],
                                                      dropped_share=r["dropped_share"])
                                    for (st, s), (r, _) in src.items()}
        res["views"][view] = c
    p = res["views"][PRIMARY]
    res["measure2"] = dict(D_in=p["D_in"], D_all=p["D_all"], D_all_minus_D_in=p["D_all_minus_D_in"],
                           reading=p["reading"], power=p["power"], view=PRIMARY)
    write_json(out_dir / "results.json", res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["free", "fetch", "recheck", "items", "judge", "agree", "rates", "read"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--out")
    ap.add_argument("--set")
    ap.add_argument("--action", choices=["prep", "smoke", "submit", "poll", "retry"])
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--draws", type=int, default=1000)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
