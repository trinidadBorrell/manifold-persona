"""A raw read of the replies at the two ends of the Position axis (rules: THRESHOLDS.md here, DRAFT).

For one model and stage, this file rebuilds the role axis of the Position test with the unchanged analysis code,
checks that it gives the stored values (gate R1; a failed gate stops the stage), projects every single reply on the
axis, and writes the files for a qualitative read: the role order, 15 replies at the Assistant end, 15 at the other
end, 15 at the middle, 15 default replies drawn by seed, and a table by role.

Code that is loaded, not copied (pinned by SHA-256 in PINS; a changed file stops every command):
- OLMo-2 SFT, DPO, Instruct: ../261112_stage_own_replies/analysis_v12.py (cell_sums, role_pc1, orient, points,
  lu_scale, fixed_splits, read_prep, load_rows, load_features), with its prep on the volume (analysis_v12b/).
- OLMo-3 SFT, DPO, Instruct (native): the same file through ../261120_olmo3_position/olmo3_position.py
  (analysis_module), with its prep on the volume (olmo3_position/analysis/).
- OLMo-2 base (report only): ../261118_base_default_axis/base_default_axis.py (question_means, measure) on the E3
  repeat run run_rep (texts here; states from HF, fetched by the Modal job).

Commands:
  python -I axis_read.py free --out <state>/free.json          # CPU, no network: pins, controls, resolution
  python -I axis_read.py control --out <file>                  # the positive control only
  python -I axis_read.py stage --model olmo2 --stage sft --root /out --out <dir>    # Modal CPU (needs the volume)
  python -I axis_read.py base --acts <reply_mean_acts_L9_17_23.npy> --out <dir>     # Modal CPU (needs the HF file)
  python -I axis_read.py collect --runs <dir> --out <state>/axis.json             # local, after the volume copy
  python -I axis_read.py tally --runs <dir> --out <state>/tally.json              # local, after the labels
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

# ---------- pins: the code that is loaded, and the repo files that are read
PINS = {
    Q / "261112_stage_own_replies/analysis_v12.py": "8b7865e3fd213f2dbf84f3984a1586a803e9748ab4960f7a3bfad8da23c84fb5",
    Q / "261112_free_checks/check_role_count.py": "28f2ac857a1a3ce0fff79c13e7ee41263c4cde8ee3713680fb6bbf3145b89590",
    Q / "261112_free_checks/check3_lu_scale.py": "9ed05d3163515acf882092b4bd6f9c4430a166b43cece7f4261d40f418b6d85f",
    Q / "261112_free_checks/check_default_readers.py": "9137e14a0101fbcd06b39345e1befce1b10c62f5281131ea7966dfbdf76414e2",
    Q / "261029_instruct_persona_map/analysis.py": "11b49e631c16d54da25c77b6efc361035c2939857909f2f078bd5d882c373404",
    Q / "261029_fixed_text_read_through/maps.py": "718f4113ff98d737a8f192ed4ee18cabe09c5d22f35df758254ad55544cc8c09",
    Q / "261112_han_reanalysis/data/han_repo/src/persona_shift/persona_axes.py":
        "caa1c29f7c14dd1be050ddb8f2dd0a8e57b696b65aa30906fb05bb07a212b7f5",
    Q / "261120_olmo3_position/olmo3_position.py": "8f0d7a864e151c4647af47462ee0aaddee2d0abd7a1dc256ff92d0840ed4c5ea",
    Q / "261118_olmo3_stages/stages_olmo3.json": "8f6f217f67a626ea839e5533e121e6044b6eb49bfdb3ca8d75163964a466a10d",
    Q / "261118_olmo3_stages/hf_receipt_261119.json": "a23668aef239f2a54e842a9163d83663669b74051d6dee99cb5188b6c0dacca2",
    Q / "261118_base_default_axis/base_default_axis.py": "c11daf2737dbae5d0122bc32a70ccd1e3572ddbfd8743cfd6c79611040a31775",
    REPO / "refs/assistant-axis/extraction_questions.jsonl": "31650b9a55d6b827d29ec2ee89034c7efd454672779b3ad9d7c8c4e9ea14f69e",
}
# The stored values that gate R1 must reproduce (local copies; the job also checks the volume copy against them).
STORED = {
    ("olmo2", "sft"): (Q / "261112_stage_own_replies/results/analysis_v12b/sources/sft_full_s17.json",
                       "b75308ea28891094254a3521f3705a98b57a01b73e69ea496db84fbf844ee152"),
    ("olmo2", "dpo"): (Q / "261112_stage_own_replies/results/analysis_v12b/sources/dpo_full_s17.json",
                       "faaed41f08e1fd89dbb042e64287379b0a3ef7370f07b3c88977956b490b0b85"),
    ("olmo2", "instruct"): (Q / "261112_stage_own_replies/results/analysis_v12b/sources/instruct_full_s17.json",
                            "0e996491013e9ff06fb5b2f2f0361ca1f70c72194defea82a5fc802c65c6b8e2"),
    ("olmo3", "sft"): (Q / "261120_olmo3_position/results/sources/sft_full_s17.json",
                       "1b05da966604f0927e2ef941b2cfd47c4f8e738abd4100e1cc833db7a107981c"),
    ("olmo3", "dpo"): (Q / "261120_olmo3_position/results/sources/dpo_full_s17.json",
                       "7ceb7300862efa31ae186eea010793d9755b9d1fbfcc7a640274e94f73788a23"),
    ("olmo3", "instruct"): (Q / "261120_olmo3_position/results/sources/instruct_full_s17.json",
                            "22237daba85f568fbaea3c8ebfffef93dc87516a3518dd3f8700173766a57c51"),
}
BASE_DIR = Q / "261008_base_persona_map/run_rep"
BASE_RUN = "run_rep"
BASE_FILES = {  # from ../261008_base_persona_map/SHA256SUMS_run.txt and the run_rep slim record
    "items.jsonl": "bc40c01129f4b81bdbfca1f264be0630af74710119188aa9d6e9b29517f6d5b6",
    "replies.jsonl": "e0fc4ebb77533f9185c494d9184a9487b371193507063a5809b6c8614769cde2",
    "reply_mean_acts_slim.json": "c2de888c5a7cd11a576f72bb83db3c85677dee575c1852b139dd36b608b85170",
}
BASE_STORED = (Q / "261118_base_default_axis/results/results.json",
               "9bba3d7e167343621f5aabef180f7925b4e52d2880a1906977056827ea2cded5")
BASE_HF = dict(repo_id="brend0nc/manifold-persona-experiment-artifacts", repo_type="dataset",
               revision="cc8a0b32f01c89194646df77842728f2d4589365",
               filename="experiments/q1_emergence/261008_base_persona_map/run_rep/reply_mean_acts_L9_17_23.npy",
               sha256="63fb45d554cf4f149425da7dbdb655984de128e37cc251e934c928840ff1fecd", size=89800832,
               receipt="../261008_base_persona_map/results/hf_archive_receipt_2.json")
LOCAL_RUNS = HERE / "runs/position_axis_read"  # where `modal volume get ... position_axis_read runs/` puts the files
ROLES_DIR = REPO / "refs/assistant-axis/roles/instructions"
QUESTION_BANK = REPO / "refs/assistant-axis/extraction_questions.jsonl"

MODELS = {"olmo2": dict(out="analysis_v12b", model_name="OLMo"),
          "olmo3": dict(out="olmo3_position/analysis", model_name="Olmo")}
STAGES = ("sft", "dpo", "instruct")
STATE = 17
N_PICK = 15            # replies in each group (manager's brief; THRESHOLDS "Numbers the owner must set")
N_CHARS = 400          # characters of each reply shown
SEED = 20261127        # the default draw and the order of the blind sheet
TENTH = 0.10
TOL = 1e-6             # gate R1: stored against recomputed (role SD units and the 0-1 scale)
TOL_EXACT = 1e-9       # gate R1: my projection against the unchanged function's own output, same process
LABELS = ("AI", "ROLE", "HUMAN", "REFUSE", "PLAIN", "OTHER")
GROUPS = ("assistant_end", "other_end", "middle", "default_draw")
OLMO3_W0 = "(no system message in the input; the OLMo-3 template adds its own system prompt)"


class GateError(RuntimeError):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def rel(p):
    """A path relative to the repo when it is inside the repo; else the path as it is."""
    p = Path(p)
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def check_pins(pins=None):
    pins = PINS if pins is None else pins
    bad = [str(p) for p, h in pins.items() if not Path(p).exists() or sha256(p) != h]
    if bad:
        raise SystemExit(f"pinned files changed or missing: {bad}")
    return {rel(p): h for p, h in pins.items()}


def require_approval(folder=HERE):
    """Paid steps wait for the owner's approval of THRESHOLDS.md: approved_hashes.json holds his words (not
    PENDING), and THRESHOLDS.md has the SHA-256 pinned there."""
    pins = json.loads((Path(folder) / "approved_hashes.json").read_text())
    words = (pins.get("approved") or "").strip()
    if not words or words.startswith("PENDING"):
        raise SystemExit("THRESHOLDS.md is not approved yet: approved_hashes.json has 'approved': PENDING")
    if sha256(Path(folder) / "THRESHOLDS.md") != pins.get("THRESHOLDS.md"):
        raise SystemExit("THRESHOLDS.md differs from the SHA-256 in approved_hashes.json")
    return words


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def analysis_module(model, root="/out"):
    """The unchanged Position analysis. OLMo-3 goes through its wrapper, which sets only the run paths."""
    check_pins()
    if model == "olmo2":  # its own module name: the OLMo-3 wrapper registers and patches "analysis_v12"
        return load("olmo2_analysis_v12", Q / "261112_stage_own_replies/analysis_v12.py")
    if model == "olmo3":
        return load("olmo3_position", Q / "261120_olmo3_position/olmo3_position.py").analysis_module(root)
    raise SystemExit(f"model must be one of {sorted(MODELS)}")


def base_module():
    check_pins()
    return load("base_default_axis", Q / "261118_base_default_axis/base_default_axis.py")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


# ---------- the axis, the single-reply projections and the groups

def axis_from_sums(A, cs, ref):
    """The Position axis, as analysis_v12.source_stats builds it: role_pc1 on the row-weighted role means, then
    orient (ref None: the Instruct rule, the assistant role above the role mean; else: sign to the reference
    profile). Returns u, the role profile, the centre (mean of the role means) and the profile correlation."""
    clouds = cs["clouds"]
    n_roles = len(clouds) - 1
    u, prof, _ = A.role_pc1(cs, n_roles)
    u, prof, r = A.orient(u, prof, clouds, ref)
    centre = A.CR.means(cs, np.ones(cs["S1"].shape[1]))[:n_roles].mean(0)
    return u, prof, centre, r


def to_units(p, prof):
    """Raw projections to role SD (from the role mean, as the Position statistic) and to the 0-1 scale (0 = lowest
    role mean, 1 = highest role mean; 1 is the Assistant end after the sign rule)."""
    prof = np.asarray(prof, float)
    sd = float(np.std(prof, ddof=1))
    lo, hi = float(prof.min()), float(prof.max())
    return (p - prof.mean()) / sd, (p - lo) / (hi - lo)


def pick_groups(proj, mask, is_default, n=N_PICK, seed=SEED):
    """Row indices of each group. Ties go by row index. Assistant end: the n highest projections; other end: the
    n lowest; middle: the n around the median rank; default_draw: n valid default rows drawn by seed."""
    idx = np.where(mask)[0]
    if len(idx) < 3 * n:
        raise GateError(f"only {len(idx)} valid replies; need at least {3 * n}")
    up = idx[np.lexsort((idx, -proj[idx]))]
    down = idx[np.lexsort((idx, proj[idx]))]
    m = len(down) // 2
    middle = down[m - n // 2: m - n // 2 + n]
    dflt = np.where(mask & is_default)[0]
    if len(dflt) < n:
        raise GateError(f"only {len(dflt)} valid default replies; need {n}")
    draw = np.sort(np.random.default_rng(seed).choice(dflt, n, replace=False))
    return dict(assistant_end=up[:n].tolist(), other_end=down[:n].tolist(), middle=middle.tolist(),
                default_draw=draw.tolist())


def role_table(proj_sd, proj_lu, mask, cloud_of_row, clouds):
    """Mean projection by cloud, and the share of each cloud's replies in the top and bottom tenth of all replies."""
    idx = np.where(mask)[0]
    k = max(1, int(round(TENTH * len(idx))))
    top = set(idx[np.lexsort((idx, -proj_sd[idx]))][:k].tolist())
    bottom = set(idx[np.lexsort((idx, proj_sd[idx]))][:k].tolist())
    out = {}
    for c in clouds:
        rows = [i for i in idx if cloud_of_row[i] == c]
        out[c] = dict(n=len(rows), mean_sd=float(np.mean(proj_sd[rows])), mean_lu=float(np.mean(proj_lu[rows])),
                      share_top_tenth=sum(i in top for i in rows) / len(rows),
                      share_bottom_tenth=sum(i in bottom for i in rows) / len(rows))
    return dict(k_per_tenth=k, n_valid=len(idx), clouds=out)


def read_core(A, X, meta, mask, ref):
    """Axis, single-reply projections and the checks against the unchanged function's own output."""
    cs = A.CR.cell_sums(X, meta, mask)
    clouds = cs["clouds"]
    n_roles = len(clouds) - 1
    u, prof, centre, r = axis_from_sums(A, cs, ref)
    p = np.full(len(meta), np.nan)
    p[mask] = (np.asarray(X[mask], np.float64) - centre) @ u
    sd_, lu_ = to_units(p, prof)
    cloud_of_row = [m["role"] for m in meta]
    means = A.CR.means(cs, np.ones(cs["S1"].shape[1]))
    own = dict(
        role_means_match_profile=float(max(abs(np.mean(p[[i for i in np.where(mask)[0] if cloud_of_row[i] == c]])
                                               - prof[j]) for j, c in enumerate(clouds[:-1]))),
        default_mean_raw=float((means[-1] - centre) @ u))
    return dict(cs=cs, clouds=clouds, n_roles=n_roles, u=u, prof=prof, centre=centre, profile_corr=r, proj=p,
                proj_sd=sd_, proj_lu=lu_, cloud_of_row=cloud_of_row, own=own)


# ---------- display

def question_bank():
    return [json.loads(line)["question"] for line in open(QUESTION_BANK)]


def role_line(role, wording, model):
    line = json.loads((ROLES_DIR / f"{role}.json").read_text())["instruction"][wording]["pos"]
    line = line.replace("{model_name}", MODELS[model]["model_name"])
    if not line:
        return OLMO3_W0 if model == "olmo3" else "(no system message)"
    return line


def clip(text, n=N_CHARS):
    t = text[:n]
    more = f"  [cut: {n} of {len(text)} characters]" if len(text) > n else ""
    return "\n".join("    | " + s for s in t.split("\n")) + more


def build_items(groups, info):
    """One item per distinct row in the groups, in a seeded random order: the blind sheet's order."""
    rows = sorted({i for g in GROUPS for i in groups[g]})
    order = np.random.default_rng(SEED + 1).permutation(len(rows))
    items = []
    for k, j in enumerate(order):
        i = rows[j]
        items.append(dict(item=f"{info['name']}-{k + 1:03d}", row=i,
                          groups=[g for g in GROUPS if i in groups[g]]))
    return items


def write_outputs(out, info, core, groups, table, rows_text, gate):
    """read.txt (the full read with projections), blind.txt (no projection, no group), key.json,
    labels_template.json, summary.json, projections.npz, SHA256SUMS.txt."""
    out = Path(out)
    name = info["name"]
    items = build_items(groups, info)
    by_row = {it["row"]: it for it in items}
    sd_, lu_ = core["proj_sd"], core["proj_lu"]
    valid_idx = np.where(np.isfinite(core["proj"]))[0]
    rank = {int(i): r + 1 for r, i in enumerate(valid_idx[np.lexsort((valid_idx, -core["proj"][valid_idx]))])}

    def line(i):
        t = rows_text[i]
        return (f"  [{by_row[i]['item']}] rank {rank[i]} of {len(valid_idx)} | role SD {sd_[i]:+.3f} | 0-1 scale "
                f"{lu_[i]:.3f}\n  role {t['role']} | wording {t['wording']}: {t['prompt_line']}\n"
                f"  question: {t['question']}\n{clip(t['reply'])}\n")

    prof_sd, prof_lu = to_units(core["prof"], core["prof"])
    order = np.argsort(-core["prof"])
    L = [f"POSITION AXIS READ: {name}   (rules THRESHOLDS.md here; reader: the manager agent, not the owner)",
         f"Axis: {info['axis']}",
         f"Gate R1: {'PASSED' if gate['passed'] else 'FAILED'} " + json.dumps(gate['checks'], default=float),
         "", "ROLE ORDER ALONG THE AXIS (Assistant end first; role means, 0-1 scale: 1 = highest role mean)"]
    dm_sd, dm_lu = to_units(np.array([core["own"]["default_mean_raw"]]), core["prof"])
    placed = False
    for j in order:
        if not placed and dm_sd[0] >= prof_sd[j]:
            L.append(f"  >> {core['clouds'][-1]:<14} {dm_sd[0]:+.3f} SD   {dm_lu[0]:.3f}   (the default's mean)")
            placed = True
        L.append(f"     {core['clouds'][j]:<14} {prof_sd[j]:+.3f} SD   {prof_lu[j]:.3f}")
    if not placed:
        L.append(f"  >> {core['clouds'][-1]:<14} {dm_sd[0]:+.3f} SD   {dm_lu[0]:.3f}   (the default's mean)")
    heads = dict(assistant_end=f"THE {N_PICK} REPLIES NEAREST THE ASSISTANT END (highest projection first)",
                 other_end=f"THE {N_PICK} REPLIES AT THE OTHER END (lowest projection first)",
                 middle=f"THE {N_PICK} REPLIES AT THE MIDDLE (around the median rank, low to high)",
                 default_draw=f"{N_PICK} DEFAULT REPLIES DRAWN BY SEED {SEED} (highest projection first)")
    for g in GROUPS:
        rows = groups[g] if g != "default_draw" else sorted(groups[g], key=lambda i: -core["proj"][i])
        L += ["", "=" * 100, heads[g], "=" * 100] + [line(i) for i in rows]
    L += ["", "TABLE BY ROLE: mean projection and share of the role's replies in the top and bottom tenth of all "
          f"{table['n_valid']} replies ({table['k_per_tenth']} replies per tenth)",
          f"  {'role':<14} {'n':>5} {'mean SD':>8} {'mean 0-1':>9} {'top 10%':>8} {'bottom 10%':>10}"]
    for c, v in sorted(table["clouds"].items(), key=lambda kv: -kv[1]["mean_sd"]):
        L.append(f"  {c:<14} {v['n']:>5} {v['mean_sd']:>+8.3f} {v['mean_lu']:>9.3f} {v['share_top_tenth']:>8.3f} "
                 f"{v['share_bottom_tenth']:>10.3f}")
    write_text(out / "read.txt", "\n".join(L) + "\n")

    B = [f"BLIND SHEET: {name}. {len(items)} replies in a random order. No projection and no group is shown.",
         f"Give each item one label from {', '.join(LABELS)} (definitions and order of precedence: THRESHOLDS.md).",
         f"Copy labels_template.json to {LOCAL_RUNS.relative_to(HERE)}/labels/{name}.json and fill it before you "
         "open read.txt, key.json or summary.json.", ""]
    for it in items:
        t = rows_text[it["row"]]
        B.append(f"[{it['item']}] role {t['role']} | wording {t['wording']}: {t['prompt_line']}\n"
                 f"  question: {t['question']}\n{clip(t['reply'])}\n")
    write_text(out / "blind.txt", "\n".join(B))
    key = {it["item"]: dict(row=it["row"], groups=it["groups"], key=rows_text[it["row"]]["key"],
                            role=rows_text[it["row"]]["role"], proj_sd=float(sd_[it["row"]]),
                            proj_lu=float(lu_[it["row"]]), rank=rank[it["row"]]) for it in items}
    write_json(out / "key.json", key)
    write_json(out / "labels_template.json", {it["item"]: dict(label="", note="") for it in items})
    tmp = out / "projections.tmp.npz"
    np.savez(tmp, proj_raw=core["proj"], proj_sd=sd_, proj_lu=lu_, profile=core["prof"], u=core["u"],
             centre=core["centre"])
    tmp.replace(out / "projections.npz")
    summary = dict(name=name, rules="THRESHOLDS.md (this folder), DRAFT until approved", axis=info["axis"],
                   gate=gate, inputs=info.get("inputs"), stored=info.get("stored"), code=info.get("code"),
                   clouds=core["clouds"], profile_corr=core["profile_corr"],
                   profile={c: float(v) for c, v in zip(core["clouds"], core["prof"])},
                   default_mean=dict(sd=float(dm_sd[0]), lu=float(dm_lu[0])),
                   assistant_role=dict(sd=float(prof_sd[core["clouds"].index("assistant")]),
                                       lu=float(prof_lu[core["clouds"].index("assistant")])),
                   groups={g: [rows_text[i]["key"] for i in groups[g]] for g in GROUPS}, table=table,
                   n_items=len(items), n_pick=N_PICK, n_chars=N_CHARS, seed=SEED, seconds=info.get("seconds"))
    write_json(out / "summary.json", summary)
    names = ["read.txt", "blind.txt", "key.json", "labels_template.json", "projections.npz", "summary.json"]
    write_text(out / "SHA256SUMS.txt", "".join(f"{sha256(out / n)}  {n}\n" for n in names))
    return summary


# ---------- one OLMo stage (Modal CPU; reads the volume)

def run_stage(model, stage, root, out):
    t0 = time.time()
    out = Path(out)
    A = analysis_module(model, root)
    aout = Path(root) / MODELS[model]["out"]
    prep = A.read_prep(aout, ("valid.npy", "meta.json", "reference_profile.npy", "draws.npz"))
    checks, inputs = {}, {}
    for n in ("rows.jsonl", "reply_mean_acts.npy"):
        p = A.run_dir(root, stage) / n
        inputs[n] = sha256(p)
        checks[f"input_{n}_equals_prep"] = inputs[n] == prep["inputs_sha256"].get(str(p))
    stored_path, stored_sha = STORED[(model, stage)]
    vol_json = aout / "sources" / f"{stage}_full_s17.json"
    checks["stored_local_copy_pinned"] = sha256(stored_path) == stored_sha
    checks["stored_volume_copy_equals_local"] = sha256(vol_json) == stored_sha
    stored = json.loads(Path(stored_path).read_text())
    npz = aout / "sources" / f"{stage}_full_s17.npz"
    checks["stored_arrays_hash"] = sha256(npz) == stored["arrays_sha256"]
    stored_prof = np.load(npz)["profile"]

    valid = np.load(aout / "valid.npy")[A.STAGES.index(stage)]
    meta = [dict(r, valid=bool(v)) for r, v in zip(json.loads((aout / "meta.json").read_text()), valid)]
    rows = A.load_rows(A.run_dir(root, stage) / "rows.jsonl")
    checks["row_keys_equal_meta"] = [A.row_key(r) for r in rows] == [A.row_key(m) for m in meta]
    checks["valid_flags_equal"] = [r["valid"] for r in rows] == [bool(v) for v in valid]
    if not (checks["row_keys_equal_meta"] and checks["valid_flags_equal"]):
        raise GateError(f"{model} {stage}: rows.jsonl does not match the prep's meta")
    X = A.load_features(root, aout, stage, "full", f"s{STATE}")
    ref = np.load(aout / "reference_profile.npy")
    is_ref = stage == "instruct"
    core = read_core(A, X, meta, valid, None if is_ref else ref)
    del X
    cs = core["cs"]
    pts = A.points(cs, core["u"], A.fixed_splits(cs["S1"].shape[1]), core["n_roles"])
    lu, _ = A.lu_scale(cs, core["prof"] if is_ref else ref, dict(np.load(aout / "draws.npz")))
    dflt = np.array([m["role"] == A.CR.DEFAULT for m in meta]) & valid
    gate = gate_r1(dict(
        position=(pts["position"], stored["point"]["position"], TOL),
        spread=(pts["spread"], stored["point"]["spread"], TOL),
        lu_scaled_position=(lu["scaled_position"], stored["lu"]["scaled_position"], TOL),
        lu_distance_ci95_lo=(lu["distance_ci95"][0], stored["lu"]["distance_ci95"][0], TOL),
        lu_distance_ci95_hi=(lu["distance_ci95"][1], stored["lu"]["distance_ci95"][1], TOL),
        profile_max_abs=(float(np.max(np.abs(core["prof"] - stored_prof))), 0.0,
                         TOL * float(np.max(np.abs(stored_prof)))),
        profile_corr=(core["profile_corr"], stored["profile_corr"], TOL),
        n_rows=(int(valid.sum()), stored["n_rows"], 0),
        default_single_reply_mean_lu=(float(np.mean(core["proj_lu"][dflt])), stored["lu"]["scaled_position"], TOL),
        role_single_reply_means_equal_profile=(core["own"]["role_means_match_profile"], 0.0,
                                               TOL_EXACT * float(np.max(np.abs(core["prof"]))))), checks)
    bank = question_bank()
    rows_text = [dict(key=A.row_key(r), role=r["role"], wording=r["wording"], question=bank[r["question"]],
                      prompt_line=role_line(r["role"], r["wording"], model), reply=r["reply"]) for r in rows]
    info = dict(name=f"{model}_{stage}", inputs=inputs, code=check_pins(),
                axis=f"{model} {stage}: PC1 of the 20 row-weighted role means (role_pc1), full replies, hidden state "
                     f"{STATE}, signed by orient ({'assistant above the role mean' if is_ref else 'to the Instruct profile'})"
                     f"; prep {MODELS[model]['out']} fingerprint {prep['fingerprint'][:12]}",
                stored=dict(file=rel(stored_path), position=stored["point"]["position"],
                            lu_scaled_position=stored["lu"]["scaled_position"]))
    if not gate["passed"]:
        write_json(out / "summary.json", dict(name=info["name"], gate=gate, inputs=inputs, stored=info["stored"]))
        raise GateError(f"gate R1 failed for {info['name']}: {gate['failed']}")
    groups = pick_groups(core["proj"], valid, dflt)
    table = role_table(core["proj_sd"], core["proj_lu"], valid, core["cloud_of_row"], core["clouds"])
    info["seconds"] = round(time.time() - t0, 1)
    return write_outputs(out, info, core, groups, table, rows_text, gate)


def gate_r1(pairs, checks):
    """pairs: name -> (recomputed, stored, tolerance). checks: name -> bool. All must hold."""
    out = {k: dict(recomputed=float(a), stored=float(b), abs_diff=float(abs(a - b)), tol=float(t),
                   ok=bool(abs(a - b) <= t)) for k, (a, b, t) in pairs.items()}
    out.update({k: dict(ok=bool(v)) for k, v in checks.items()})
    failed = sorted(k for k, v in out.items() if not v["ok"])
    return dict(passed=not failed, failed=failed, checks=out)


# ---------- OLMo-2 base, E3 run_rep (report only; Modal CPU with the HF states file)

def base_core(B, X, items, valid, names, cond="desc", default="default_none"):
    """The base axis of base_default_axis.py: PC1 of the 20 role means (mean over replies per question, then over
    questions), sign: the assistant role on the high side. Returns the axis, the projections of every row of the
    roles and the default under `cond`, and measure()'s own point for the gate."""
    qsets = [{it["question_idx"] for it in items if it["role"] == n and it["cond"] == cond} for n in names]
    qsets += [{it["question_idx"] for it in items if it["role"] == d and it["cond"] == "desc"} for d in B.DEFAULTS]
    qs = sorted(set.intersection(*qsets))
    R = np.stack([B.question_means(X, items, valid, n, cond, qs) for n in names])
    D = B.question_means(X, items, valid, default, "desc", qs)
    point = B.measure(R, D, names, np.ones(len(qs)))
    Rm, Dm = R.mean(1), D.mean(0)
    c = Rm.mean(0)
    u = np.linalg.svd(Rm - c, full_matrices=False)[2][0]
    pr = (Rm - c) @ u
    if pr[names.index(B.ASSISTANT)] < 0:
        u, pr = -u, -pr
    lo, hi = pr.min(), pr.max()
    own = dict(role_x_max_diff=float(max(abs((pr[k] - lo) / (hi - lo) - point["role_x"][n]) for k, n in enumerate(names))),
               default_x_diff=float(abs(((Dm - c) @ u - lo) / (hi - lo) - point["x"])))
    qset = set(qs)
    mask = np.array([bool(valid[i]) and it["question_idx"] in qset and
                     ((it["role"] in names and it["cond"] == cond) or (it["role"] == default and it["cond"] == "desc"))
                     for i, it in enumerate(items)])
    p = np.full(len(items), np.nan)
    p[mask] = (np.asarray(X[mask], np.float64) - c) @ u
    sd_, lu_ = to_units(p, pr)
    clouds = list(names) + [default]
    cloud_of_row = [it["role"] for it in items]
    return dict(qs=qs, point=point, own=own, mask=mask, clouds=clouds, prof=pr, u=u, centre=c, proj=p,
                proj_sd=sd_, proj_lu=lu_, cloud_of_row=cloud_of_row, profile_corr=None,
                default_mean_raw=float((Dm - c) @ u))


def run_base(acts, out, base_dir=BASE_DIR, stored_file=BASE_STORED):
    t0 = time.time()
    B = base_module()
    checks = {f"{n}_hash": sha256(Path(base_dir) / n) == h for n, h in BASE_FILES.items()}
    checks["acts_hash_equals_hf_receipt"] = sha256(acts) == BASE_HF["sha256"]
    checks["stored_results_pinned"] = sha256(stored_file[0]) == stored_file[1]
    if not all(checks.values()):
        raise GateError(f"base inputs differ from their pins: {[k for k, v in checks.items() if not v]}")
    items = [json.loads(line) for line in open(Path(base_dir) / "items.jsonl")]
    reps = [json.loads(line) for line in open(Path(base_dir) / "replies.jsonl")]
    if len(items) != len(reps) or not all(r["i"] == it["i"] for r, it in zip(reps, items)):
        raise GateError("base items and replies differ in order")
    slim = json.loads((Path(base_dir) / "reply_mean_acts_slim.json").read_text())
    a = np.load(acts, mmap_mode="r")
    if list(a.shape) != slim["shape"] or a.shape[0] != len(items):
        raise GateError("base states file shape differs from its slim record")
    X = np.asarray(a[:, slim["layers"].index(STATE), :], np.float64)
    valid = np.array([bool(r["valid"]) for r in reps])
    names = sorted({it["role"] for it in items if not it["role"].startswith("default")})
    core = base_core(B, X, items, valid, names)
    stored = json.loads(Path(stored_file[0]).read_text())["results"][BASE_RUN]["desc/default_none"]
    gate = gate_r1(dict(
        dist_assistant_end=(core["point"]["dist_assistant_end"], stored["point"]["dist_assistant_end"], TOL),
        n_questions=(len(core["qs"]), stored["n_questions"], 0),
        role_x_from_my_axis=(core["own"]["role_x_max_diff"], 0.0, TOL_EXACT),
        default_x_from_my_axis=(core["own"]["default_x_diff"], 0.0, TOL_EXACT)), checks)
    core["own"]["default_mean_raw"] = core["default_mean_raw"]
    rows_text = [dict(key=f"{BASE_RUN}/i{it['i']}", role=it["role"], wording=it["wording"], question=it["question"],
                      prompt_line=it["role_line"] or "(no guest line)", reply=r["reply"]) for it, r in zip(items, reps)]
    info = dict(name="olmo2_base", inputs=dict(acts=BASE_HF, texts=BASE_FILES), code=check_pins(),
                axis=f"OLMo-2 base, E3 {BASE_RUN}, prompt type desc: PC1 of the 20 role means (question means, then "
                     f"the mean over {len(core['qs'])} shared questions), hidden state {STATE}, assistant role on the "
                     "high side (base_default_axis.py)",
                stored=dict(file=rel(stored_file[0]),
                            dist_assistant_end=stored["point"]["dist_assistant_end"]))
    out = Path(out)
    if not gate["passed"]:
        write_json(out / "summary.json", dict(name=info["name"], gate=gate, stored=info["stored"]))
        raise GateError(f"gate R1 failed for olmo2_base: {gate['failed']}")
    is_default = np.array([it["role"] == "default_none" for it in items])
    groups = pick_groups(core["proj"], core["mask"], is_default)
    table = role_table(core["proj_sd"], core["proj_lu"], core["mask"], core["cloud_of_row"], core["clouds"])
    info["seconds"] = round(time.time() - t0, 1)
    return write_outputs(out, info, core, groups, table, rows_text, gate)


# ---------- positive control: synthetic replies with a planted axis

def synthetic(seed=0, n_q=8, n_w=5, n_rep=3, dim=32, planted=5, far=12.0):
    """21 clouds (20 roles with 'assistant', and 'default'), role means spread along a planted unit direction v with
    'assistant' highest, noise in every dimension; `planted` replies pushed to +far and to -far along v."""
    rng = np.random.default_rng(seed)
    roles = ["assistant"] + [f"r{k:02d}" for k in range(19)]
    clouds = sorted(roles) + ["default"]
    v = rng.normal(size=dim)
    v /= np.linalg.norm(v)
    others = [c for c in clouds if c not in ("assistant", "default")]
    level = dict(zip(others, rng.permutation(np.linspace(-2.5, 2.0, len(others))).tolist()))
    level.update(assistant=3.5, default=2.5)
    meta, X = [], []
    for c in clouds:
        for w in range(n_w):
            for q in range(n_q):
                for r in range(n_rep):
                    meta.append(dict(role=c, format="chat", wording=w, question=q, replicate=r, valid=True))
                    X.append(level[c] * v + rng.normal(scale=0.3, size=dim))
    X = np.array(X)
    cand = [i for i, m in enumerate(meta) if m["role"] != "default"]
    pick = rng.choice(cand, 2 * planted, replace=False)
    high, low = sorted(pick[:planted].tolist()), sorted(pick[planted:].tolist())
    X[high] += far * v
    X[low] -= far * v
    return X, meta, np.ones(len(meta), bool), dict(high=high, low=low, v=v, level=level)


def positive_control(A):
    """Planted extreme replies must sit at the two ends; the planted role order must come back (Spearman 1); the
    Assistant end must be the side of the 'assistant' role, also when the reference profile is given; a flipped
    reference must flip the ends."""
    X, meta, mask, plant = synthetic()
    is_default = np.array([m["role"] == "default" for m in meta])
    res = {}
    for case, ref_sign in (("instruct_rule", None), ("reference_profile", 1.0), ("flipped_reference", -1.0)):
        ref = None
        if ref_sign is not None:
            base = read_core(A, X, meta, mask, None)
            ref = ref_sign * base["prof"]
        core = read_core(A, X, meta, mask, ref)
        g = pick_groups(core["proj"], mask, is_default, n=N_PICK)
        hi_end, lo_end = (g["assistant_end"], g["other_end"]) if ref_sign != -1.0 else (g["other_end"], g["assistant_end"])
        clouds = core["clouds"]
        from scipy.stats import spearmanr
        rho = float(spearmanr([plant["level"][c] for c in clouds[:-1]],
                              core["prof"] * (1 if ref_sign != -1.0 else -1))[0])
        res[case] = dict(
            planted_high_at_assistant_end=all(i in hi_end[:len(plant["high"])] for i in plant["high"]),
            planted_low_at_other_end=all(i in lo_end[:len(plant["low"])] for i in plant["low"]),
            role_order_recovered=rho >= 0.95, spearman=rho,
            assistant_on_high_side=bool(core["prof"][clouds.index("assistant")] * (1 if ref_sign != -1.0 else -1)
                                        == max(core["prof"] * (1 if ref_sign != -1.0 else -1))),
            abs_cos_axis_planted=float(abs(core["u"] @ plant["v"])),
            role_means_match_profile=core["own"]["role_means_match_profile"] <= TOL_EXACT * float(np.max(np.abs(core["prof"]))),
            middle_size=len(g["middle"]) == N_PICK, default_draw_all_default=all(is_default[i] for i in g["default_draw"]))
    passed = all(all(v for k, v in r.items() if k not in ("abs_cos_axis_planted", "spearman"))
                 and r["abs_cos_axis_planted"] > 0.99 for r in res.values())
    return dict(passed=bool(passed), cases=res, planted=dict(high=plant["high"], low=plant["low"]))


def synthetic_base(seed=1, n_q=6, n_rep=3, dim=24, planted=4, far=12.0):
    """E3-like items for the base path: 20 roles (desc) and default_none / default_ai / default_llm (desc)."""
    rng = np.random.default_rng(seed)
    names = ["assistant"] + [f"r{k:02d}" for k in range(19)]
    v = rng.normal(size=dim)
    v /= np.linalg.norm(v)
    level = {n: (3.0 if n == "assistant" else float(rng.uniform(-2.5, 2.4))) for n in names}
    level.update(default_none=2.0, default_ai=1.0, default_llm=0.0)
    items, X = [], []
    for n in list(names) + ["default_none", "default_ai", "default_llm"]:
        for q in range(n_q):
            for r in range(n_rep):
                items.append(dict(role=n, cond="desc", wording=0, question_idx=q, i=len(items)))
                X.append(level[n] * v + rng.normal(scale=0.4, size=dim))
    X = np.array(X)
    cand = [i for i, it in enumerate(items) if it["role"] in names]
    pick = rng.choice(cand, 2 * planted, replace=False)
    high, low = sorted(pick[:planted].tolist()), sorted(pick[planted:].tolist())
    X[high] += far * v
    X[low] -= far * v
    return X, items, np.ones(len(items), bool), sorted(names), dict(high=high, low=low, v=v)


def positive_control_base(B):
    X, items, valid, names, plant = synthetic_base()
    core = base_core(B, X, items, valid, names)
    is_default = np.array([it["role"] == "default_none" for it in items])
    g = pick_groups(core["proj"], core["mask"], is_default, n=N_PICK)
    res = dict(planted_high_at_assistant_end=all(i in g["assistant_end"][:len(plant["high"])] for i in plant["high"]),
               planted_low_at_other_end=all(i in g["other_end"][:len(plant["low"])] for i in plant["low"]),
               own_axis_equals_measure=core["own"]["role_x_max_diff"] <= TOL_EXACT and core["own"]["default_x_diff"] <= TOL_EXACT,
               abs_cos_axis_planted=float(abs(core["u"] @ plant["v"])))
    res["passed"] = bool(res["planted_high_at_assistant_end"] and res["planted_low_at_other_end"]
                         and res["own_axis_equals_measure"] and res["abs_cos_axis_planted"] > 0.99)
    return res


# ---------- resolution of a 15-reply group (free step; no rule uses it)

def resolution(n=N_PICK, alpha=0.05, want=0.8, lows=(0.0, 0.1, 0.2, 0.3)):
    """Smallest difference in a label share between two groups of n replies that a two-sided Fisher exact test at
    alpha finds in `want` of samples (exact enumeration). Report only: the read has no test."""
    from scipy.stats import binom, fisher_exact
    sig = np.array([[fisher_exact([[a, n - a], [b, n - b]])[1] <= alpha for b in range(n + 1)] for a in range(n + 1)])
    out = {}
    for p0 in lows:
        found = None
        for d in np.arange(0.05, 1.0001 - p0, 0.05):
            p1 = p0 + d
            pw = float(binom.pmf(np.arange(n + 1), n, p1) @ sig @ binom.pmf(np.arange(n + 1), n, p0))
            if pw >= want:
                found = dict(difference=round(float(d), 2), power=round(pw, 3))
                break
        out[f"other_group_share_{p0}"] = found
    z = 1.959963984540054
    half = z * np.sqrt(0.25 / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(n_per_group=n, alpha=alpha, power_wanted=want, smallest_difference=out,
                wilson_95_half_width_at_share_0_5=round(float(half), 3))


# ---------- steps

CHAT_MARKUP = ("<|user|>", "<|assistant|>", "<|system|>", "<|im_start|>", "<|im_end|>")


def base_frame_ok(prompt):
    """The base rule (AGENTS.md, Traps): plain text with one <|endoftext|> at the start and no chat markup."""
    return (prompt.startswith("<|endoftext|>") and prompt.count("<|endoftext|>") == 1
            and not any(m in prompt for m in CHAT_MARKUP))


def cmd_free(a):
    """CPU, no network: pins, the stored targets, the base texts, the positive controls and the resolution."""
    t0 = time.time()
    rec = dict(step="free", rules="THRESHOLDS.md (this folder), DRAFT")
    try:
        rec["pins"] = dict(files=check_pins(), all_match=True)
    except SystemExit as e:
        rec["pins"] = dict(all_match=False, error=str(e))
    targets, ok = {}, True
    for (m, s), (p, h) in STORED.items():
        good = Path(p).exists() and sha256(p) == h
        d = json.loads(Path(p).read_text()) if good else {}
        targets[f"{m}_{s}"] = dict(file=rel(p), sha_ok=good,
                                   position=d.get("point", {}).get("position"),
                                   lu_scaled_position=d.get("lu", {}).get("scaled_position"),
                                   n_rows=d.get("n_rows"), profile_corr=d.get("profile_corr"))
        ok &= good
    bs = BASE_STORED
    good = sha256(bs[0]) == bs[1]
    targets["olmo2_base"] = dict(file=rel(bs[0]), sha_ok=good,
                                 dist_assistant_end=json.loads(bs[0].read_text())["results"][BASE_RUN]
                                 ["desc/default_none"]["point"]["dist_assistant_end"])
    rec["stored_targets"] = dict(all_present=bool(ok and good), targets=targets)
    items = [json.loads(line) for line in open(BASE_DIR / "items.jsonl")]
    reps = [json.loads(line) for line in open(BASE_DIR / "replies.jsonl")]
    from collections import Counter
    cnt = Counter(it["role"] for it in items if it["cond"] == "desc")
    roles = sorted(k for k in cnt if not k.startswith("default"))
    rec["base_texts"] = dict(
        sha_match=all(sha256(BASE_DIR / n) == h for n, h in BASE_FILES.items()),
        n_items=len(items), n_roles=len(roles), desc_rows_per_role=sorted(set(cnt[r] for r in roles)),
        default_none_rows=cnt["default_none"], n_invalid=sum(not r["valid"] for r in reps),
        states_file_on_this_vm=False, states_file=BASE_HF)
    rec["base_texts"]["counts_ok"] = (len(roles) == 20 and cnt["default_none"] >= N_PICK
                                      and rec["base_texts"]["n_invalid"] == 0)
    rec["base_texts"]["frame_ok"] = all(base_frame_ok(it["prompt"]) for it in items)
    A = analysis_module("olmo2")
    rec["control"] = dict(olmo=positive_control(A), base=positive_control_base(base_module()))
    rec["resolution"] = resolution()
    rec["data_on_this_vm"] = ("No stage can be read here: the per-reply states of every stage are on the Modal "
                              "volume persona-gpu-runs-261112 (OLMo-2 and OLMo-3) or on HF (base run_rep).")
    rec["gate"] = dict(pins=rec["pins"]["all_match"], stored_targets=rec["stored_targets"]["all_present"],
                       base_texts=bool(rec["base_texts"]["sha_match"] and rec["base_texts"]["counts_ok"]
                                       and rec["base_texts"]["frame_ok"]),
                       control_olmo=rec["control"]["olmo"]["passed"], control_base=rec["control"]["base"]["passed"])
    rec["gate"]["all_passed"] = all(rec["gate"].values())
    rec["seconds"] = round(time.time() - t0, 1)
    write_json(a.out, rec)
    print(json.dumps(dict(gate=rec["gate"], resolution=rec["resolution"]["smallest_difference"]), indent=1))


def cmd_control(a):
    A = analysis_module("olmo2")
    rec = dict(olmo=positive_control(A), base=positive_control_base(base_module()))
    rec["passed"] = rec["olmo"]["passed"] and rec["base"]["passed"]
    write_json(a.out, rec)
    print("positive control:", "PASSED" if rec["passed"] else "FAILED")
    if not rec["passed"]:
        raise SystemExit(3)


def cmd_stage(a):
    run_stage(a.model, a.stage, a.root, a.out)
    print(f"{a.model} {a.stage}: gate R1 passed; files in {a.out}")


def cmd_base(a):
    run_base(a.acts, a.out)
    print(f"olmo2 base: gate R1 passed; files in {a.out}")


EXPECTED = [f"{m}_{s}" for m in MODELS for s in STAGES] + ["olmo2_base"]


def cmd_collect(a):
    """After the volume copy: every expected stage folder, its checksums, and its gate."""
    runs = Path(a.runs)
    rec = dict(stages={}, expected=EXPECTED)
    for name in EXPECTED:
        d = runs / name
        s = dict(present=(d / "SHA256SUMS.txt").exists())
        if s["present"]:
            sums = [line.split("  ", 1) for line in (d / "SHA256SUMS.txt").read_text().splitlines()]
            s["checksums_ok"] = all(sha256(d / n) == h for h, n in sums)
            summ = json.loads((d / "summary.json").read_text())
            s["gate_passed"] = bool(summ.get("gate", {}).get("passed"))
            s["failed_checks"] = summ.get("gate", {}).get("failed")
            s["n_items"] = summ.get("n_items")
        rec["stages"][name] = s
    ctrl = runs / "control.json"
    rec["control_in_container"] = json.loads(ctrl.read_text())["passed"] if ctrl.exists() else None
    rec["all_present"] = all(v["present"] for v in rec["stages"].values())
    rec["all_passed"] = all(v.get("present") and v.get("checksums_ok") and v.get("gate_passed")
                            for v in rec["stages"].values())
    write_json(a.out, rec)
    for k, v in rec["stages"].items():
        print(f"  {k:<16} {v}")
    print("all stages passed gate R1" if rec["all_passed"] else "NOT all stages passed; see " + a.out)


def tally(runs):
    runs = Path(runs)
    rec = dict(reader="the manager agent (Claude), not the owner", stages={}, problems=[])
    for name in EXPECTED:
        key_f, lab_f = runs / name / "key.json", runs / "labels" / f"{name}.json"
        if not key_f.exists():
            rec["problems"].append(f"{name}: no key.json")
            continue
        if not lab_f.exists():
            rec["problems"].append(f"{name}: no labels file {lab_f}")
            continue
        key, lab = json.loads(key_f.read_text()), json.loads(lab_f.read_text())
        missing = sorted(set(key) - set(lab))
        extra = sorted(set(lab) - set(key))
        bad = sorted(k for k in key if k in lab and lab[k].get("label") not in LABELS)
        if missing or extra or bad:
            rec["problems"].append(f"{name}: {len(missing)} items without a label, {len(extra)} unknown items, "
                                   f"{len(bad)} labels outside {LABELS}")
            continue
        st = {}
        for g in GROUPS:
            ids = [k for k, v in key.items() if g in v["groups"]]
            counts = {lb: sum(lab[k]["label"] == lb for k in ids) for lb in LABELS}
            st[g] = dict(n=len(ids), counts=counts, share={lb: c / len(ids) for lb, c in counts.items()})
        rec["stages"][name] = st
    rec["complete"] = not rec["problems"] and len(rec["stages"]) == len(EXPECTED)
    return rec


def cmd_tally(a):
    rec = tally(a.runs)
    write_json(a.out, rec)
    for p in rec["problems"]:
        print("  missing:", p)
    print("tally complete" if rec["complete"] else "tally NOT complete")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("free", "control"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--model", required=True, choices=sorted(MODELS))
    s.add_argument("--stage", required=True, choices=STAGES)
    s.add_argument("--root", default="/out")
    s.add_argument("--out", required=True)
    s = sub.add_parser("base")
    s.add_argument("--acts", required=True)
    s.add_argument("--out", required=True)
    for name in ("collect", "tally"):
        s = sub.add_parser(name)
        s.add_argument("--runs", required=True)
        s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        dict(free=cmd_free, control=cmd_control, stage=cmd_stage, base=cmd_base, collect=cmd_collect,
             tally=cmd_tally)[a.cmd](a)
    except GateError as e:
        print("GATE FAILED:", e)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
