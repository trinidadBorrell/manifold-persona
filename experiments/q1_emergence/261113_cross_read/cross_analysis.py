"""Cross-read analysis (rules: THRESHOLDS.md). Every statistic comes from the own-reply analysis, unchanged
(../261112_stage_own_replies/analysis_v12.py, source_stats), with its reference profile, masks and 4,000 shared draws.

A cell is (writer, reader). The two stored cells (SS, DD) are recomputed from the stored states and must equal
results_v12.json (check G2). The two new cells (DS, SD) come from cross_read.py.

  cell     one (cell, view, state): the statistics and their draws
  combine  the checks G2 to G4, the writer and reader effects, and the reading
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
CELLS = {"SS": ("sft", "sft"), "DS": ("dpo", "sft"), "SD": ("sft", "dpo"), "DD": ("dpo", "dpo")}  # name: (writer, reader)
PRIMARY = ("full", 17, "lu")
JOBS = [(c, v, 17) for v in ("full", "first16") for c in CELLS] + [(c, "full", s) for s in (9, 23) for c in CELLS]
MEASURES = ("lu", "position", "spread")
V12, OUT = "analysis_v12b", "cross_read/analysis"
ARTIFACTS = ("mask_first16.npy", "valid.npy", "meta.json", "reference_profile.npy", "draws.npz")
CONF, G2_TOL, PROFILE_FLOOR, N_ROWS = 95.0, 1e-6, 0.5, 21000


def analysis():
    if "analysis_v12" in sys.modules:
        return sys.modules["analysis_v12"]
    spec = importlib.util.spec_from_file_location("analysis_v12", Q / "261112_stage_own_replies/analysis_v12.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["analysis_v12"] = mod
    spec.loader.exec_module(mod)
    return mod


def cell_name(cell, view, state):
    return f"{cell}_{view}_s{state}"


def cross_dir(root, writer, reader):
    return Path(root) / "cross_read/full" / f"{writer}_text__{reader}_reader"


def features(root, A, meta0, writer, reader, view, state):
    """[rows, dim] float64. A stored cell reads the own-reply inputs; a new cell reads cross_read.py's output,
    checked against its SHA256SUMS.txt and against the row keys of the analysis."""
    if writer == reader:
        return A.load_features(root, Path(root) / V12, writer, view, f"s{state}"), None
    d = cross_dir(root, writer, reader)
    man = json.loads((d / "manifest.json").read_text())
    if (man["writer"], man["reader"], man["limit"], man["n_rows"]) != (writer, reader, 0, len(meta0)):
        raise RuntimeError(f"{d}: not the full {writer}-text, {reader}-reader cell")
    name = f"{'first16' if view == 'first16' else 'full'}_acts.npy"
    sums = dict(reversed(line.split("  ", 1)) for line in (d / "SHA256SUMS.txt").read_text().splitlines())
    if A.sha256(d / name) != sums[name] or A.sha256(d / "keys.json") != sums["keys.json"]:
        raise RuntimeError(f"{d}: files differ from SHA256SUMS.txt")
    kj = json.loads((d / "keys.json").read_text())
    keys = [A.row_key(r) for r in meta0]
    if kj["row_index"] != list(range(len(keys))) or kj["keys"] != keys:
        raise RuntimeError(f"{d}: keys.json differs from the analysis rows")
    arr = np.load(d / name, mmap_mode="r")
    return np.asarray(arr[:, man["states"].index(state), :], np.float64), dict(code=man["code"], sha256=sums[name])


def cell(root, cell_id, view, state):
    A = analysis()
    out12 = Path(root) / V12
    prep = A.read_prep(out12, ARTIFACTS)
    writer, reader = CELLS[cell_id]
    valid = np.load(out12 / "valid.npy")[A.STAGES.index(writer)]
    meta0 = json.loads((out12 / "meta.json").read_text())
    meta = [dict(r, valid=bool(v)) for r, v in zip(meta0, valid)]
    if view == "full":
        mask = valid
    else:
        if not prep["first16"]["support"]["passed"]:
            raise RuntimeError("first16 support failed in the own-reply prep")
        mask = valid & np.load(out12 / "mask_first16.npy")
    ref = np.load(out12 / "reference_profile.npy")
    draws = dict(np.load(out12 / "draws.npz"))
    X, src = features(root, A, meta0, writer, reader, view, state)
    rec, arrays = A.source_stats(X, meta, mask, ref, draws, map_check=False)
    name = cell_name(cell_id, view, state)
    dest = Path(root) / OUT / "cells"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / f"{name}.npz", lu=arrays["lu_distance"], position=arrays["position"], spread=arrays["spread"],
             profile=arrays["profile"])
    rec.update(cell=cell_id, writer=writer, reader=reader, view=view, state=state, cross_source=src,
               prep_fingerprint=prep["fingerprint"], analysis_code=A.code_hashes())
    A.write_json(dest / f"{name}.json", rec)
    return dict(cell=name, lu=rec["lu"]["distance_to_nearer_end"], dropped_draws=rec["dropped_draws"])


# ---------- effects and readings (pure numpy) ----------

def effects(d):
    """d: {SS, DS, SD, DD} -> numbers or arrays, named (writer, reader). Writer + reader = the own-reply difference."""
    return dict(writer=0.5 * ((d["SS"] - d["DS"]) + (d["SD"] - d["DD"])),
                reader=0.5 * ((d["SS"] - d["SD"]) + (d["DS"] - d["DD"])),
                interaction=(d["SS"] - d["DS"]) - (d["SD"] - d["DD"]),
                own=d["SS"] - d["DD"])


def interval(v, conf=CONF):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [(100 - conf) / 2, 100 - (100 - conf) / 2])
    return [float(lo), float(hi)]


def excludes_0(iv):
    return iv[0] > 0 or iv[1] < 0


def reading(writer_iv, reader_iv):
    w, r = excludes_0(writer_iv), excludes_0(reader_iv)
    return {(True, False): "follows the writer", (False, True): "follows the reader", (True, True): "both",
            (False, False): "not resolved"}[(w, r)]


def effect_table(points, draws):
    """points: {cell: float}; draws: {cell: array}. Draws that are not finite in all four cells are dropped."""
    ok = np.logical_and.reduce([np.isfinite(draws[c]) for c in CELLS])
    pe, de = effects(points), effects({c: draws[c][ok] for c in CELLS})
    out = {k: dict(point=float(pe[k]), ci95=interval(de[k])) for k in pe}
    for k in out:
        out[k]["excludes_0"] = excludes_0(out[k]["ci95"])
    out["n_draws"] = int(ok.sum())
    out["reading"] = reading(out["writer"]["ci95"], out["reader"]["ci95"])
    return out


POINT = {"lu": lambda r: r["lu"]["distance_to_nearer_end"], "position": lambda r: r["point"]["position"],
         "spread": lambda r: r["point"]["spread"]}


def combine(root):
    A = analysis()
    root = Path(root)
    cells_dir = root / OUT / "cells"
    recs, arrs = {}, {}
    for c, v, s in JOBS:
        n = cell_name(c, v, s)
        recs[n] = json.loads((cells_dir / f"{n}.json").read_text())
        arrs[n] = dict(np.load(cells_dir / f"{n}.npz"))
    prep = A.read_prep(root / V12, ARTIFACTS)
    stale = [n for n, r in recs.items() if r["prep_fingerprint"] != prep["fingerprint"] or r["analysis_code"] != A.code_hashes()]

    v12 = json.loads((root / V12 / "results_v12.json").read_text())["report_only"]["sources"]
    g2 = {}
    for c in ("SS", "DD"):
        stage = CELLS[c][0]
        for view in ("full", "first16"):
            r, old = recs[cell_name(c, view, 17)], v12[f"{stage}_{view}_s17"]
            diffs = dict(lu=abs(r["lu"]["distance_to_nearer_end"] - old["lu"]["distance_to_nearer_end"]),
                         position=abs(r["point"]["position"] - old["position"]["point"]),
                         spread=abs(r["point"]["spread"] - old["spread"]["point"]))
            g2[f"{stage}_{view}_s17"] = dict(max_abs_diff=max(diffs.values()), passed=max(diffs.values()) <= G2_TOL)
    g3 = {}
    for c in ("DS", "SD"):
        man = json.loads((cross_dir(root, *CELLS[c]) / "manifest.json").read_text())
        g3[c] = dict(n_rows=man["n_rows"], n_finite_rows=man["n_finite_rows"],
                     passed=man["n_rows"] == N_ROWS and man["limit"] == 0)
    g4 = {n: dict(profile_corr=r["profile_corr"], passed=r["profile_corr"] >= PROFILE_FLOOR) for n, r in recs.items()}
    gates = dict(G2=dict(cells=g2, passed=all(x["passed"] for x in g2.values())),
                 G3=dict(cells=g3, passed=all(x["passed"] for x in g3.values())),
                 G4=dict(cells=g4, passed=all(x["passed"] for x in g4.values())),
                 same_prep_and_code=dict(stale=stale, passed=not stale))
    gates["passed"] = all(g["passed"] for g in gates.values())

    table = {n: dict(writer=r["writer"], reader=r["reader"], view=r["view"], state=r["state"], n_rows=r["n_rows"],
                     lu_distance=r["lu"]["distance_to_nearer_end"], lu_ci95=r["lu"]["distance_ci95"],
                     lu_scaled_position=r["lu"]["scaled_position"], outside_role_range=r["lu"]["outside_role_range"],
                     position_role_sd=r["point"]["position"], spread_log_ratio=r["point"]["spread"],
                     profile_corr=r["profile_corr"], pc1_share=r["pc1_share"], dropped_draws=r["dropped_draws"],
                     nonfinite_draws=r["nonfinite_draws"]) for n, r in recs.items()}
    eff = {}
    for view, state in sorted({(v, s) for _, v, s in JOBS}):
        key = f"{view}_s{state}"
        eff[key] = {}
        for m in MEASURES:
            points = {c: POINT[m](recs[cell_name(c, view, state)]) for c in CELLS}
            draws = {c: arrs[cell_name(c, view, state)][m] for c in CELLS}
            eff[key][m] = effect_table(points, draws)
    pv, ps, pm = PRIMARY
    primary = eff[f"{pv}_s{ps}"][pm]
    res = dict(rules="THRESHOLDS.md v1.0, approved 13/11/2026", cells_are="(writer, reader): SS, DS, SD, DD",
               primary=dict(view=pv, state=ps, measure="Lu 0-1 distance to the nearer end",
                            reading=primary["reading"] if gates["passed"] else "no reading: a check failed",
                            writer=primary["writer"], reader=primary["reader"], interaction=primary["interaction"],
                            own=primary["own"], n_draws=primary["n_draws"]),
               gates=gates, cells=table, effects=eff, report_only="every effect table except the primary one",
               code=dict(cross_analysis_py=A.sha256(Path(__file__)), **A.code_hashes()))
    A.write_json(root / OUT / "results.json", res)
    return res
