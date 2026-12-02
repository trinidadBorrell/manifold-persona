"""Analysis of the cross-read with no role prompt (rules: THRESHOLDS.md). The statistics are the own-reply analysis's
(../261112_stage_own_replies/analysis_v12.py, source_stats), unchanged. The effects, intervals and cell names come from
the cross-read (../261113_cross_read/cross_analysis.py), unchanged.

R0 is the reader effect with no role prompt. R1 is the reader effect of the cross-read, read from its saved draws.
Both use the same 4,000 draws, so D = R1 - R0 is a paired difference.

  cell     one (cell, view, state): the statistics and their draws
  combine  the checks, R0, R1, D and the reading
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
OUT, FULL, OLD = "cross_read_no_role_prompt/analysis", "cross_read_no_role_prompt/full", "cross_read/analysis"
FRAME = "chat template, user question only, no system message"
PROFILE_FLOOR, N_ROWS, N_UNCHANGED = 0.5, 21000, 200


def cross():
    if "cross_analysis" in sys.modules:
        return sys.modules["cross_analysis"]
    spec = importlib.util.spec_from_file_location("cross_analysis", Q / "261113_cross_read/cross_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cross_analysis"] = mod
    spec.loader.exec_module(mod)
    return mod


def cell_dir(root, writer, reader):
    return Path(root) / FULL / f"{writer}_text__{reader}_reader"


def features(root, A, meta0, writer, reader, view, state):
    """[rows, dim] float64 from noprompt_read.py's output, checked against its manifest, hashes and row keys."""
    d = cell_dir(root, writer, reader)
    man = json.loads((d / "manifest.json").read_text())
    want = dict(writer=writer, reader=reader, limit=0, n_rows=len(meta0), frame=FRAME, g0_passed=True)
    bad = {k: man.get(k) for k, v in want.items() if man.get(k) != v}
    if bad or (writer == reader and man["own_check_passed"] is not True):
        raise RuntimeError(f"{d}: not a full, checked no-role-prompt cell ({bad})")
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
    X = cross()
    A = X.analysis()
    out12 = Path(root) / X.V12
    prep = A.read_prep(out12, X.ARTIFACTS)
    writer, reader = X.CELLS[cell_id]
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
    Xf, src = features(root, A, meta0, writer, reader, view, state)
    rec, arrays = A.source_stats(Xf, meta, mask, ref, draws, map_check=False)
    name = X.cell_name(cell_id, view, state)
    dest = Path(root) / OUT / "cells"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / f"{name}.npz", lu=arrays["lu_distance"], position=arrays["position"], spread=arrays["spread"],
             profile=arrays["profile"])
    rec.update(cell=cell_id, writer=writer, reader=reader, view=view, state=state, source=src, frame=FRAME,
               prep_fingerprint=prep["fingerprint"], analysis_code=A.code_hashes())
    A.write_json(dest / f"{name}.json", rec)
    return dict(cell=name, lu=rec["lu"]["distance_to_nearer_end"], dropped_draws=rec["dropped_draws"])


# ---------- R0, R1, D and the reading (pure numpy) ----------

def reading(r0_iv, d_iv):
    """THRESHOLDS.md, 'Measure and readings'."""
    if r0_iv[1] < 0:
        return "reversed"
    above, d_excl = r0_iv[0] > 0, (d_iv[0] > 0 or d_iv[1] < 0)
    return {(True, False): "the reader effect does not need the role prompt",
            (True, True): "part of the reader effect needs the role prompt",
            (False, True): "the reader effect needs the role prompt",
            (False, False): "not resolved"}[(above, d_excl)]


def compare(X, points0, draws0, points1, draws1):
    """points*: {cell: float}; draws*: {cell: array}. 0 is no role prompt, 1 is the cross-read (role prompt)."""
    ok = np.logical_and.reduce([np.isfinite(d[c]) for d in (draws0, draws1) for c in X.CELLS])
    e0, e1 = X.effects({c: draws0[c][ok] for c in X.CELLS}), X.effects({c: draws1[c][ok] for c in X.CELLS})
    p0, p1 = X.effects(points0), X.effects(points1)
    out = {}
    for k in ("reader", "writer"):
        iv0, iv1, ivd = X.interval(e0[k]), X.interval(e1[k]), X.interval(e1[k] - e0[k])
        out[k] = dict(no_role_prompt=dict(point=float(p0[k]), ci95=iv0, excludes_0=X.excludes_0(iv0)),
                      role_prompt=dict(point=float(p1[k]), ci95=iv1, excludes_0=X.excludes_0(iv1)),
                      difference=dict(point=float(p1[k] - p0[k]), ci95=ivd, excludes_0=X.excludes_0(ivd)))
    out["n_draws"] = int(ok.sum())
    out["reading"] = reading(out["reader"]["no_role_prompt"]["ci95"], out["reader"]["difference"]["ci95"])
    return out


def combine(root):
    X = cross()
    A = X.analysis()
    root = Path(root)
    prep = A.read_prep(root / X.V12, X.ARTIFACTS)
    recs, arrs, old_recs, old_arrs = {}, {}, {}, {}
    for c, v, s in X.JOBS:
        n = X.cell_name(c, v, s)
        recs[n] = json.loads((root / OUT / "cells" / f"{n}.json").read_text())
        arrs[n] = dict(np.load(root / OUT / "cells" / f"{n}.npz"))
        old_recs[n] = json.loads((root / OLD / "cells" / f"{n}.json").read_text())
        old_arrs[n] = dict(np.load(root / OLD / "cells" / f"{n}.npz"))
    stale = [n for n, r in recs.items() if r["prep_fingerprint"] != prep["fingerprint"] or r["analysis_code"] != A.code_hashes()]
    old_stale = [n for n, r in old_recs.items() if r["prep_fingerprint"] != prep["fingerprint"]]

    g01, g3 = {}, {}
    for c, (writer, reader) in X.CELLS.items():
        d = cell_dir(root, writer, reader)
        man = json.loads((d / "manifest.json").read_text())
        g01[c] = dict(g0_passed=man["g0_passed"], n_questions=man["n_questions"], own_check_passed=man["own_check_passed"],
                      n_unchanged_rows=man["n_unchanged_rows"],
                      passed=man["g0_passed"] is True and man["n_questions"] == 40
                      and (writer != reader or (man["own_check_passed"] is True and man["n_unchanged_rows"] == N_UNCHANGED)))
        if writer == reader:
            chk = json.loads((d / "check.json").read_text())
            g01[c]["G1"] = {k: {m: v[m] for m in ("min_cos", "median_cos", "median_rel_norm")} for k, v in chk["cells"].items()}
        g3[c] = dict(n_rows=man["n_rows"], n_finite_rows=man["n_finite_rows"],
                     passed=man["n_rows"] == N_ROWS and man["limit"] == 0)
    g4 = {n: dict(profile_corr=r["profile_corr"], passed=r["profile_corr"] >= PROFILE_FLOOR) for n, r in recs.items()}
    gates = dict(G0_G1=dict(cells=g01, passed=all(x["passed"] for x in g01.values())),
                 G3=dict(cells=g3, passed=all(x["passed"] for x in g3.values())),
                 G4=dict(cells=g4, passed=all(x["passed"] for x in g4.values())),
                 same_prep_and_code=dict(stale=stale, cross_read_stale=old_stale, passed=not stale and not old_stale))
    gates["passed"] = all(g["passed"] for g in gates.values())

    table = {n: dict(writer=r["writer"], reader=r["reader"], view=r["view"], state=r["state"], n_rows=r["n_rows"],
                     lu_distance=r["lu"]["distance_to_nearer_end"], lu_ci95=r["lu"]["distance_ci95"],
                     lu_scaled_position=r["lu"]["scaled_position"], outside_role_range=r["lu"]["outside_role_range"],
                     position_role_sd=r["point"]["position"], spread_log_ratio=r["point"]["spread"],
                     profile_corr=r["profile_corr"], pc1_share=r["pc1_share"], dropped_draws=r["dropped_draws"],
                     nonfinite_draws=r["nonfinite_draws"],
                     with_role_prompt_lu_distance=old_recs[n]["lu"]["distance_to_nearer_end"]) for n, r in recs.items()}
    eff, cmp_ = {}, {}
    for view, state in sorted({(v, s) for _, v, s in X.JOBS}):
        key = f"{view}_s{state}"
        eff[key], cmp_[key] = {}, {}
        for m in X.MEASURES:
            names = {c: X.cell_name(c, view, state) for c in X.CELLS}
            p0 = {c: X.POINT[m](recs[n]) for c, n in names.items()}
            p1 = {c: X.POINT[m](old_recs[n]) for c, n in names.items()}
            d0 = {c: arrs[n][m] for c, n in names.items()}
            d1 = {c: old_arrs[n][m] for c, n in names.items()}
            eff[key][m] = X.effect_table(p0, d0)
            cmp_[key][m] = compare(X, p0, d0, p1, d1)
    pv, ps, pm = X.PRIMARY
    primary = cmp_[f"{pv}_s{ps}"][pm]
    old_primary = json.loads((root / OLD / "results.json").read_text())["primary"]
    r1_matches = abs(primary["reader"]["role_prompt"]["point"] - old_primary["reader"]["point"]) <= 1e-12
    gates["R1_equals_the_cross_read_result"] = dict(passed=bool(r1_matches))
    gates["passed"] = gates["passed"] and bool(r1_matches)
    res = dict(rules="THRESHOLDS.md v1.0, approved 13/11/2026", frame=FRAME,
               cells_are="(writer, reader): SS, DS, SD, DD",
               primary=dict(view=pv, state=ps, measure="Lu 0-1 distance to the nearer end",
                            reading=primary["reading"] if gates["passed"] else "no reading: a check failed",
                            R0=primary["reader"]["no_role_prompt"], R1=primary["reader"]["role_prompt"],
                            D=primary["reader"]["difference"], writer=primary["writer"], n_draws=primary["n_draws"]),
               gates=gates, cells=table, effects_no_role_prompt=eff, comparison_with_cross_read=cmp_,
               report_only="every table except the primary one",
               code=dict(noprompt_analysis_py=A.sha256(Path(__file__)),
                         cross_analysis_py=A.sha256(Q / "261113_cross_read/cross_analysis.py"), **A.code_hashes()))
    A.write_json(root / OUT / "results.json", res)
    return res
