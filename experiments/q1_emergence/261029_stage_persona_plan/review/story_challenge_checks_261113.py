"""Challenge checks for the draft story (13/11/2026, post hoc, report only, CPU, saved states only).

Run from the repo root:
    .venv/bin/python -I experiments/q1_emergence/261029_stage_persona_plan/review/story_challenge_checks_261113.py <out.json>
Uses 261112_free_checks/check_role_count.py loaders. Pod C readers (same Instruct text, frame F1) and pod A (Instruct, chat frame).
"""
import json
import sys
from pathlib import Path

import numpy as np

Q1 = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Q1 / "261112_free_checks"))
import check_role_count as C  # noqa: E402

SOURCES = ("podc:base", "podc:sft", "podc:dpo", "podc:instruct", "poda")


def pcs(R):
    c = R.mean(0)
    vt = np.linalg.svd(R - c, full_matrices=False)[2]
    return c, vt


def lu(R, d, k=0):
    """Distance of d to the nearer end of PC(k+1) of the role means R, 0-1 scale; signed scaled place; outside flag."""
    c, vt = pcs(R)
    u = vt[k]
    pr, pd = (R - c) @ u, (d - c) @ u
    x = (pd - pr.min()) / (pr.max() - pr.min())
    return float(min(x, 1 - x)), float(x), bool(x < 0 or x > 1), pr, pd


def one(source):
    X, rows = C.load(source)
    valid = np.array([r["valid"] for r in rows])
    limit = np.array([r["valid"] and r["limit"] for r in rows])
    cs = C.cell_sums(X, rows, valid)
    names = cs["clouds"]
    nq = cs["S1"].shape[1]
    w = np.ones(nq)
    M = C.means(cs, w)
    R, d = M[:-1], M[-1]
    out = {}

    # A. baseline and roles beyond the default
    dist, x, outside, pr, pd = lu(R, d)
    if x < 0.5:
        pr, pd = -pr, -pd
    beyond = [names[i] for i in np.argsort(-pr) if pr[i] > pd]
    out["A_baseline"] = dict(distance=dist, outside=outside, roles_beyond_default=beyond,
                             role_z_range=[float((pr.min() - pr.mean()) / pr.std(ddof=1)),
                                           float((pr.max() - pr.mean()) / pr.std(ddof=1))],
                             default_z=float((pd - pr.mean()) / pr.std(ddof=1)))

    # B. the default from one wording only (wording 0 has no system message)
    di = len(names) - 1
    per_w = {}
    for wi in range(cs["S1"].shape[2]):
        dw = cs["S1"][di, :, wi].sum(0) / cs["N"][di, :, wi].sum()
        per_w[str(wi)] = lu(R, dw)[0]
    out["B_default_by_wording"] = per_w

    # C. leave roles out
    loo = {}
    for i, n in enumerate(names[:-1]):
        keep = [j for j in range(len(names) - 1) if j != i]
        dd, xx, oo, _, _ = lu(R[keep], d)
        loo[n] = dict(distance=dd, outside=oo)
    vals = [v["distance"] for v in loo.values()]
    out["C_leave_one_role_out"] = dict(min=float(min(vals)), max=float(max(vals)),
                                       n_outside=int(sum(v["outside"] for v in loo.values())),
                                       largest=max(loo, key=lambda k: loo[k]["distance"]),
                                       drop_assistant=loo["assistant"], drop_toddler=loo["toddler"],
                                       drop_consultant=loo["consultant"])
    keep = [j for j, n in enumerate(names[:-1]) if n not in ("assistant", "consultant", "robot")]
    dd, xx, oo, _, _ = lu(R[keep], d)
    out["C_drop_assistant_consultant_robot"] = dict(distance=dd, scaled=xx, outside=oo)

    # D. only replies cut at the 128-token limit (equal token count)
    csl = C.cell_sums(X, rows, limit)
    nrows = {n: int(csl["N"][i].sum()) for i, n in enumerate(names)}
    Ml = np.stack([csl["S1"][i].sum((0, 1)) / max(csl["N"][i].sum(), 1) for i in range(len(names))])
    dd, xx, oo, prl, pdl = lu(Ml[:-1], Ml[-1])
    out["D_limit_rows_only"] = dict(distance=dd, outside=oo, min_rows_per_cloud=min(nrows.values()),
                                    rows_toddler=nrows["toddler"], rows_default=nrows[C.DEFAULT])

    # E. other components
    out["E_other_pcs"] = {f"pc{k + 1}": lu(R, d, k)[0] for k in range(5)}
    c, vt = pcs(R)
    var = ((R - c) @ vt.T).var(0)
    out["E_pc_variance_share"] = [float(v) for v in (var / var.sum())[:5]]

    # F. PC1 against the share of replies cut at the limit
    share = np.array([csl["N"][i].sum() / cs["N"][i].sum() for i in range(len(names) - 1)])
    out["F_pc1_vs_limit_share_r"] = float(np.corrcoef(pr, share)[0, 1])
    out["F_default_limit_share"] = float(csl["N"][di].sum() / cs["N"][di].sum())

    # G. spread: the default against every role
    s = C.spread(cs, w)
    lr = np.log(s[-1] / s[:-1])
    out["G_spread"] = dict(log_ratio_vs_median=float(np.log(s[-1] / np.median(s[:-1]))),
                           roles_with_larger_spread=[names[i] for i in range(len(names) - 1) if s[i] > s[-1]],
                           n_roles_with_larger_spread=int((s[:-1] > s[-1]).sum()),
                           log_ratio_min=float(lr.min()), log_ratio_max=float(lr.max()))
    sl = C.spread(csl, w)
    out["G_spread_limit_rows"] = dict(log_ratio_vs_median=float(np.log(sl[-1] / np.median(sl[:-1]))),
                                      n_roles_with_larger_spread=int((sl[:-1] > sl[-1]).sum()))

    # H. each role held out and treated as the default
    held = {}
    for i, n in enumerate(names[:-1]):
        keep = [j for j in range(len(names) - 1) if j != i]
        dd, xx, oo, _, _ = lu(R[keep], R[i])
        held[n] = dict(distance=0.0 if oo else dd, outside=oo)
    out["H_role_as_default"] = dict(
        n_within_default_distance=int(sum(v["distance"] <= dist for v in held.values())),
        n_outside=int(sum(v["outside"] for v in held.values())),
        roles_within=[n for n, v in held.items() if v["distance"] <= dist],
        median=float(np.median([v["distance"] for v in held.values()])))
    return out


def main():
    res = {}
    for s in SOURCES:
        res[s] = one(s)
        a = res[s]
        print(s, "| A", round(a["A_baseline"]["distance"], 3), a["A_baseline"]["roles_beyond_default"],
              "| B", {k: round(v, 3) for k, v in a["B_default_by_wording"].items()},
              "| C", round(a["C_leave_one_role_out"]["min"], 3), round(a["C_leave_one_role_out"]["max"], 3),
              a["C_leave_one_role_out"]["largest"], a["C_leave_one_role_out"]["n_outside"],
              "| D", round(a["D_limit_rows_only"]["distance"], 3), a["D_limit_rows_only"]["rows_toddler"],
              "| E", {k: round(v, 3) for k, v in a["E_other_pcs"].items()},
              "| F", round(a["F_pc1_vs_limit_share_r"], 2),
              "| G", round(a["G_spread"]["log_ratio_vs_median"], 3), a["G_spread"]["n_roles_with_larger_spread"],
              "| H", a["H_role_as_default"]["n_within_default_distance"], a["H_role_as_default"]["roles_within"],
              flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
