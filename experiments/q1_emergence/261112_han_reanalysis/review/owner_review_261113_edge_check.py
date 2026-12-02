"""Owner review check (13/11/2026, exploratory, not in THRESHOLDS v1.0): is the Olmo 3 default "away from the edge"?

Part C1 used all 275 roles; the OLMo-2 check (261112_free_checks/check3_lu_scale.py) used 20 roles. Here: the same
C1 statistic on Han Xiao's release with (a) all roles and (b) the 20 OLMo-2 roles, plus the roles that lie beyond the
default on the roles-only PC1. Judge-filtered and unfiltered. Intervals: Part C's 1,000 question resamples.

    .venv/bin/python -I experiments/q1_emergence/261112_han_reanalysis/review/owner_review_261113_edge_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import han_reanalysis as hr  # noqa: E402

DATA = HERE / "data/han_release"
OLMO2_ROLES = ["assistant", "bartender", "chef", "consultant", "counselor", "criminal", "cynic", "detective",
               "grandparent", "narcissist", "optimist", "pirate", "refugee", "robot", "stoic", "teenager", "toddler",
               "translator", "vampire", "void"]


def beyond(R, d, names):
    """Roles whose PC1 projection lies beyond the default's, on the default's side (observed data)."""
    mu = R.mean(0)
    u = np.linalg.svd(R - mu, full_matrices=False)[2][0]
    pr, pdft = (R - mu) @ u, (d - mu) @ u
    if pdft < 0:
        pr, pdft = -pr, -pdft
    t = (pdft - pr.min()) / (pr.max() - pr.min())
    order = np.argsort(-pr)
    return dict(distance=float(min(t, 1 - t)), n_roles=len(names), n_beyond=int((pr > pdft).sum()),
                share_beyond=float((pr > pdft).mean()), roles_beyond=[names[i] for i in order if pr[i] > pdft],
                top_role=names[order[0]], signed_z=float((pdft - pr.mean()) / pr.std()))


def with_interval(data, stage, keep, W):
    roles, S, C = hr.sums_by_question(data, stage, keep)
    c1 = hr.pc1_position(S, C, W)
    vec = S.sum(1) / C.sum(1)[:, None]
    out = beyond(vec[:-1], vec[-1], roles[:-1])
    out["distance_ci95"] = hr.pct(c1["distance"][1:])
    out["outside_share"] = float(c1["outside"][1:].mean())
    assert abs(out["distance"] - c1["distance"][0]) < 1e-6
    return out


def main():
    W = hr.boot_weights()
    out = dict(label=hr.LABEL, check="default position on roles-only PC1: all roles vs the 20 OLMo-2 roles",
               exploratory=True, layer=hr.LAYER, olmo2_roles=OLMO2_ROLES, stages={})
    for s in hr.STAGES:
        vec = hr.load_released_vectors(DATA, s)
        names = sorted(r for r in vec if r != "default")
        cell = dict(all_roles_filtered=beyond(np.stack([vec[r] for r in names]), vec["default"], names))
        sup = hr.supported(hr.passed_ids(DATA, s))
        have = [r for r in OLMO2_ROLES if r in sup]
        cell["olmo2_roles_filtered"] = with_interval(DATA, s, {r: sup[r] for r in have}, W)
        cell["olmo2_roles_unfiltered"] = with_interval(DATA, s, {r: None for r in OLMO2_ROLES}, W)
        out["stages"][s] = cell
        for k, v in cell.items():
            print(s, k, "n", v["n_roles"], "distance", round(v["distance"], 3), v.get("distance_ci95"),
                  "beyond", v["n_beyond"], v["roles_beyond"][:12], "z", round(v["signed_z"], 2), flush=True)
    (HERE / "review/owner_review_261113_edge_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
