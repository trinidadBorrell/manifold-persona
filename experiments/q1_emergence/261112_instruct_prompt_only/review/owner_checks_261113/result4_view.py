"""Result 4 view: per-draw and per-split values of D2 - M2 (states 17, 9, 23). Read-only, CPU."""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

Q1 = Path("/Users/brendon/persona-manifolds/manifold-persona/experiments/q1_emergence")
POD_A = Q1 / "261029_instruct_persona_map"
EXP = Q1 / "261112_instruct_prompt_only"
SAVED = [8, 9, 16, 17, 23, 24]
spec = importlib.util.spec_from_file_location("_poda_analysis", POD_A / "analysis.py")
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A); M = A.M

run = POD_A / "run_full"
manifest = json.loads((run / "manifest.json").read_text())
rows_r = [json.loads(l) for l in (run / "rows.jsonl").open()]
roles = [r for r in manifest["roles"] if r != "default"]
questions = sorted({r["question"] for r in rows_r})
acts_r = np.load(run / "reply_mean_acts.npy", mmap_mode="r")
c3 = np.load(EXP / "run_c3_full" / "c3_acts.npy")
keys = json.loads((EXP / "run_c3_full" / "c3_keys.json").read_text())
rows_c = [dict(role=k[0], format=k[1], wording=k[2], question=k[3], replicate=0, valid=True) for k in keys]
halves = A.make_halves(questions, n=50)
rr, W = M.make_draws(len(roles), len(questions), n=2000, seed=A.SEED)
out = {}
for st in (17, 9, 23):
    t = time.time()
    feats = {"R": (np.asarray(acts_r[:, st], dtype=np.float64), rows_r),
             "P": (np.asarray(c3[:, SAVED.index(st)], dtype=np.float64), rows_c)}
    sides = {k: M.build_sides(*A.cell_means(X, rows, roles, questions), halves) for k, (X, rows) in feats.items()}
    panel = A.map_panel(sides, rr, W, [("R", "R"), ("R", "P")], strict=True)
    diff = panel[("R", "R")]["r"] - panel[("R", "P")]["r"]
    # per-split values for the observed draw (draw 0), same steps as map_panel
    grams = {k: np.array([[s.grams(W[0:1]) for s in h] for h in v]) for k, v in sides.items()}
    unique, pos = np.unique(rr[0], return_inverse=True)
    i, j = np.triu_indices(len(rr[0]), 1)
    keep = rr[0, i] != rr[0, j]
    ranks = {}
    for k, v in grams.items():
        g = v[:, :, 0][..., unique, :][..., unique]
        g = g - g.mean(-1, keepdims=True) - g.mean(-2, keepdims=True) + g.mean((-1, -2), keepdims=True)
        n = np.sqrt(np.maximum(np.diagonal(g, axis1=-2, axis2=-1), 0))
        d = 1 - g / (n[..., :, None] * n[..., None, :])
        ranks[k] = rankdata(d[..., pos[i[keep]], pos[j[keep]]], axis=-1)
    d2 = M.corr(ranks["R"][:, 0], ranks["R"][:, 1])
    m2 = (M.corr(ranks["R"][:, 0], ranks["P"][:, 1]) + M.corr(ranks["P"][:, 0], ranks["R"][:, 1])) / 2
    out[st] = dict(point=float(diff[0]), lo=float(np.percentile(diff[1:], 2.5)), hi=float(np.percentile(diff[1:], 97.5)),
                   draws=int(len(diff) - 1), draws_at_or_below_0=int((diff[1:] <= 0).sum()), draw_min=float(diff[1:].min()),
                   observed_draw_is_identity=bool((rr[0] == np.arange(len(roles))).all() and np.allclose(W[0], W[0][0])),
                   splits=int(len(d2)), splits_D2_above_M2=int((d2 > m2).sum()),
                   split_diff_min=float((d2 - m2).min()), split_diff_max=float((d2 - m2).max()),
                   split_mean_D2=float(d2.mean()), split_mean_M2=float(m2.mean()), secs=round(time.time() - t, 1))
    print(st, json.dumps(out[st]), flush=True)
(Path(sys.argv[1]) / "result4_view.json").write_text(json.dumps(out, indent=1))
