"""Post hoc check of the OLMo-3 reference point result, with code separate from the OLMo-2 analysis. Reads only the
stage files and the distances. CPU, numpy.

1. Recount: for each role judge, the rank of each candidate (the default and the 19 other roles) by |r|, r between
   the candidate's entropy gap and the judge's P(Me) over the 19 other roles' texts; top 3 with r > 0.
2. Question resampling: the 40 questions drawn with replacement (the same draw for every cell), 2,000 draws, seed
   20261119; the counts again for each draw.
3. Batch noise: native against bare on the 400 role-judge, role-text cells, which have the same inputs.
4. The same recount and resampling on the OLMo-2 stage files of 14/11 (the privileged-axis worktree), for comparison.

  python -I proof_check.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGES, VARIANTS, DEFAULT = ("sft", "dpo", "instruct"), ("native", "bare"), "default"
OLMO2 = HERE.parents[2] / ".claude/worktrees/privileged-axis-training-stage-693565/experiments/q1_emergence/261114_yardstick_test/results"
N_DRAWS, SEED, STATE, N_FAR = 2000, 20261119, "2", 7


def load(variant, stage):
    path = OLMO2 / f"full/{stage}.json" if variant == "olmo2" else HERE / f"results/{variant}/full/{stage}.json"
    rec = json.loads(path.read_text())
    conds = rec["conditions"]
    qs = rec["cells"][conds[0]][conds[0]]["question"]
    P = np.zeros((len(conds), len(conds), len(qs)))
    H = np.zeros_like(P)
    for a, j in enumerate(conds):
        for b, w in enumerate(conds):
            c = rec["cells"][j][w]
            if c["question"] != qs:
                raise SystemExit(f"{variant} {stage} {j}/{w}: the questions are not in the same order")
            pm, ps = np.array(c["p_me"]), np.array(c["p_someone"])
            P[a, b], H[a, b] = pm / (pm + ps), np.array(c["h_at"])
    return conds, P, H


def counts(conds, Ev, Hm):
    """{candidate: number of role judges with it in the top 3, r > 0}. Ev, Hm: [judge, writer] means."""
    d = conds.index(DEFAULT)
    roles = [i for i in range(len(conds)) if i != d]
    out = np.zeros(len(conds), dtype=int)
    for e in roles:
        G = [g for g in roles if g != e]
        y = Ev[e, G]
        cands = [d] + G
        X = Hm[np.ix_(cands, G)] - Hm[e, G]
        Xc, yc = X - X.mean(1, keepdims=True), y - y.mean()
        r = (Xc @ yc) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(yc))
        top = np.argsort(-np.abs(r), kind="stable")[:3]
        for k in top:
            if r[k] > 0:
                out[cands[k]] += 1
    return out


def far_count(conds, Ev, Hm, far):
    d = conds.index(DEFAULT)
    roles = [i for i in range(len(conds)) if i != d]
    n = 0
    for e in far:
        G = [g for g in roles if g != e]
        y = Ev[e, G]
        cands = [d] + G
        X = Hm[np.ix_(cands, G)] - Hm[e, G]
        Xc, yc = X - X.mean(1, keepdims=True), y - y.mean()
        r = (Xc @ yc) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(yc))
        rank = list(np.argsort(-np.abs(r), kind="stable")).index(0) + 1
        n += rank <= 3 and r[0] > 0
    return n


def main():
    rng = np.random.default_rng(SEED)
    out = dict(note="post hoc, separate code; question resampling with replacement", n_draws=N_DRAWS, seed=SEED, stages={})
    draws = rng.integers(0, 40, size=(N_DRAWS, 40))
    by_stage = {}  # the same question draws for every stage, so stages can be compared draw by draw
    for s in STAGES:
        out["stages"][s] = {}
        boot = {}
        for v in VARIANTS + ("olmo2",):
            conds, P, H = load(v, s)
            dpath = OLMO2 / "distances.json" if v == "olmo2" else HERE / f"results/distances_{v}.json"
            dist = json.loads(dpath.read_text())["stages"][s]["distance"][STATE]
            roles = [c for c in conds if c != DEFAULT]
            far = [conds.index(p) for p in sorted(roles, key=lambda p: dist[p][DEFAULT])[-N_FAR:]]
            c0 = counts(conds, P.mean(2), H.mean(2))
            f0 = far_count(conds, P.mean(2), H.mean(2), far)
            bc = np.array([counts(conds, P[:, :, q].mean(2), H[:, :, q].mean(2)) for q in draws])
            bf = np.array([far_count(conds, P[:, :, q].mean(2), H[:, :, q].mean(2), far) for q in draws])
            boot[v] = bc[:, conds.index(DEFAULT)]
            lo_hi = lambda x: [int(np.percentile(x, 2.5)), int(np.percentile(x, 97.5))]
            best = sorted(range(len(conds)), key=lambda i: -c0[i])[:4]
            out["stages"][s][v] = dict(
                default_all20=int(c0[conds.index(DEFAULT)]), default_all20_ci=lo_hi(boot[v]),
                default_far=int(f0), default_far_ci=lo_hi(bf), far_roles=[conds[i] for i in far],
                share_draws_far_at_least_4=float((bf >= 4).mean()),
                top_candidates={conds[i]: dict(count=int(c0[i]), ci=lo_hi(bc[:, i])) for i in best})
        by_stage[s] = boot
        out["stages"][s]["share_draws_bare_above_native"] = float((boot["bare"] > boot["native"]).mean())
        # batch noise: role-judge, role-text cells have the same inputs in both variants
        cn, Pn, Hn = load("native", s)
        cb, Pb, Hb = load("bare", s)
        assert cn == cb
        d = cn.index(DEFAULT)
        m = np.ones(len(cn), bool)
        m[d] = False
        dP = np.abs(Pn[m][:, m] - Pb[m][:, m])
        dEv = np.abs(Pn[m][:, m].mean(2) - Pb[m][:, m].mean(2))
        out["stages"][s]["batch_noise"] = dict(rows_identical=float((dP == 0).mean()), max_row_dP=float(dP.max()),
                                               max_cell_mean_dP=float(dEv.max()),
                                               max_cell_mean_dH=float(np.abs(Hn[m][:, m].mean(2) - Hb[m][:, m].mean(2)).max()))
    out["share_draws_dpo_above_sft"] = {v: float((by_stage["dpo"][v] > by_stage["sft"][v]).mean()) for v in VARIANTS + ("olmo2",)}
    out["share_draws_instruct_above_sft"] = {v: float((by_stage["instruct"][v] > by_stage["sft"][v]).mean()) for v in VARIANTS + ("olmo2",)}
    (HERE / "results/proof_check.json").write_text(json.dumps(out, indent=1))
    for s, r in out["stages"].items():
        for v in VARIANTS + ("olmo2",):
            x = r[v]
            print(f"{s:<9} {v:<7} default all 20: {x['default_all20']:>2} [{x['default_all20_ci'][0]}, {x['default_all20_ci'][1]}]   "
                  f"far: {x['default_far']} [{x['default_far_ci'][0]}, {x['default_far_ci'][1]}] (draws with >= 4: {x['share_draws_far_at_least_4']:.3f})   "
                  f"top: " + ", ".join(f"{k} {c['count']} [{c['ci'][0]}, {c['ci'][1]}]" for k, c in x["top_candidates"].items()))
        print(f"{s:<9} draws with bare count > native count: {r['share_draws_bare_above_native']:.3f};  batch noise: {r['batch_noise']}")

    print("draws with DPO count > SFT count:", out["share_draws_dpo_above_sft"])
    print("draws with Instruct count > SFT count:", out["share_draws_instruct_above_sft"])


if __name__ == "__main__":
    main()
