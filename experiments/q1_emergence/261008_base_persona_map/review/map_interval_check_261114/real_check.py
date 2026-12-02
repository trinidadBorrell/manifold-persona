"""Scratch check (read-only on the repo): reproduce the saved map interval and split the bootstrap shift by source."""
import sys, json, time
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))
import part2_analysis as P
from joblib import Parallel, delayed

def boot_variant(S, N, n_draws, seed, jobs, roles=True, questions=True):
    n_c, n_q, n_w = S.shape[:3]
    def one(k):
        rng = np.random.default_rng(seed + 11 + k)
        rr, qq = rng.integers(0, n_c, n_c), rng.integers(0, n_q, n_q)
        if not roles: rr = np.arange(n_c)
        if not questions: qq = np.arange(n_q)
        qmult = np.bincount(qq, minlength=n_q).astype(float)
        uq = np.where(qmult > 0)[0]
        hv = []
        for _ in range(P.N_SPLITS):
            qa = np.isin(np.arange(n_q), rng.choice(uq, len(uq) // 2, replace=False))
            wa = np.isin(np.arange(n_w), rng.choice(n_w, rng.choice([n_w // 2, n_w - n_w // 2]), replace=False))
            hv.append((qa, wa))
        uniq, pos = np.unique(rr, return_inverse=True)
        i, j = np.triu_indices(n_c, 1)
        keep = rr[i] != rr[j]
        return P.map_stat(S[uniq], N[uniq], hv, qmult=qmult, pairs=(pos[i[keep]], pos[j[keep]])), len(uq), len(uniq)
    out = Parallel(n_jobs=jobs, batch_size=4)(delayed(one)(k) for k in range(n_draws))
    return np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out])

def summ(a):
    return dict(mean=round(float(a.mean()), 4), median=round(float(np.median(a)), 4),
                p2_5=round(float(np.percentile(a, 2.5)), 4), p97_5=round(float(np.percentile(a, 97.5)), 4))

if __name__ == "__main__":
    n_full, n_var, jobs = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    out_path = Path(sys.argv[4])
    rows, X = P.load(EXP / "run_main")
    res = {}
    for cond in ("desc", "ex2"):
        idx = P.subset(rows, cond); sub = [rows[k] for k in idx]
        y = np.array([P.ROLES.index(r["role"]) for r in sub]); qn = np.array([r["question_idx"] for r in sub])
        wn = np.array([r["wording"] for r in sub])
        P.check_design(y, qn, wn)
        Xa = X[P.LAYER][idx]
        S, Nc = P.cell_sums(Xa, y, qn, wn, len(P.ROLES))
        halves = P.make_halves(y, qn, wn, np.random.default_rng(P.SEED + 3), P.N_SPLITS)
        r = P.map_stat(S, Nc, halves)
        t = time.time()
        full = P.map_boot(S, Nc, n_full, P.SEED, jobs)   # the production function, unchanged
        res[cond] = dict(r=r, production_boot=summ(full), n_full=n_full, secs=round(time.time() - t, 1))
        np.save(out_path.with_name(f"draws_{cond}_full.npy"), full)
        print(cond, "r", round(r, 4), "production boot", res[cond]["production_boot"], res[cond]["secs"], "s", flush=True)
        for name, kw in (("questions_only", dict(roles=False)), ("roles_only", dict(questions=False)),
                         ("neither_resampled_new_halves", dict(roles=False, questions=False))):
            d, nq, nr = boot_variant(S, Nc, n_var, P.SEED, jobs, **kw)
            res[cond][name] = dict(**summ(d), mean_distinct_q=float(nq.mean()), mean_distinct_roles=float(nr.mean()))
            print(cond, name, res[cond][name], flush=True)
        json.dump(res, open(out_path, "w"), indent=1)
