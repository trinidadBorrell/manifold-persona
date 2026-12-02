"""Scratch simulation: coverage of interval methods for the split-half map r, with the production map_boot draws."""
import sys, json
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP))
import part2_analysis as P
from joblib import Parallel, delayed

def one_dataset(k, strength, n_boot):
    X, y, q, w = P.synth(np.random.default_rng(1000 + k), strength, 0.3)
    S, N = P.cell_sums(X, y, q, w, 20)
    halves = P.make_halves(y, q, w, np.random.default_rng(5000 + k), P.N_SPLITS)
    r = P.map_stat(S, N, halves)
    b = P.map_boot(S, N, n_boot, 9000 + 97 * k, 1)   # the production function, unchanged
    return r, b

def intervals(r, b):
    lo, hi, med = np.percentile(b, 2.5), np.percentile(b, 97.5), np.median(b)
    z = np.arctanh
    zlo, zhi, zmed, zr = z(np.clip(lo, -.999999, .999999)), z(np.clip(hi, -.999999, .999999)), z(np.clip(med, -.999999, .999999)), z(r)
    return {"A_percentile_current": (lo, hi),
            "B_reflected": (2 * r - hi, 2 * r - lo),
            "C_shifted_to_estimate": (lo + r - med, hi + r - med),
            "Bz_reflected_fisher_z": (np.tanh(2 * zr - zhi), np.tanh(2 * zr - zlo)),
            "Cz_shifted_fisher_z": (np.tanh(zlo + zr - zmed), np.tanh(zhi + zr - zmed))}

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "tune":
        for s in [float(x) for x in sys.argv[2:]]:
            rs = []
            for k in range(6):
                X, y, q, w = P.synth(np.random.default_rng(1000 + k), s, 0.3)
                S, N = P.cell_sums(X, y, q, w, 20)
                rs.append(P.map_stat(S, N, P.make_halves(y, q, w, np.random.default_rng(5000 + k), P.N_SPLITS)))
            print("strength", s, "mean r", round(float(np.mean(rs)), 3), flush=True)
    else:
        strength, n_data, n_boot, jobs, out = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
        res = Parallel(n_jobs=jobs)(delayed(one_dataset)(k, strength, n_boot) for k in range(n_data))
        rs = np.array([r for r, _ in res])
        truth = float(rs.mean())   # expected r for this design size, over new roles, questions and noise
        summary = dict(strength=strength, n_data=n_data, n_boot=n_boot, truth_mean_r=truth, sd_r=float(rs.std(ddof=1)),
                       mean_boot_median=float(np.mean([np.median(b) for _, b in res])),
                       true_2_5_97_5_of_r=[float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))], methods={})
        names = intervals(*res[0]).keys()
        for name in names:
            L = np.array([intervals(r, b)[name][0] for r, b in res]); U = np.array([intervals(r, b)[name][1] for r, b in res])
            summary["methods"][name] = dict(covers_truth=float(np.mean((L <= truth) & (truth <= U))),
                                            lower_above_truth=float(np.mean(L > truth)), upper_below_truth=float(np.mean(U < truth)),
                                            covers_own_estimate=float(np.mean((L <= rs) & (rs <= U))),
                                            mean_lower=float(L.mean()), mean_upper=float(U.mean()))
        json.dump(summary, open(out, "w"), indent=1)
        print(json.dumps(summary, indent=1))
