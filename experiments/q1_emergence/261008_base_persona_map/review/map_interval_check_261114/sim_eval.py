import sys, json, numpy as np
SP = sys.argv[1]
def intervals(r, b):
    lo, hi, m, med = np.percentile(b, 2.5), np.percentile(b, 97.5), b.mean(), np.median(b)
    return {"A percentile (current)": (lo, hi),
            "C shift up to the score": (lo + r - m, hi + r - m),
            "E reflect around redraw centre": (r - (hi - m), r - (lo - m)),
            "B reflect around the score": (2 * r - hi, 2 * r - lo)}
out = {}
for s in ("0.49", "0.8", "2.0"):
    z = np.load(f"{SP}/sim_s{s}.npz"); rs, D = z["r"], z["draws"]
    truth = float(rs.mean())
    print(f"\nstrength {s}: true expected r {truth:.3f} | sd of r {rs.std(ddof=1):.3f} | mean redraw centre {D.mean():.3f} | n datasets {len(rs)}")
    print(f"{'method':34s} covers  low>truth  high<truth  mean_low  mean_high  P(low>=0.5)  sd(r*)/sd(r)")
    out[s] = dict(truth=truth, sd_r=float(rs.std(ddof=1)), methods={})
    for name in intervals(rs[0], D[0]):
        L = np.array([intervals(r, b)[name][0] for r, b in zip(rs, D)]); U = np.array([intervals(r, b)[name][1] for r, b in zip(rs, D)])
        row = dict(covers=float(np.mean((L <= truth) & (truth <= U))), low_above=float(np.mean(L > truth)), high_below=float(np.mean(U < truth)),
                   mean_low=float(L.mean()), mean_high=float(U.mean()), p_low_ge_05=float(np.mean(L >= 0.5)))
        out[s]["methods"][name] = row
        print(f"{name:34s} {row['covers']:.3f}   {row['low_above']:.3f}      {row['high_below']:.3f}       {row['mean_low']:.3f}     {row['mean_high']:.3f}      {row['p_low_ge_05']:.3f}       {np.mean(D.std(axis=1, ddof=1))/rs.std(ddof=1):.2f}")
json.dump(out, open(f"{SP}/sim_eval.json", "w"), indent=1)
