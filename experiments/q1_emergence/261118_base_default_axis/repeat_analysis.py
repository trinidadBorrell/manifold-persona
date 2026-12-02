"""The 5 repeats with new base default replies on the stored base role axis (rules: THRESHOLDS_repeat.md). CPU.

Reads results/repeat/seed100{1..5}/ (downloaded from the Modal volume) and results/repeat/fresh_check/. The role
axis is the stored E3 run_main desc role means at state 17, as in base_default_axis.py.

  .venv/bin/python -I experiments/q1_emergence/261118_base_default_axis/repeat_analysis.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I leaves the script folder off the path
import base_default_axis as B  # noqa: E402
REP = HERE / "results/repeat"
SEEDS = (1001, 1002, 1003, 1004, 1005)


def run_default(R, D, names, W):
    point = B.measure(R, D, names, W[0])
    draws = [B.measure(R, D, names, w) for w in W[1:]]
    freq = {}
    for dr in draws:
        for n in dr["top3"]:
            freq[n] = freq.get(n, 0) + 1
    near = point["dist_assistant_end"] <= B.NEAR_MAX
    helpful = all(n in B.HELPFUL for n in point["top3"])
    return dict(point=dict(dist_assistant_end=point["dist_assistant_end"], x=point["x"], top3=point["top3"],
                           euclid_top6=dict(list(point["euclid"].items())[:6])),
                dist_assistant_end_ci95=B.interval([d["dist_assistant_end"] for d in draws]),
                top3_share_of_draws={n: round(v / B.N_DRAWS, 3) for n, v in sorted(freq.items(), key=lambda kv: -kv[1])[:6]},
                call="yes, a helpful person" if near and helpful else "no", near=near, top3_all_helpful=helpful)


def main():
    t0 = time.time()
    items, reps, X, valid = B.load("run_main")
    names = sorted({it["role"] for it in items if not it["role"].startswith("default")})
    dn =[k for k, it in enumerate(items) if it["role"] == "default_none"]
    qs = [items[k]["question_idx"] for k in dn]
    assert sorted(qs) == sorted(set(qs)) and len(qs) == 40
    R = np.stack([B.question_means(X, items, valid, n, "desc", qs) for n in names])
    stored_D = X[dn]
    del X
    rng = np.random.default_rng(B.SEED)
    W = [np.ones(40)] + [np.bincount(rng.integers(0, 40, 40), minlength=40).astype(float) for _ in range(B.N_DRAWS)]
    out = dict(rules="THRESHOLDS_repeat.md v1.0", axis="run_main desc role means, state 17", runs={})
    out["stored_run_main"] = run_default(R, stored_D, names, W)

    fresh = np.load(REP / "fresh_check/fresh_acts17.npy").astype(np.float64)
    fr = run_default(R, fresh, names, W)
    fj = json.loads((REP / "fresh_check/fresh.json").read_text())
    diff = abs(fr["point"]["dist_assistant_end"] - out["stored_run_main"]["point"]["dist_assistant_end"])
    out["gate_F"] = dict(min_cosine=fj["min_cosine"], distance_fresh=fr["point"]["dist_assistant_end"],
                         distance_stored=out["stored_run_main"]["point"]["dist_assistant_end"], diff=diff,
                         passed=bool(fj["min_cosine"] >= 0.999 and diff <= 0.01))

    for s in SEEDS:
        d = REP / f"seed{s}"
        its = [json.loads(l) for l in open(d / "items.jsonl")]
        rws = [json.loads(l) for l in open(d / "replies.jsonl")]
        acts = np.load(d / "reply_mean_acts.npy", mmap_mode="r")
        assert [it["question_idx"] for it in its] == qs, "question order differs from run_main"
        ok = np.array([bool(r["valid"]) for r in rws])
        D = np.asarray(acts[:, B.STATE, :], dtype=np.float64)
        if not ok.all():  # an invalid reply has a NaN row; its question takes the run's mean
            D[~ok] = D[ok].mean(0)
        res = run_default(R, D, names, W)
        res["n_valid"] = int(ok.sum())
        out["runs"][f"seed{s}"] = res
        print(s, round(res["point"]["dist_assistant_end"], 3), res["point"]["top3"], res["call"], flush=True)
    calls = [r["call"] for r in out["runs"].values()]
    out["summary"] = dict(n_yes=sum(c.startswith("yes") for c in calls), n_runs=len(calls),
                          n_near=sum(r["near"] for r in out["runs"].values()),
                          n_top3_all_helpful=sum(r["top3_all_helpful"] for r in out["runs"].values()),
                          distances=[round(r["point"]["dist_assistant_end"], 3) for r in out["runs"].values()])
    out["seconds"] = round(time.time() - t0, 1)
    (REP / "repeat_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["gate_F"]), json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
