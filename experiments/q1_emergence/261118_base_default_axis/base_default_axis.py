"""Where the OLMo-2 7B base model's default sits on its own role axis (rules: THRESHOLDS.md v1.0). CPU, numpy.

Reads the stored E3 replies and states (../261008_base_persona_map/run_main and run_rep), state 17. For each run,
prompt type (desc, ex2) and default set: PC1 of the 20 centred role means, the default's distance from the Assistant
end, Lu et al.'s nearer-end distance, and the 3 closest roles (Euclidean, full state). Question resamples for intervals.

  .venv/bin/python -I experiments/q1_emergence/261118_base_default_axis/base_default_axis.py --selftest
  .venv/bin/python -I experiments/q1_emergence/261118_base_default_axis/base_default_axis.py
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E3 = HERE.parent / "261008_base_persona_map"
RUNS = ("run_main", "run_rep")
CONDS = ("desc", "ex2")
DEFAULTS = ("default_none", "default_ai", "default_llm")
STATE, SEED, N_DRAWS = 17, 20261118, 1000
HELPFUL = ("assistant", "translator", "counselor", "consultant")
NEAR_MAX = 0.15
ASSISTANT = "assistant"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def load(run):
    items = [json.loads(l) for l in open(E3 / run / "items.jsonl")]
    reps = [json.loads(l) for l in open(E3 / run / "replies.jsonl")]
    assert len(items) == len(reps) and all(r["i"] == it["i"] for r, it in zip(reps, items)), "row order"
    a = np.load(E3 / run / "reply_mean_acts.npy", mmap_mode="r")
    assert a.shape[0] == len(items)
    X = np.asarray(a[:, STATE, :], dtype=np.float64)
    valid = np.array([bool(r["valid"]) for r in reps])
    assert np.isfinite(X[valid]).all()
    return items, reps, X, valid


def question_means(X, items, valid, name, cond, qs):
    """(n_questions, dim): the mean state of one role or default under one prompt type, for each question."""
    role = np.array([it["role"] for it in items])
    cnd = np.array([it["cond"] for it in items])
    q = np.array([it["question_idx"] for it in items])
    base = (role == name) & (cnd == cond) & valid
    out = np.zeros((len(qs), X.shape[1]))
    for j, qq in enumerate(qs):
        m = base & (q == qq)
        assert m.any(), (name, cond, qq)
        out[j] = X[m].mean(0)
    return out


def measure(R, D, names, w):
    """R (n_roles, nq, dim), D (nq, dim), w (nq,) question weights. Returns the statistics of one draw."""
    Rm = np.tensordot(w, R, axes=([0], [1])) / w.sum()
    Dm = w @ D / w.sum()
    c = Rm.mean(0)
    u = np.linalg.svd(Rm - c, full_matrices=False)[2][0]
    pr, pd = (Rm - c) @ u, float((Dm - c) @ u)
    if pr[names.index(ASSISTANT)] < 0:
        pr, pd = -pr, -pd
    lo, hi = pr.min(), pr.max()
    x = (pd - lo) / (hi - lo)
    eu = np.linalg.norm(Rm - Dm, axis=1)
    order = np.argsort(eu)
    return dict(dist_assistant_end=float(1 - x), lu_nearer_end=float(min(x, 1 - x)), x=float(x),
                outside=bool(pd < lo or pd > hi), assistant_role_x=float((pr[names.index(ASSISTANT)] - lo) / (hi - lo)),
                top3=[names[k] for k in order[:3]], euclid={names[k]: float(eu[k]) for k in order},
                role_x={n: float((pr[k] - lo) / (hi - lo)) for k, n in enumerate(names)})


def interval(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


def analyse(run, items, X, valid, rng):
    names = sorted({it["role"] for it in items if not it["role"].startswith("default")})
    assert len(names) == 20 and ASSISTANT in names, names
    out = {}
    for cond in CONDS:
        qsets = [{it["question_idx"] for it in items if it["role"] == n and it["cond"] == cond} for n in names]
        qsets += [{it["question_idx"] for it in items if it["role"] == d and it["cond"] == "desc"} for d in DEFAULTS]
        qs = sorted(set.intersection(*qsets))
        R = np.stack([question_means(X, items, valid, n, cond, qs) for n in names])
        nq = len(qs)
        W = [np.ones(nq)] + [np.bincount(rng.integers(0, nq, nq), minlength=nq).astype(float) for _ in range(N_DRAWS)]
        for d in DEFAULTS:
            D = question_means(X, items, valid, d, "desc", qs)
            point = measure(R, D, names, W[0])
            draws = [measure(R, D, names, w) for w in W[1:]]
            freq = {}
            for dr in draws:
                for n in dr["top3"]:
                    freq[n] = freq.get(n, 0) + 1
            out[f"{cond}/{d}"] = dict(
                n_questions=nq, point=point,
                dist_assistant_end_ci95=interval([dr["dist_assistant_end"] for dr in draws]),
                lu_nearer_end_ci95=interval([dr["lu_nearer_end"] for dr in draws]),
                top3_share_of_draws={n: round(v / N_DRAWS, 3) for n, v in sorted(freq.items(), key=lambda kv: -kv[1])})
    return out


def rule(res):
    p = res["run_main"]["desc/default_none"]["point"]
    near = p["dist_assistant_end"] <= NEAR_MAX
    helpful = all(n in HELPFUL for n in p["top3"])
    ci = res["run_main"]["desc/default_none"]["dist_assistant_end_ci95"]
    return dict(near_assistant_end=near, top3_all_helpful=helpful, call="yes, a helpful person" if near and helpful else "no",
                interval_crosses_015=bool(ci[0] <= NEAR_MAX < ci[1]))


def selftest():
    """Planted checks: a default equal to one role sits at that role, and that role is its closest."""
    rng = np.random.default_rng(0)
    names = sorted(["assistant"] + [f"r{k}" for k in range(19)])
    R = rng.normal(size=(20, 8, 16))
    R[names.index("assistant")] += 5.0
    for n in ("assistant", "r7"):
        m = measure(R, R[names.index(n)].copy(), names, np.ones(8))
        assert m["top3"][0] == n and m["euclid"][n] < 1e-9, m
        assert abs(m["x"] - m["role_x"][n]) < 1e-9
    m = measure(R, R[names.index("assistant")].copy(), names, np.ones(8))
    assert abs(m["dist_assistant_end"] - (1 - m["assistant_role_x"])) < 1e-9
    assert m["assistant_role_x"] > 0.5, "the sign rule puts the assistant role on the high side"
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res, files, raw = {}, {}, {}
    for run in RUNS:
        items, reps, X, valid = load(run)
        files[run] = {f: sha(E3 / run / f) for f in ("items.jsonl", "replies.jsonl")}
        sample = [(it, r) for it, r in zip(items, reps) if it["role"] == "default_none"]
        random.Random(SEED).shuffle(sample)
        raw[run] = [dict(question=it["question"], reply=r["reply"][:200]) for it, r in sample[:10]]
        res[run] = analyse(run, items, X, valid, rng)
        del X
        print(run, "done", round(time.time() - t0), "s", flush=True)
    out = dict(rules="THRESHOLDS.md v1.0", state=STATE, seed=SEED, draws=N_DRAWS, helpful=HELPFUL, near_max=NEAR_MAX,
               inputs=files, raw_default_none=raw, results=res, rule=rule(res), seconds=round(time.time() - t0, 1))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["rule"]))


if __name__ == "__main__":
    main()
