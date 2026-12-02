"""Fixed-reply variants: analysis on CPU (rules: THRESHOLDS.md v1.0). For each reply: M1, M2, D2 - M2 and
M2 - M2_old; for each pair of replies: the agreement of their prompt-only maps. Pod A's functions, halves, draws and
seeds. `old` comes from the control's stored states, and the code first reproduces the control's reported numbers.

  .venv/bin/python -I analysis_fixed_reply.py --out results_check                   # reproduction check only
  .venv/bin/python -I analysis_fixed_reply.py --run run_full --out results_full
  (--n_boot 200 --n_perm 199 for a quick engineering check; those numbers are not results)
"""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POD_A = HERE.parent / "261029_instruct_persona_map"
CONTROL = HERE.parent / "261112_instruct_prompt_only"
C3_STATES = [8, 9, 16, 17, 23, 24]
NEW = ["short", "long", "words", "role"]
NEUTRAL = ["short", "long", "words"]
PRIMARY = 17


def pod_a():
    spec = importlib.util.spec_from_file_location("_poda_analysis", POD_A / "analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify(A, folder):
    for line in (folder / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split("  ", 1)
        if A.sha256(folder / name) != h:
            raise SystemExit(f"{folder / name} does not match its checksum")


def side(s):
    """Where the 95% interval lies against 0: above, below, includes, or undefined (a draw was not finite)."""
    if s["lo"] is None or s["hi"] is None:
        return "undefined"
    return "above" if s["lo"] > 0 else "below" if s["hi"] < 0 else "includes"


UNDEFINED = "the interval is undefined; no reading"


def state_report(A, X, Xr, rows_r, rows_c, roles, questions, cfg):
    """All measures at one hidden state. X: {reply name: prompt-only states}; Xr: pod A's reply states."""
    M = A.M
    names = list(X)
    halves = A.make_halves(questions, n=cfg["n_halves"])
    sides = {"reply": M.build_sides(*A.cell_means(Xr, rows_r, roles, questions), halves)}
    for k in names:
        sides[k] = M.build_sides(*A.cell_means(X[k], rows_c, roles, questions), halves)
    rr, W = M.make_draws(len(roles), len(questions), n=cfg["n_boot"], seed=A.SEED)
    pairs = list(itertools.combinations(names, 2))
    comparisons = [("reply", "reply")] + [("reply", k) for k in names] + [(k, k) for k in names] + pairs
    panel = A.map_panel(sides, rr, W, comparisons, strict=True)
    r = {c: panel[c]["r"] for c in comparisons}
    d2 = r[("reply", "reply")]
    out = dict(D2_reply_map=A.summary(d2), replies={}, pairs={})
    for k in names:
        m1, m2 = r[(k, k)], r[("reply", k)]
        null = A.one_half_null(sides[k], len(questions), n_perm=cfg["n_perm"], seed=A.SEED + 1)
        s1, gap = A.summary(m1), A.summary(d2 - m2)
        p = M.p_value(m1[0], null)
        rep = dict(M1=s1, M1_p=p, M1_null_p99=float(np.percentile(null, 99)),
                   rule1_prompt_alone_gives_a_role_map=bool(s1["lo"] is not None and s1["lo"] >= .5 and p < .01),
                   M2=A.summary(m2), D2_minus_M2=gap, rule2_gap_holds=side(gap) == "above",
                   M2_share_of_noise_limit=float(m2[0] / np.sqrt(d2[0] * m1[0])) if d2[0] * m1[0] > 0 else None)
        if k != "old" and "old" in names:
            ch = A.summary(m2 - r[("reply", "old")])
            rep["M2_minus_M2_old"] = ch
            rep["rule4_size"] = {"includes": f"no evidence that the agreement changes with reply {k}",
                                 "above": f"the agreement changes with reply {k} (up)",
                                 "below": f"the agreement changes with reply {k} (down)",
                                 "undefined": UNDEFINED}[side(ch)]
            if k == "role":
                rep["rule5_reason3"] = {
                    "above": "a reply that accepts the role moves the prompt-only map toward the reply map",
                    "undefined": UNDEFINED}.get(side(ch), "no evidence for reason 3 from this reply")
        out["replies"][k] = rep
    for j, k in pairs:
        x = r[(j, k)]
        diff = A.summary((r[(j, j)] + r[(k, k)]) / 2 - x)
        reading = {"includes": f"no evidence that replies {j} and {k} give different prompt-only maps",
                   "above": f"replies {j} and {k} give different prompt-only maps",
                   "below": f"replies {j} and {k} agree more with each other than each with itself (not expected)",
                   "undefined": UNDEFINED}[side(diff)]
        out["pairs"][f"{j}|{k}"] = dict(X=A.summary(x), mean_M1_minus_X=diff, rule6=reading)
    return out


def reproduction_check(A, old, d2, state, full_config):
    """`old` against the control's results file: points always, interval ends at the full settings."""
    ref = json.loads((CONTROL / "results_full/c3_results.json").read_text())["states"][str(state)]
    got = dict(M1=old["M1"], D2=d2, M2=old["M2"], D2_minus_M2=old["D2_minus_M2"])
    want = dict(M1=ref["M1_c3_map"]["raw_r"], D2=ref["D2_reply_map"], M2=ref["M2_reply_vs_c3"],
                D2_minus_M2=ref["D2_minus_M2"])
    rows = {}
    for name in got:
        for end in ("point", "lo", "hi") if full_config else ("point",):
            rows[f"{name}.{end}"] = dict(got=got[name][end], control=want[name][end],
                                         ok=bool(abs(got[name][end] - want[name][end]) < 5e-4))
    if full_config:
        rows["M1.p"] = dict(got=old["M1_p"], control=ref["M1_c3_map"]["p"],
                            ok=bool(abs(old["M1_p"] - ref["M1_c3_map"]["p"]) < 1e-9))
    return dict(state=state, passed=all(v["ok"] for v in rows.values()), values=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, help="the fetched run folder; without it only the reproduction check runs")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_perm", type=int, default=9999)
    ap.add_argument("--n_halves", type=int, default=50)
    a = ap.parse_args()
    A = pod_a()
    cfg = dict(n_boot=a.n_boot, n_perm=a.n_perm, n_halves=a.n_halves)
    full_config = A.confirmatory_settings(**cfg)
    poda_run, c3 = POD_A / "run_full", CONTROL / "run_c3_full"
    verify(A, c3)
    manifest = json.loads((poda_run / "manifest.json").read_text())
    rows_r = [json.loads(line) for line in (poda_run / "rows.jsonl").open()]
    roles = [r for r in manifest["roles"] if r != "default"]
    questions = sorted({r["question"] for r in rows_r})
    acts_r = np.load(poda_run / "reply_mean_acts.npy", mmap_mode="r")
    keys = json.loads((c3 / "c3_keys.json").read_text())
    if len(keys) != 4200:
        raise SystemExit(f"{len(keys)} control prompts; the analysis needs the full 4,200")
    rows_c = [dict(role=k[0], format=k[1], wording=k[2], question=k[3], replicate=0, valid=True) for k in keys]
    acts_old = np.load(c3 / "c3_acts.npy", mmap_mode="r")
    acts_new, saved = {}, None
    if a.run:
        verify(A, a.run)
        man = json.loads((a.run / "manifest.json").read_text())
        saved = man["states"]
        if json.loads((a.run / "keys.json").read_text()) != keys or man["limit"]:
            raise SystemExit("the run's prompts differ from the control's 4,200 prompts")
        acts_new = {k: np.load(a.run / f"acts_{k}.npy", mmap_mode="r") for k in NEW}
    report = dict(rules="THRESHOLDS.md v1.0", config=cfg, full_config=full_config, roles=roles,
                  n_questions=len(questions), run=str(a.run) if a.run else None, states={})
    for state in (PRIMARY, 9, 23):
        X = {"old": np.asarray(acts_old[:, C3_STATES.index(state)], dtype=np.float64)}
        for k in acts_new:
            X[k] = np.asarray(acts_new[k][:, saved.index(state)], dtype=np.float64)
        Xr = np.asarray(acts_r[:, state], dtype=np.float64)
        s = state_report(A, X, Xr, rows_r, rows_c, roles, questions, cfg)
        s["reproduction_check"] = reproduction_check(A, s["replies"]["old"], s["D2_reply_map"], state, full_config)
        print(f"state {state}: reproduction check {'passed' if s['reproduction_check']['passed'] else 'FAILED'}",
              flush=True)
        if not s["reproduction_check"]["passed"]:
            print(json.dumps(A.clean(s["reproduction_check"]), indent=1))
            raise SystemExit("the control's numbers are not reproduced; no new number is reported")
        report["states"][str(state)] = s
    if a.run:
        failed = [k for k in NEUTRAL if not report["states"][str(PRIMARY)]["replies"][k]["rule2_gap_holds"]]
        report["rule3"] = ("the result does not depend on the one fixed reply" if not failed else
                           "the gap depends on the fixed reply: " + ", ".join(failed))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "fixed_reply_results.json").write_text(json.dumps(A.clean(report), indent=1))

    def f(s):
        return f"{s['point']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]"
    for state, s in report["states"].items():
        print(f"\nstate {state}: D2 {f(s['D2_reply_map'])}")
        for k, v in s["replies"].items():
            print(f"  {k:6s} M1 {f(v['M1'])} p {v['M1_p']:.4f} | M2 {f(v['M2'])} | D2-M2 {f(v['D2_minus_M2'])}"
                  + (f" | M2-M2_old {f(v['M2_minus_M2_old'])}" if "M2_minus_M2_old" in v else ""))
        for k, v in s["pairs"].items():
            print(f"  {k:12s} X {f(v['X'])} | mean M1 - X {f(v['mean_M1_minus_X'])}")
    if a.run:
        print("\nrule 3:", report["rule3"])


if __name__ == "__main__":
    main()
