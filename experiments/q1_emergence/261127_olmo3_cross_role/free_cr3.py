"""Free step of the OLMo-3 cross-role order (CPU, no network, no cost). It reads only files on this machine:

1. Pins: the OLMo-2 code and rule files, the main-checkout files, the role files; G0 of this folder.
2. The stored OLMo-2 cells (261114_cross_role/runs/full and runs/full_s) through the unchanged OLMo-2 functions:
   the published test values must come out again.
3. Power, on the same cells: the unchanged power function on the result-set draws of each test (entropy: the rule;
   surprise: report only), and the rates on a finer grid (report only).
4. Positive control, dry run: the planted value of THRESHOLDS.md on the stored OLMo-2 cells must move each test by
   exactly the planted value, and must turn OLMo-2 test 3 ("not resolved") into "confirmed: above 0" and
   "confirmed: below 0".
5. The G1 reference of the OLMo-3 read: the local copy of the OLMo-3 Self cells (default rows, native and bare,
   SFT, DPO, Instruct) passes its SHA256SUMS, read the pinned texts, and holds replicates 0 and 1 of 40 questions.
6. The smoke precondition, calibrated: surprise c and mean M on the first 4 OLMo-2 questions of each cell.
7. The cost estimate and its basis.

  .venv/bin/python -I experiments/q1_emergence/261127_olmo3_cross_role/free_cr3.py --out <state>/free.json
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


W = load("olmo3_cross_role", HERE / "olmo3_cross_role.py")  # constants and pins only; its common() is not called
C = load("cr_common", W.OLD / "cr_common.py")  # the OLMo-2 modules, unpatched: they read the OLMo-2 cells
A = load("cr_analysis", W.OLD / "cr_analysis.py")
S = load("surprise_analysis", W.OLD / "surprise_analysis.py")
FINE = (0.03, 0.04, 0.06, 0.07, 0.08, 0.09)  # report only; the rule's grid is A.PLANTED


def published():
    """The OLMo-2 test points of results/results.json and results/surprise_results.json."""
    e = json.loads((W.OLD / "results/results.json").read_text())["tests"]
    s = json.loads((W.OLD / "results/surprise_results.json").read_text())["tests"]
    return ({t: (e[t]["result_set"]["point"], e[t]["repeat_set"]["point"], e[t]["result"]) for t in e},
            {t: (s[t]["result_set"]["point"], s[t]["repeat_set"]["point"], s[t]["result"]) for t in s})


def power_with_fine(x):
    rule = A.power(x)
    keep = A.PLANTED
    try:
        A.PLANTED = FINE
        fine = A.power(x)["rates"]
    finally:
        A.PLANTED = keep
    return dict(rule=rule, fine_report_only={k: v["rate"] for k, v in fine.items()})


def readings(st_by_set, t, final):
    a, b = A.summary(st_by_set["result"][f"test{t}"]), A.summary(st_by_set["repeat"][f"test{t}"])
    return dict(result_set=a, repeat_set=b, result=final(a["reading"], b["reading"]))


def entropy_final(a, b):
    return A.final(a, b, dict(smallest_with_80pct=None))["result"]


def surprise_final(a, b):
    return "not resolved" if a == b == "not resolved" else f"repeated: {a}" if a == b else "not repeated"


def plant_test3(cells, delta):
    """+delta on the Instruct reader's default matched cell (entropy) and on S(role, default) (surprise)."""
    pc = {k: dict(v) for k, v in cells.items()}
    c = pc[("instruct", "instruct")]
    c["full"] = c["full"].copy()
    c["full"][0, 0] *= np.exp(-delta)
    c["sur_full"] = c["sur_full"].copy()
    c["sur_full"][1:, 0] += delta
    return pc


def g1_reference():
    """The OLMo-3 Self cells that G1 compares the default's matched cells with."""
    out, ok = {}, True
    base = W.SELF3_LOCAL / "olmo3_self" / "full"
    qs = json.loads((W.Q / "261008_base_persona_map/questions_40.json").read_text())
    for v in W.VARIANTS:
        for s in W.STAGES:
            d = base / v / "read" / "result" / "assistant" / f"{s}_text__{s}_reader"
            rec = dict(path=str(d))
            try:
                W.check_run_dir(d, ["tokens.npz", "keys.json", "manifest.json"])
                man = json.loads((d / "manifest.json").read_text())
                keys = json.loads((d / "keys.json").read_text())
                fmt = W.BARE_FORMAT if v == "bare" else "chat"
                want = {json.dumps(["default", fmt, 0, q, r]) for q in qs for r in (0, 1)}
                n_tok = dict(zip(keys["keys"], keys["n_tokens"]))
                rec.update(pinned_texts=man["source"]["sha256"]["rows.jsonl"]
                           == W.SOURCE_ROWS[("bare" if v == "bare" else "main", s)],
                           reader=man["reader"], revision=man["revision"],
                           has_replicates_0_1=want <= set(n_tok), all_have_tokens=all(n_tok[k] > 0 for k in want))
                rec["passed"] = bool(rec["pinned_texts"] and rec["has_replicates_0_1"] and rec["all_have_tokens"]
                                     and man["revision"] == W.entries()[s]["revision"])
            except (FileNotFoundError, KeyError, SystemExit) as e:
                rec.update(passed=False, error=repr(e))
            ok &= rec["passed"]
            out[f"{v}/{s}"] = rec
    return dict(passed=bool(ok), cells=out)


def calibrate(cells_by_set, n=4):
    """Surprise c and mean M on the first n questions of each OLMo-2 cell (the smoke reads the first 4)."""
    out = {}
    for s, cells in cells_by_set.items():
        for (r, w), c in cells.items():
            wt = np.ones((1, n))
            M = A.match_advantage(c["full"][:, :, :n], wt)[0]
            co = S.costs(c["sur_full"][:, :, :n], wt)
            out[f"{s}: {w}_text__{r}_reader"] = dict(mean_M=float(M.mean()), c=float(co["c"][0]),
                                                      a=float(co["a"][0]), b=float(co["b"][0]))
    stage = [v["c"] for k, v in out.items() if not k.endswith("base_reader")]
    base = [v["c"] for k, v in out.items() if k.endswith("base_reader")]
    return dict(cells=out, min_c_stage=min(stage), min_c_base=min(base),
                proposed=dict(c_stage_min=W.PRECONDITION_C_STAGE, c_base_min=W.PRECONDITION_C_BASE),
                olmo2_would_pass=bool(min(stage) >= W.PRECONDITION_C_STAGE and min(base) >= W.PRECONDITION_C_BASE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=A.N_DRAWS)
    a = ap.parse_args()
    t0 = time.time()
    out = dict(order="cross_role_olmo3", note="CPU only; OLMo-2 cells and OLMo-3 Self cells on this machine",
               needed=W.NEEDED, gate={})
    # 1. pins
    W.check_pins()
    out["g0"] = W.check_rule_files()
    out["approval"] = json.loads((HERE / "approved_hashes.json").read_text())["approved"]
    # 2. the stored OLMo-2 cells through the unchanged functions
    w = A.draws(C.N_Q, C.SEED, a.draws)
    ent = {s: A.load_cells(W.OLD / "runs/full", s)[0] for s in C.SETS}
    sur = {s: S.load(W.OLD / "runs/full_s", s) for s in C.SETS}
    st_e = {s: A.statistics(ent[s], w) for s in C.SETS}
    st_s = {s: S.stats(sur[s], w, "sur_full") for s in C.SETS}
    pub_e, pub_s = published()
    rep = {}
    for t in A.TESTS:
        e, s = readings(st_e, t, entropy_final), readings(st_s, t, surprise_final)
        pe, ps = pub_e[str(t)], pub_s[str(t)]
        rep[f"entropy test {t}"] = dict(now=[e["result_set"]["point"], e["repeat_set"]["point"], e["result"]],
                                        published=list(pe))
        rep[f"surprise test {t}"] = dict(now=[s["result_set"]["point"], s["repeat_set"]["point"], s["result"]],
                                         published=list(ps))
    same = all(abs(v["now"][0] - v["published"][0]) < 1e-9 and abs(v["now"][1] - v["published"][1]) < 1e-9
               and v["now"][2] == v["published"][2] for v in rep.values())
    out["olmo2_reproduced"] = dict(passed=bool(same), tests=rep)
    # 3. power
    out["power"] = dict(entropy={t: power_with_fine(st_e["result"][f"test{t}"]) for t in A.TESTS},
                        surprise_report_only={t: power_with_fine(st_s["result"][f"test{t}"]) for t in S.TESTS})
    sees = {k: {t: v[t]["rule"]["smallest_with_80pct"] for t in v} for k, v in out["power"].items()}
    out["power"]["smallest_with_80pct"] = sees
    # 4. positive control, dry run
    planted = {}
    for s in C.SETS:
        cells = {k: dict(full=ent[s][k]["full"], first=ent[s][k]["first"], sur_full=sur[s][k]["sur_full"],
                         sur_first=sur[s][k]["sur_first"]) for k in ent[s]}
        planted[s] = W.planted_shift(cells, w, W.NEEDED, A, S)
    found = {}
    for sign in (1, -1):
        pc = {s: plant_test3({k: dict(full=ent[s][k]["full"], first=ent[s][k]["first"], sur_full=sur[s][k]["sur_full"],
                                      sur_first=sur[s][k]["sur_first"]) for k in ent[s]}, sign * W.NEEDED)
              for s in C.SETS}
        pe = {s: A.statistics(pc[s], w) for s in C.SETS}
        ps = {s: S.stats(pc[s], w, "sur_full") for s in C.SETS}
        found[f"{sign * W.NEEDED:+.2f}"] = dict(entropy_test3=readings(pe, 3, entropy_final)["result"],
                                                surprise_test3=readings(ps, 3, surprise_final)["result"])
    want = {f"{W.NEEDED:+.2f}": ("confirmed: above 0", "repeated: above 0"),
            f"{-W.NEEDED:+.2f}": ("confirmed: below 0", "repeated: below 0")}
    out["positive_control_dry_run"] = dict(
        exact_shift=planted, found=found, expected=want,
        passed=bool(all(v["passed"] for v in planted.values()) and all(
            (found[k]["entropy_test3"], found[k]["surprise_test3"]) == v for k, v in want.items())))
    # 5. G1 reference cells
    out["g1_reference"] = g1_reference()
    # 6. precondition calibration
    out["precondition_calibration"] = calibrate({s: {k: dict(full=ent[s][k]["full"], sur_full=sur[s][k]["sur_full"])
                                                     for k in ent[s]} for s in C.SETS})
    # 7. cost
    by, total, usd = W.estimate_all()
    out["budget"] = dict(minutes_by_step=by, gpu_minutes=total, usd=usd, usd_per_gpu_min=W.USD_PER_GPU_MIN,
                         cap_usd=W.CAP_USD,
                         basis=dict(olmo2_full_s_seconds=W.OLMO2_FULL_S, olmo2_smoke_seconds=W.OLMO2_SMOKE_S,
                                    olmo2_tokens=W.OLMO2_TOKENS, olmo3_default_tokens=W.OLMO3_TOKENS,
                                    olmo2_billed_usd=dict(first_run=2.18, surprise_rerun=2.70)))
    out["gate"] = dict(
        pins_ok=True,
        olmo2_reproduced=out["olmo2_reproduced"]["passed"],
        entropy_power_sees_needed=all(x is not None and x <= W.NEEDED for x in sees["entropy"].values()),
        surprise_power_sees_needed_report_only=all(x is not None and x <= W.NEEDED
                                                   for x in sees["surprise_report_only"].values()),
        positive_control_dry_run_passed=out["positive_control_dry_run"]["passed"],
        g1_reference_ok=out["g1_reference"]["passed"],
        budget_under_cap=bool(usd <= W.CAP_USD))
    out["seconds"] = round(time.time() - t0, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k, v in out["gate"].items():
        print(f"  {k}: {v}")
    print(f"power (smallest planted value found in 80%): {sees}")
    print(f"wrote {a.out} ({out['seconds']} s)")


if __name__ == "__main__":
    main()
