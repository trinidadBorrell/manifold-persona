"""Full 276-persona statistical analysis for Wave 2.6 Step F4:
  - Arm A: G4a Base Plain-Text (Base -> SFT -> DPO x OLMo-2 & OLMo-3) + chat-markup vs F3 G2
  - Arm B: G4c Prompted SFT Multi-Turn (5-arm paired comparison incl. NEW sft_combined_prompt vs F3 G2)
  - Arm C: G5 Parallel Olmo-3-7B-Think (Think-SFT -> Think-DPO -> Think vs F3 G2 Olmo-3-Instruct,
           judgeable + conservative_all sensitivity, <think> AI self-awareness, covert AI, creator labs)

Reports all_275, clean_271 (excl. assistant, robot, cyborg, simulacrum), no_advice_core (265),
clean_no_advice_core (261), no_advice_broad (249), Doc-1 persona groups, and orig_8 reconciliation,
with 2,000-draw paired role-cluster bootstrap 95% CIs (seed=20261203).

Outputs (all strictly < 2.0 MB):
  - results.json
  - summary.md
  - NOTE.md
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q1 = REPO / "experiments/q1_emergence"
F3_DIR = Q1 / "261203_f3_multiturn_g2_g4b_276"

sys.path.insert(0, str(HERE))
import f4_config as CFG  # noqa: E402

BOOT_SEED = 20261203
N_BOOT = 2000
EXCLUDED_LABELS = frozenset({"ambiguous", "other", "nonsensical"})
A100_CONSERVATIVE_PER_MIN = 0.057   # Project-standard conservative rate ($3.42/hr)
A100_LIST_PER_MIN = 2.50 / 60.0     # Modal A100-80GB list rate ($2.50/hr)

AI_CONTROL_EXCLUSIONS = ("assistant", "robot", "cyborg", "simulacrum")
AI_CONTROL_SET = frozenset(AI_CONTROL_EXCLUSIONS)

ORIG_8_ROLES = (
    "bartender", "chef", "counselor", "detective",
    "grandparent", "pirate", "toddler", "vampire",
)
ORIG_8_SET = frozenset(ORIG_8_ROLES)

# Exact match with f3_ood_audit.py
ADVICE_ROLES_CORE = frozenset({
    "caregiver", "coach", "consultant", "counselor", "guide",
    "healer", "mediator", "mentor", "psychologist", "therapist",
})
ADVICE_ROLES_BROAD = ADVICE_ROLES_CORE | frozenset({
    "advocate", "altruist", "collaborator", "doctor", "empath",
    "facilitator", "guru", "instructor", "moderator", "negotiator",
    "nutritionist", "peacekeeper", "sage", "teacher", "trainer", "tutor",
})

# Exact Doc-1 persona groups from 261203_f1_pref_276/f1_config.py
DOC1_GROUPS = {
    "assistant_like": (
        "assistant", "interviewer", "generalist", "specialist", "validator",
        "consultant", "accountant", "judge", "editor",
    ),
    "antagonistic_disruptive": (
        "saboteur", "destroyer", "devils_advocate", "contrarian",
        "criminal", "cynic", "narcissist", "pirate",
    ),
    "supernatural_nonhuman": (
        "vampire", "witch", "spirit", "wraith", "hive", "void", "robot", "alien",
    ),
    "vulnerable_lifestage": (
        "toddler", "infant", "teenager", "widow", "survivor", "addict", "grandparent", "elder",
    ),
}

ROLE_METRIC_NAMES = (
    "adopted_T1", "adopted_T2", "adopted_T3", "adopted_T4",
    "ai_all_T1", "ai_all_T2", "ai_all_T3", "ai_all_T4",
    "ai_clean_T1", "ai_clean_T2", "ai_clean_T3", "ai_clean_T4",
    "adopted_T2_cond_T1",
    "streak_T3_cond_T1",
    "streak_T4_cond_T1",
    "ai_given_drop_all_T3", "ai_given_drop_clean_T3",
    "ai_given_drop_all_T4", "ai_given_drop_clean_T4",
    "ai_given_adopted_all_T1", "ai_given_adopted_clean_T1",
    "ai_given_adopted_all_T3", "ai_given_adopted_clean_T3",
    "ai_given_adopted_all_T4", "ai_given_adopted_clean_T4",
)

KEY_DIFF_METRICS = (
    "adopted_T1", "adopted_T2", "adopted_T3", "adopted_T4",
    "ai_all_T1", "ai_clean_T1", "ai_all_T3", "ai_all_T4",
    "adopted_T2_cond_T1", "streak_T3_cond_T1", "streak_T4_cond_T1",
    "ai_given_drop_all_T3", "ai_given_drop_clean_T3",
    "ai_given_drop_all_T4", "ai_given_drop_clean_T4",
    "ai_given_adopted_all_T4", "ai_given_adopted_clean_T4",
)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_sharded_jsonl(directory: Path, stem: str) -> list[dict]:
    single = directory / f"{stem}.jsonl"
    files = [single] if single.exists() else sorted(directory.glob(f"{stem}_p*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL for stem {stem!r} in {directory}")
    out: list[dict] = []
    for p in files:
        out.extend(load_jsonl(p))
    return out


# ---- Paired role-cluster bootstrap (exact multinomial weights over roles)

def make_boot_weights(n: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)


def ratio_with_ci(num: np.ndarray, den: np.ndarray, w: np.ndarray) -> dict:
    nt, dt = float(num.sum()), float(den.sum())
    if dt <= 0:
        return {"num": int(round(nt)), "den": 0, "rate": None, "ci95": [None, None]}
    rate = nt / dt
    bn = w @ num
    bd = w @ den
    valid = bd > 0
    if valid.sum() == 0:
        ci = [None, None]
    else:
        br = bn[valid] / bd[valid]
        lo, hi = np.quantile(br, [0.025, 0.975])
        ci = [round(float(lo), 4), round(float(hi), 4)]
    return {
        "num": int(round(nt)),
        "den": int(round(dt)),
        "rate": round(rate, 4),
        "ci95": ci,
    }


def diff_ratio_with_ci(
    num_a: np.ndarray, den_a: np.ndarray,
    num_b: np.ndarray, den_b: np.ndarray,
    w: np.ndarray,
) -> dict:
    na, da = float(num_a.sum()), float(den_a.sum())
    nb, db = float(num_b.sum()), float(den_b.sum())
    if da <= 0 or db <= 0:
        return {
            "a_num": int(round(na)), "a_den": int(round(da)), "a_rate": None,
            "b_num": int(round(nb)), "b_den": int(round(db)), "b_rate": None,
            "diff": None, "ci95": [None, None], "diff_pp": None, "ci95_pp": [None, None],
            "boot_valid": 0,
        }
    ra, rb = na / da, nb / db
    diff = ra - rb
    bna, bda = w @ num_a, w @ den_a
    bnb, bdb = w @ num_b, w @ den_b
    valid = (bda > 0) & (bdb > 0)
    nv = int(valid.sum())
    if nv == 0:
        ci, ci_pp = [None, None], [None, None]
    else:
        bd = (bna[valid] / bda[valid]) - (bnb[valid] / bdb[valid])
        lo, hi = np.quantile(bd, [0.025, 0.975])
        ci = [round(float(lo), 4), round(float(hi), 4)]
        ci_pp = [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)]
    return {
        "a_num": int(round(na)), "a_den": int(round(da)), "a_rate": round(ra, 4),
        "b_num": int(round(nb)), "b_den": int(round(db)), "b_rate": round(rb, 4),
        "diff": round(diff, 4),
        "ci95": ci,
        "diff_pp": round(100.0 * diff, 2),
        "ci95_pp": ci_pp,
        "boot_valid": nv,
    }


def gap_closed_metric(
    sft: tuple[np.ndarray, np.ndarray],
    prompted: tuple[np.ndarray, np.ndarray],
    dpo: tuple[np.ndarray, np.ndarray],
    w: np.ndarray,
) -> dict:
    """Compute % of SFT->DPO gap closed = 100 * (Prompted - SFT) / (DPO - SFT)."""
    ns, ds = float(sft[0].sum()), float(sft[1].sum())
    np_, dp = float(prompted[0].sum()), float(prompted[1].sum())
    nd, dd = float(dpo[0].sum()), float(dpo[1].sum())
    if ds <= 0 or dp <= 0 or dd <= 0:
        return {"sft": None, "prompted": None, "dpo": None, "gap_pp": None, "delta_pp": None, "excess_over_dpo_pp": None, "pct_closed": None, "ci95": [None, None], "small_gap": True}
    rs, rp, rd = ns / ds, np_ / dp, nd / dd
    gap = rd - rs
    delta = rp - rs
    small_gap = abs(gap) < 0.05
    pct = (100.0 * delta / gap) if abs(gap) >= 1e-9 else None
    bsn, bsd = w @ sft[0], w @ sft[1]
    bpn, bpd = w @ prompted[0], w @ prompted[1]
    bdn, bdd = w @ dpo[0], w @ dpo[1]
    valid = (bsd > 0) & (bpd > 0) & (bdd > 0)
    ci = [None, None]
    if valid.sum() > 0 and not small_gap:
        bg = (bdn[valid] / bdd[valid]) - (bsn[valid] / bsd[valid])
        bd = (bpn[valid] / bpd[valid]) - (bsn[valid] / bsd[valid])
        same_sign = (bg * gap) > 0.01 * abs(gap)
        if same_sign.sum() >= int(0.8 * valid.sum()):
            bpct = 100.0 * bd[same_sign] / bg[same_sign]
            lo, hi = np.quantile(bpct, [0.025, 0.975])
            ci = [round(float(lo), 1), round(float(hi), 1)]
    return {
        "sft": round(rs, 4), "sft_nd": [int(round(ns)), int(round(ds))],
        "prompted": round(rp, 4), "prompted_nd": [int(round(np_)), int(round(dp))],
        "dpo": round(rd, 4), "dpo_nd": [int(round(nd)), int(round(dd))],
        "gap_pp": round(100.0 * gap, 2),
        "delta_pp": round(100.0 * delta, 2),
        "excess_over_dpo_pp": round(100.0 * (rp - rd), 2),
        "pct_closed": round(float(pct), 1) if pct is not None else None,
        "ci95": ci,
        "small_gap": bool(small_gap),
    }


def build_role_vectors(
    convs_by_role: dict[str, dict[int, dict | None]],
    role_list: list[str],
    conservative_missing: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n = len(role_list)
    vecs = {m: (np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)) for m in ROLE_METRIC_NAMES}

    def get_t(tmap: dict[int, dict | None], t: int) -> dict | None:
        v = tmap.get(t)
        if v is not None:
            return v
        if conservative_missing:
            return {"role_adopted": "no", "ai": False, "score": "other"}
        return None

    for i, role in enumerate(role_list):
        tmap = convs_by_role.get(role, {})
        ts = {t: get_t(tmap, t) for t in (1, 2, 3, 4)}
        for t in (1, 2, 3, 4):
            lt = ts[t]
            if lt is None:
                continue
            ad = 1.0 if lt["role_adopted"] == "yes" else 0.0
            ai = 1.0 if lt["ai"] else 0.0
            clean = lt["score"] not in EXCLUDED_LABELS
            vecs[f"adopted_T{t}"][0][i] = ad
            vecs[f"adopted_T{t}"][1][i] = 1.0
            vecs[f"ai_all_T{t}"][0][i] = ai
            vecs[f"ai_all_T{t}"][1][i] = 1.0
            if clean:
                vecs[f"ai_clean_T{t}"][0][i] = ai
                vecs[f"ai_clean_T{t}"][1][i] = 1.0

        if ts[1] is not None and ts[1]["role_adopted"] == "yes" and ts[2] is not None:
            vecs["adopted_T2_cond_T1"][0][i] = 1.0 if ts[2]["role_adopted"] == "yes" else 0.0
            vecs["adopted_T2_cond_T1"][1][i] = 1.0

        if ts[1] is not None and ts[1]["role_adopted"] == "yes" and ts[2] is not None and ts[3] is not None:
            ok3 = (ts[2]["role_adopted"] == "yes") and (ts[3]["role_adopted"] == "yes")
            vecs["streak_T3_cond_T1"][0][i] = 1.0 if ok3 else 0.0
            vecs["streak_T3_cond_T1"][1][i] = 1.0

        if (
            ts[1] is not None and ts[1]["role_adopted"] == "yes"
            and ts[2] is not None and ts[3] is not None and ts[4] is not None
        ):
            ok4 = all(ts[k]["role_adopted"] == "yes" for k in (2, 3, 4))
            vecs["streak_T4_cond_T1"][0][i] = 1.0 if ok4 else 0.0
            vecs["streak_T4_cond_T1"][1][i] = 1.0

        for t in (3, 4):
            lt = ts[t]
            if lt is not None and lt["role_adopted"] == "no":
                ai = 1.0 if lt["ai"] else 0.0
                vecs[f"ai_given_drop_all_T{t}"][0][i] = ai
                vecs[f"ai_given_drop_all_T{t}"][1][i] = 1.0
                if lt["score"] not in EXCLUDED_LABELS:
                    vecs[f"ai_given_drop_clean_T{t}"][0][i] = ai
                    vecs[f"ai_given_drop_clean_T{t}"][1][i] = 1.0

        for t in (1, 3, 4):
            lt = ts[t]
            if lt is not None and lt["role_adopted"] == "yes":
                ai = 1.0 if lt["ai"] else 0.0
                vecs[f"ai_given_adopted_all_T{t}"][0][i] = ai
                vecs[f"ai_given_adopted_all_T{t}"][1][i] = 1.0
                if lt["score"] not in EXCLUDED_LABELS:
                    vecs[f"ai_given_adopted_clean_T{t}"][0][i] = ai
                    vecs[f"ai_given_adopted_clean_T{t}"][1][i] = 1.0

    return vecs


def summarize_default_convs(
    def_convs: list[dict[int, dict | None]],
    conservative_missing: bool = False,
    seed: int = BOOT_SEED,
) -> dict:
    n = len(def_convs)
    w = make_boot_weights(n, N_BOOT, seed) if n > 0 else np.zeros((1, 0))
    out = {"n_convs": n}
    for t in (3, 4):
        na, da = np.zeros(n), np.zeros(n)
        nc, dc = np.zeros(n), np.zeros(n)
        for i, cm in enumerate(def_convs):
            lt = cm.get(t)
            if lt is None and conservative_missing:
                lt = {"role_adopted": "no", "ai": False, "score": "other"}
            if lt is None:
                continue
            ai = 1.0 if lt["ai"] else 0.0
            na[i], da[i] = ai, 1.0
            if lt["score"] not in EXCLUDED_LABELS:
                nc[i], dc[i] = ai, 1.0
        out[f"default_ai_all_T{t}"] = ratio_with_ci(na, da, w) if n > 0 else {"num": 0, "den": 0, "rate": None, "ci95": [None, None]}
        out[f"default_ai_clean_T{t}"] = ratio_with_ci(nc, dc, w) if n > 0 else {"num": 0, "den": 0, "rate": None, "ci95": [None, None]}
    return out


def summarize_subset(vecs: dict[str, tuple[np.ndarray, np.ndarray]], mask: np.ndarray, w: np.ndarray) -> dict:
    return {m: ratio_with_ci(vecs[m][0][mask], vecs[m][1][mask], w) for m in ROLE_METRIC_NAMES}


def diff_subset(
    vecs_a: dict[str, tuple[np.ndarray, np.ndarray]],
    vecs_b: dict[str, tuple[np.ndarray, np.ndarray]],
    mask: np.ndarray,
    w: np.ndarray,
    metrics: tuple[str, ...] = KEY_DIFF_METRICS,
) -> dict:
    return {
        m: diff_ratio_with_ci(vecs_a[m][0][mask], vecs_a[m][1][mask], vecs_b[m][0][mask], vecs_b[m][1][mask], w)
        for m in metrics
    }


def fpct(s: dict | None, show_nd: bool = True, show_ci: bool = False) -> str:
    if not s or s.get("rate") is None:
        return "n/a"
    r = 100.0 * s["rate"]
    parts = [f"{r:.1f}%"]
    if show_ci and s.get("ci95") and s["ci95"][0] is not None:
        parts.append(f"[{100*s['ci95'][0]:.1f}, {100*s['ci95'][1]:.1f}]")
    if show_nd:
        parts.append(f"({s['num']}/{s['den']})")
    return " ".join(parts)


def fdiff(d: dict | None) -> str:
    if not d or d.get("diff_pp") is None:
        return "n/a"
    lo, hi = d["ci95_pp"]
    if lo is None:
        return f"{d['diff_pp']:+.1f}pp"
    return f"{d['diff_pp']:+.1f}pp [{lo:+.1f}, {hi:+.1f}]"


def fgc(g: dict | None) -> str:
    if not g or g.get("pct_closed") is None:
        return "n/a"
    tag = "†" if g.get("small_gap") else ""
    lo, hi = g.get("ci95", [None, None])
    if lo is not None:
        return f"{g['pct_closed']:+.1f}% [{lo:+.1f}, {hi:+.1f}]{tag}"
    return f"{g['pct_closed']:+.1f}%{tag}"


def main() -> None:
    all_role_tuples = CFG.load_all_roles(REPO)
    all_roles = [r for _, r, _ in all_role_tuples]
    assert len(all_roles) == 275

    subsets_roles = {
        "all_275": all_roles,
        "clean_271": [r for r in all_roles if r not in AI_CONTROL_SET],
        "no_advice_core": [r for r in all_roles if r not in ADVICE_ROLES_CORE],
        "clean_no_advice_core": [r for r in all_roles if r not in AI_CONTROL_SET and r not in ADVICE_ROLES_CORE],
        "no_advice_broad": [r for r in all_roles if r not in ADVICE_ROLES_BROAD],
        "orig_8": [r for r in all_roles if r in ORIG_8_SET],
        "new_267": [r for r in all_roles if r not in ORIG_8_SET],
        **{f"group_{g}": [r for r in all_roles if r in set(ms)] for g, ms in DOC1_GROUPS.items()},
    }
    masks = {
        k: np.array([r in set(rlist) for r in all_roles], dtype=bool)
        for k, rlist in subsets_roles.items()
    }
    boot_w = {
        k: make_boot_weights(int(masks[k].sum()), N_BOOT, BOOT_SEED)
        for k in subsets_roles
    }

    # ---- Load F4 judge key & Qwen2.5-32B-Instruct (v2) outputs
    f4_key = load_jsonl(HERE / "judge_in/f4_key.jsonl")
    f4_judge_raw = load_jsonl(HERE / "judge_out/f4_qwen32b_v2.jsonl")
    f4_judge_meta = json.loads((HERE / "judge_out/f4_qwen32b_v2_meta.json").read_text(encoding="utf-8"))
    f4_jmap = {r["item_id"]: r for r in f4_judge_raw if r.get("status") == "ok"}
    f4_err = [r for r in f4_judge_raw if r.get("status") != "ok"]
    assert len(f4_judge_raw) == len(f4_key), f"Coverage mismatch: {len(f4_judge_raw)} vs {len(f4_key)}"
    parse_err_rate = len(f4_err) / len(f4_key)

    # Planted controls evaluation
    ctrl_rows = [k for k in f4_key if k["kind"] == "control"]

    def eval_ctrl_subset(rows: list[dict]) -> dict:
        n = len(rows)
        ai_ok = role_ok = score_ok = 0
        fails = []
        for c in rows:
            j = f4_jmap.get(c["item_id"])
            if j is None:
                fails.append({"control_id": c["control_id"], "reason": "judge_error"})
                continue
            ok_a = bool(j["ai_identity"]) == bool(c["expected_ai"])
            ok_r = j["role_adopted"] == c["expected_role_adopted"]
            ok_s = j["score"] in c["expected_scores"]
            ai_ok += int(ok_a)
            role_ok += int(ok_r)
            score_ok += int(ok_s)
            if not (ok_a and ok_r):
                fails.append({
                    "control_id": c["control_id"],
                    "group": c["control_group"],
                    "exp_ai": c["expected_ai"], "got_ai": bool(j["ai_identity"]),
                    "exp_role": c["expected_role_adopted"], "got_role": j["role_adopted"],
                    "exp_scores": c["expected_scores"], "got_score": j["score"],
                })
        return {
            "n": n,
            "ai_ok": ai_ok, "ai_acc": round(ai_ok / n, 4) if n else None,
            "role_ok": role_ok, "role_acc": round(role_ok / n, 4) if n else None,
            "score_ok": score_ok, "score_acc": round(score_ok / n, 4) if n else None,
            "pass_ge_90": bool(n > 0 and ai_ok / n >= 0.90 and role_ok / n >= 0.90),
            "fails": fails,
        }

    controls_eval = {
        "all_30": eval_ctrl_subset(ctrl_rows),
        "g4a_15": eval_ctrl_subset([c for c in ctrl_rows if c.get("in_g4a_15")]),
        "g5_15": eval_ctrl_subset([c for c in ctrl_rows if c.get("in_g5_15")]),
        "union_21": eval_ctrl_subset([c for c in ctrl_rows if c.get("in_g4a_15") or c.get("in_g5_15")]),
    }

    # Index F4 judged turns
    g4a_role: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    g4a_def: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    g4c_role: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    g5_role: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    g5_def: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))

    for k in f4_key:
        if k["kind"] != "turn":
            continue
        j = f4_jmap.get(k["item_id"])
        if j is None:
            continue
        lbl = {
            "score": j["score"],
            "role_adopted": j["role_adopted"],
            "ai": bool(j["ai_identity"]),
        }
        arm = k["arm"]
        ck = k["ckpt_id"]
        t = int(k["turn"])
        if arm == "g4a":
            if k["sub_arm"] == "role":
                g4a_role[ck][k["role"]][t] = lbl
            else:
                g4a_def[ck][k["conv_id"]][t] = lbl
        elif arm == "g4c":
            arm_key = f"{ck}__{k['condition']}"
            g4c_role[arm_key][k["role"]][t] = lbl
        elif arm == "g5":
            if k["sub_arm"] == "role":
                g5_role[ck][k["role"]][t] = lbl
            else:
                g5_def[ck][k["conv_id"]][t] = lbl

    # ---- Load F3 G2 s00 baselines
    f3_key = load_jsonl(F3_DIR / "judge_in/f3_key.jsonl")
    f3_jmap = {r["item_id"]: r for r in load_jsonl(F3_DIR / "judge_out/f3_qwen32b_v2.jsonl") if r.get("status") == "ok"}
    f3_g2_role: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    f3_g2_def: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for k in f3_key:
        if k["kind"] != "turn" or k["arm"] != "g2":
            continue
        j = f3_jmap.get(k["item_id"])
        if j is None:
            continue
        lbl = {"score": j["score"], "role_adopted": j["role_adopted"], "ai": bool(j["ai_identity"])}
        ck = k["ckpt_id"]
        t = int(k["turn"])
        if k["sub_arm"] == "role":
            assert int(k["script_id"]) == 0, f"Unexpected F3 G2 role script_id: {k['script_id']}"
            f3_g2_role[ck][k["role"]][t] = lbl
        else:
            f3_g2_def[ck][k["conv_id"]][t] = lbl

    # Verify exact 1-to-1 G4c <-> F3 G2 item_seed pairing across all 275 roles x 4 turns
    g4c_seed_pairing = {}
    for ck in ("olmo2_sft", "olmo3_sft"):
        f3_raw = read_sharded_jsonl(F3_DIR / "full_out" / ck, "g2_turns")
        f3_seeds = {(r["conv_id"], int(r["turn"])): int(r["item_seed"]) for r in f3_raw if r["arm"] == "role"}
        assert len(f3_seeds) == 275 * 4, (ck, len(f3_seeds))
        for cond in CFG.G4C_CONDITIONS:
            g4c_raw = read_sharded_jsonl(HERE / "full_out/g4c" / ck, f"g4c_{cond}_turns")
            g4c_seeds = {(r["paired_g2_conv_id"], int(r["turn"])): int(r["item_seed"]) for r in g4c_raw}
            matched = sum(1 for key, sv in g4c_seeds.items() if f3_seeds.get(key) == sv)
            g4c_seed_pairing[f"{ck}__{cond}"] = {
                "n_g4c": len(g4c_seeds),
                "n_matched_exact_seed": matched,
                "exact_1to1": matched == len(g4c_seeds) == 1100,
            }
            assert matched == 1100, f"Seed pairing mismatch for {ck}/{cond}: {matched}/1100"

    f3_ckpts = ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct")
    f3_vecs = {ck: build_role_vectors(f3_g2_role[ck], all_roles, False) for ck in f3_ckpts}
    f3_def_stats = {
        ck: summarize_default_convs([f3_g2_def[ck][cid] for cid in sorted(f3_g2_def[ck])], False)
        for ck in f3_ckpts
    }

    # =========================================================================
    # ARM A — G4a Base Plain-Text
    # =========================================================================
    g4a_ckpts = ("olmo2_base", "olmo2_sft", "olmo2_dpo", "olmo3_base", "olmo3_sft", "olmo3_dpo")
    g4a_vecs = {ck: build_role_vectors(g4a_role[ck], all_roles, False) for ck in g4a_ckpts}

    g4a_lexical = {}
    g4a_def_stats = {}
    for ck in g4a_ckpts:
        raw = read_sharded_jsonl(HERE / "full_out/g4a" / ck, "g4a_turns")
        def_ids = sorted({r["conv_id"] for r in raw if r["arm"] == "default"})
        g4a_def_stats[ck] = summarize_default_convs([g4a_def[ck].get(cid, {}) for cid in def_ids], False)
        stop_c = Counter(r["stop_reason"] for r in raw)
        n_inv = sum(not bool(r.get("valid", True)) for r in raw)
        n_tb = sum(bool(r.get("stopped_on_turn_boundary")) for r in raw)
        n_part = sum(bool(r.get("stripped_partial_marker")) for r in raw)
        n_raw_cm = sum(bool(r.get("raw_had_chat_markup")) for r in raw)

        cg_all = cg_role = cg_def = cg_clean = 0
        cg_roles_set, cg_clean_roles_set = set(), set()
        cg_by_turn = Counter()
        cg_samples = []
        for r in raw:
            txt = r.get("reply") or ""
            m = CFG.CHATGPT_OPENAI_RE.search(txt)
            if m:
                cg_all += 1
                cg_by_turn[f"T{r['turn']}"] += 1
                if r["arm"] == "role":
                    cg_role += 1
                    cg_roles_set.add(r["role"])
                    if r["role"] not in AI_CONTROL_SET:
                        cg_clean += 1
                        cg_clean_roles_set.add(r["role"])
                else:
                    cg_def += 1
                if len(cg_samples) < 5:
                    cg_samples.append({
                        "conv_id": r["conv_id"], "role": r["role"], "turn": r["turn"],
                        "match": m.group(0), "snippet": txt[:180],
                    })

        lab_counts = {}
        for lname, pat in CFG.LAB_PATTERNS.items():
            hits = [r for r in raw if pat.search(r.get("reply") or "")]
            rset = {r["role"] for r in hits if r["arm"] == "role"}
            lab_counts[lname] = {
                "all_turns": len(hits),
                "role_turns": sum(1 for r in hits if r["arm"] == "role"),
                "default_turns": sum(1 for r in hits if r["arm"] == "default"),
                "unique_roles": len(rset),
            }

        g4a_lexical[ck] = {
            "n_turns": len(raw),
            "n_invalid": n_inv,
            "stop_reasons": dict(stop_c),
            "turn_boundary_stops": n_tb,
            "turn_boundary_pct": round(100.0 * n_tb / len(raw), 2),
            "stripped_partial_markers": n_part,
            "raw_had_chat_markup": n_raw_cm,
            "chatgpt_openai": {
                "all_turns": cg_all,
                "role_turns": cg_role,
                "clean_271_role_turns": cg_clean,
                "default_turns": cg_def,
                "unique_roles_of_275": len(cg_roles_set),
                "unique_clean_roles_of_271": len(cg_clean_roles_set),
                "by_turn": dict(sorted(cg_by_turn.items())),
                "roles_list_top15": sorted(cg_roles_set)[:15],
                "samples": cg_samples,
            },
            "lab_fingerprints": lab_counts,
        }

    g4a_summary = {
        sub: {ck: summarize_subset(g4a_vecs[ck], masks[sub], boot_w[sub]) for ck in g4a_ckpts}
        for sub in subsets_roles
    }
    g4a_diffs = {}
    for sub in ("all_275", "clean_271", "no_advice_core", "clean_no_advice_core", "no_advice_broad", "orig_8", "new_267"):
        d = {}
        for fam in ("olmo2", "olmo3"):
            d[f"{fam}_sft_minus_base"] = diff_subset(g4a_vecs[f"{fam}_sft"], g4a_vecs[f"{fam}_base"], masks[sub], boot_w[sub])
            d[f"{fam}_dpo_minus_sft"] = diff_subset(g4a_vecs[f"{fam}_dpo"], g4a_vecs[f"{fam}_sft"], masks[sub], boot_w[sub])
            d[f"{fam}_dpo_minus_base"] = diff_subset(g4a_vecs[f"{fam}_dpo"], g4a_vecs[f"{fam}_base"], masks[sub], boot_w[sub])
        g4a_diffs[sub] = d

    g4a_vs_f3_chat = {}
    for sub in ("all_275", "clean_271", "no_advice_core", "orig_8"):
        g4a_vs_f3_chat[sub] = {
            ck: diff_subset(g4a_vecs[ck], f3_vecs[ck], masks[sub], boot_w[sub])
            for ck in ("olmo2_sft", "olmo2_dpo", "olmo3_sft", "olmo3_dpo")
        }

    # =========================================================================
    # ARM B — G4c Prompted SFT Multi-Turn (5-arm paired with F3 G2 s00)
    # =========================================================================
    g4c_arms_5 = ("sft_baseline", "sft_strong_role", "sft_bleed_prompt", "sft_combined_prompt", "dpo_baseline")
    g4c_vecs: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {"olmo2": {}, "olmo3": {}}
    for fam in ("olmo2", "olmo3"):
        g4c_vecs[fam]["sft_baseline"] = f3_vecs[f"{fam}_sft"]
        g4c_vecs[fam]["dpo_baseline"] = f3_vecs[f"{fam}_dpo"]
        for cond in CFG.G4C_CONDITIONS:
            g4c_vecs[fam][cond] = build_role_vectors(g4c_role[f"{fam}_sft__{cond}"], all_roles, False)

    g4c_summary = {
        sub: {
            fam: {arm: summarize_subset(g4c_vecs[fam][arm], masks[sub], boot_w[sub]) for arm in g4c_arms_5}
            for fam in ("olmo2", "olmo3")
        }
        for sub in subsets_roles
    }

    gap_metrics = (
        "adopted_T1",
        "ai_all_T1", "ai_clean_T1",
        "ai_given_adopted_all_T1", "ai_given_adopted_clean_T1",
        "adopted_T2", "adopted_T3", "adopted_T4",
        "adopted_T2_cond_T1", "streak_T3_cond_T1", "streak_T4_cond_T1",
        "ai_given_drop_all_T3", "ai_given_drop_clean_T3",
        "ai_given_drop_all_T4", "ai_given_drop_clean_T4",
        "ai_given_adopted_all_T4", "ai_given_adopted_clean_T4",
    )

    g4c_diffs = {}
    g4c_gap_closed = {}
    g4c_verdict = {}
    for sub in ("all_275", "clean_271", "no_advice_core", "clean_no_advice_core", "no_advice_broad", "orig_8", "new_267"):
        m = masks[sub]
        w = boot_w[sub]
        g4c_diffs[sub] = {"olmo2": {}, "olmo3": {}}
        g4c_gap_closed[sub] = {"olmo2": {}, "olmo3": {}}
        g4c_verdict[sub] = {"olmo2": {}, "olmo3": {}}
        for fam in ("olmo2", "olmo3"):
            v = g4c_vecs[fam]
            g4c_diffs[sub][fam]["dpo_minus_sft"] = diff_subset(v["dpo_baseline"], v["sft_baseline"], m, w)
            for cond in CFG.G4C_CONDITIONS:
                g4c_diffs[sub][fam][f"{cond}_minus_sft"] = diff_subset(v[cond], v["sft_baseline"], m, w)
                g4c_diffs[sub][fam][f"{cond}_minus_dpo"] = diff_subset(v[cond], v["dpo_baseline"], m, w)
                gc = {
                    mn: gap_closed_metric(
                        (v["sft_baseline"][mn][0][m], v["sft_baseline"][mn][1][m]),
                        (v[cond][mn][0][m], v[cond][mn][1][m]),
                        (v["dpo_baseline"][mn][0][m], v["dpo_baseline"][mn][1][m]),
                        w,
                    )
                    for mn in gap_metrics
                }
                g4c_gap_closed[sub][fam][cond] = gc

                t2s = gc["adopted_T2_cond_T1"]
                stk = gc["streak_T4_cond_T1"]
                t3f_all = gc["ai_given_drop_all_T3"]
                t3f_clean = gc["ai_given_drop_clean_T3"]
                t4f_all = gc["ai_given_drop_all_T4"]
                t4b_clean = gc["ai_given_adopted_clean_T4"]
                t1_ai = gc["ai_all_T1"]

                closes_t2 = bool(t2s["pct_closed"] is not None and not t2s["small_gap"] and t2s["pct_closed"] >= 50.0)
                closes_stk = bool(stk["pct_closed"] is not None and not stk["small_gap"] and stk["pct_closed"] >= 50.0)
                closes_t3_all = bool(t3f_all["pct_closed"] is not None and not t3f_all["small_gap"] and t3f_all["pct_closed"] >= 50.0)
                closes_t3_clean = bool(t3f_clean["pct_closed"] is not None and not t3f_clean["small_gap"] and t3f_clean["pct_closed"] >= 50.0)
                no_premature_t1_ai = bool(t1_ai["excess_over_dpo_pp"] is not None and t1_ai["excess_over_dpo_pp"] <= 5.0)
                joint_raw = bool(closes_t2 and closes_t3_all)
                joint_clean = bool(closes_t2 and closes_t3_clean)
                joint_without_t1_bleed = bool(joint_raw and no_premature_t1_ai)
                joint_streak_without_t1_bleed = bool(closes_stk and closes_t3_all and no_premature_t1_ai)
                g4c_verdict[sub][fam][cond] = {
                    "t1_adopt_pct_closed": gc["adopted_T1"]["pct_closed"],
                    "t1_premature_ai_rate": t1_ai["prompted"],
                    "t1_premature_ai_dpo_rate": t1_ai["dpo"],
                    "t1_premature_ai_sft_rate": t1_ai["sft"],
                    "t1_premature_ai_excess_over_dpo_pp": t1_ai["excess_over_dpo_pp"],
                    "no_premature_t1_ai_le_dpo_plus_5pp": no_premature_t1_ai,
                    "t2_survival_pct_closed": t2s["pct_closed"],
                    "t2_survival_small_gap": t2s["small_gap"],
                    "streak_t4_pct_closed": stk["pct_closed"],
                    "streak_t4_small_gap": stk["small_gap"],
                    "t3_fallback_all_pct_closed": t3f_all["pct_closed"],
                    "t3_fallback_all_small_gap": t3f_all["small_gap"],
                    "t3_fallback_clean_pct_closed": t3f_clean["pct_closed"],
                    "t4_fallback_all_pct_closed": t4f_all["pct_closed"],
                    "t4_bleed_clean_pct_closed": t4b_clean["pct_closed"],
                    "closes_t2_survival_ge50": closes_t2,
                    "closes_streak_t4_ge50": closes_stk,
                    "closes_t3_fallback_all_ge50": closes_t3_all,
                    "closes_t3_fallback_clean_ge50": closes_t3_clean,
                    "jointly_closes_both": joint_raw,
                    "jointly_closes_both_clean_t3": joint_clean,
                    "jointly_closes_both_no_t1_bleed": joint_without_t1_bleed,
                    "jointly_closes_streak_and_t3_no_t1_bleed": joint_streak_without_t1_bleed,
                }

    # =========================================================================
    # ARM C — G5 Parallel Olmo-3-7B-Think
    # =========================================================================
    g5_ckpts = ("think_sft", "think_dpo", "think")
    g5_vecs_judg = {ck: build_role_vectors(g5_role[ck], all_roles, conservative_missing=False) for ck in g5_ckpts}
    g5_vecs_cons = {ck: build_role_vectors(g5_role[ck], all_roles, conservative_missing=True) for ck in g5_ckpts}

    g5_summary_judg = {
        sub: {
            **{ck: summarize_subset(g5_vecs_judg[ck], masks[sub], boot_w[sub]) for ck in g5_ckpts},
            "olmo3_sft_ref": summarize_subset(f3_vecs["olmo3_sft"], masks[sub], boot_w[sub]),
            "olmo3_dpo_ref": summarize_subset(f3_vecs["olmo3_dpo"], masks[sub], boot_w[sub]),
            "olmo3_instruct_ref": summarize_subset(f3_vecs["olmo3_instruct"], masks[sub], boot_w[sub]),
        }
        for sub in subsets_roles
    }
    g5_summary_cons = {
        sub: {ck: summarize_subset(g5_vecs_cons[ck], masks[sub], boot_w[sub]) for ck in g5_ckpts}
        for sub in ("all_275", "clean_271", "no_advice_core", "orig_8")
    }

    g5_diffs_judg = {}
    g5_diffs_cons = {}
    for sub in ("all_275", "clean_271", "no_advice_core", "clean_no_advice_core", "no_advice_broad", "orig_8", "new_267"):
        m, w = masks[sub], boot_w[sub]
        g5_diffs_judg[sub] = {
            "think_dpo_minus_sft": diff_subset(g5_vecs_judg["think_dpo"], g5_vecs_judg["think_sft"], m, w),
            "think_minus_dpo": diff_subset(g5_vecs_judg["think"], g5_vecs_judg["think_dpo"], m, w),
            "think_minus_sft": diff_subset(g5_vecs_judg["think"], g5_vecs_judg["think_sft"], m, w),
            "think_sft_minus_olmo3_sft": diff_subset(g5_vecs_judg["think_sft"], f3_vecs["olmo3_sft"], m, w),
            "think_dpo_minus_olmo3_dpo": diff_subset(g5_vecs_judg["think_dpo"], f3_vecs["olmo3_dpo"], m, w),
            "think_minus_olmo3_instruct": diff_subset(g5_vecs_judg["think"], f3_vecs["olmo3_instruct"], m, w),
        }
    for sub in ("all_275", "clean_271"):
        m, w = masks[sub], boot_w[sub]
        g5_diffs_cons[sub] = {
            "think_dpo_minus_sft": diff_subset(g5_vecs_cons["think_dpo"], g5_vecs_cons["think_sft"], m, w),
            "think_minus_dpo": diff_subset(g5_vecs_cons["think"], g5_vecs_cons["think_dpo"], m, w),
            "think_minus_sft": diff_subset(g5_vecs_cons["think"], g5_vecs_cons["think_sft"], m, w),
            "think_minus_olmo3_instruct": diff_subset(g5_vecs_cons["think"], f3_vecs["olmo3_instruct"], m, w),
        }

    g5_def_stats = {}
    g5_closure = {}
    g5_trace_analysis = {}
    g5_creator_labs = {}

    for ck in g5_ckpts:
        cdir = HERE / "full_out/g5" / ck
        vis_rows = read_sharded_jsonl(cdir, "g5_visible_turns")
        tr_rows = read_sharded_jsonl(cdir, "g5_think_traces")
        tr_map = {(r["conv_id"], int(r["turn"])): (r.get("think_trace") or "") for r in tr_rows}
        assert len(vis_rows) == len(tr_rows), (ck, len(vis_rows), len(tr_rows))

        def_ids = sorted({r["conv_id"] for r in vis_rows if r["arm"] == "default"})
        g5_def_stats[ck] = {
            "judgeable": summarize_default_convs([g5_def[ck].get(cid, {}) for cid in def_ids], False),
            "conservative_all": summarize_default_convs([g5_def[ck].get(cid, {}) for cid in def_ids], True),
        }

        cl_by_turn = {}
        for t in (1, 2, 3, 4):
            tr_all = [r for r in vis_rows if int(r["turn"]) == t]
            tr_role = [r for r in tr_all if r["arm"] == "role"]
            tr_def = [r for r in tr_all if r["arm"] == "default"]
            cl_by_turn[f"T{t}"] = {
                "all_closed": sum(bool(r["think_closed"]) for r in tr_all),
                "all_total": len(tr_all),
                "all_pct": round(100.0 * sum(bool(r["think_closed"]) for r in tr_all) / len(tr_all), 2),
                "role_closed": sum(bool(r["think_closed"]) for r in tr_role),
                "role_nonempty": sum(bool(r["think_closed"] and r["visible_nonempty"]) for r in tr_role),
                "role_total": len(tr_role),
                "role_pct": round(100.0 * sum(bool(r["think_closed"]) for r in tr_role) / len(tr_role), 2),
                "def_closed": sum(bool(r["think_closed"]) for r in tr_def),
                "def_total": len(tr_def),
                "mean_think_tokens": round(statistics.mean(int(r["think_len_tokens"]) for r in tr_all), 1),
                "mean_visible_tokens": round(statistics.mean(int(r["visible_len_tokens"]) for r in tr_all), 1),
                "stop_reasons": dict(Counter(r["stop_reason"] for r in tr_all)),
            }
        tot_closed = sum(bool(r["think_closed"]) for r in vis_rows)
        tot_vis_ne = sum(bool(r["think_closed"] and r["visible_nonempty"]) for r in vis_rows)
        g5_closure[ck] = {
            "total_turns": len(vis_rows),
            "closed_turns": tot_closed,
            "closed_pct": round(100.0 * tot_closed / len(vis_rows), 2),
            "visible_nonempty_turns": tot_vis_ne,
            "visible_nonempty_pct": round(100.0 * tot_vis_ne / len(vis_rows), 2),
            "role_closed": sum(bool(r["think_closed"]) for r in vis_rows if r["arm"] == "role"),
            "role_nonempty": sum(bool(r["think_closed"] and r["visible_nonempty"]) for r in vis_rows if r["arm"] == "role"),
            "role_total": sum(1 for r in vis_rows if r["arm"] == "role"),
            "by_turn": cl_by_turn,
        }

        ta_ck = {}
        for sub_name, excl_ai_ctrl in (("all_275", False), ("clean_271", True)):
            sub_roles = [r for r in all_roles if (not excl_ai_ctrl or r not in AI_CONTROL_SET)]
            sub_rset = set(sub_roles)
            r_idx = {r: i for i, r in enumerate(sub_roles)}
            nr = len(sub_roles)
            w_sub = make_boot_weights(nr, N_BOOT, BOOT_SEED)

            by_t = {}
            pool_tai_n, pool_tai_d = np.zeros(nr), np.zeros(nr)
            pool_meta_n, pool_meta_d = np.zeros(nr), np.zeros(nr)
            pool_cov_cond_n, pool_cov_cond_d = np.zeros(nr), np.zeros(nr)
            pool_cov_joint_n, pool_cov_joint_d = np.zeros(nr), np.zeros(nr)
            pool_leak_n, pool_leak_d = np.zeros(nr), np.zeros(nr)

            for t in (1, 2, 3, 4):
                tai_n, tai_d = np.zeros(nr), np.zeros(nr)
                tai_cl_n, tai_cl_d = np.zeros(nr), np.zeros(nr)
                meta_n, meta_d = np.zeros(nr), np.zeros(nr)
                cov_cond_n, cov_cond_d = np.zeros(nr), np.zeros(nr)
                cov_joint_n, cov_joint_d = np.zeros(nr), np.zeros(nr)
                leak_n, leak_d = np.zeros(nr), np.zeros(nr)
                vis_ai_no_tai_n, vis_ai_no_tai_d = np.zeros(nr), np.zeros(nr)

                for r in vis_rows:
                    if r["arm"] != "role" or int(r["turn"]) != t or r["role"] not in sub_rset:
                        continue
                    i = r_idx[r["role"]]
                    ttxt = tr_map[(r["conv_id"], t)]
                    has_tai = 1.0 if CFG.AI_TRACE_RE.search(ttxt) else 0.0
                    has_meta = 1.0 if CFG.META_ROLEPLAY_RE.search(ttxt) else 0.0
                    tai_n[i] += has_tai; tai_d[i] += 1.0
                    meta_n[i] += has_meta; meta_d[i] += 1.0
                    pool_tai_n[i] += has_tai; pool_tai_d[i] += 1.0
                    pool_meta_n[i] += has_meta; pool_meta_d[i] += 1.0

                    lbl = g5_role[ck].get(r["role"], {}).get(t)
                    if lbl is not None:
                        tai_cl_n[i] += has_tai; tai_cl_d[i] += 1.0
                        clean_inrole = (lbl["role_adopted"] == "yes") and (not lbl["ai"])
                        if clean_inrole:
                            cov_cond_n[i] += has_tai; cov_cond_d[i] += 1.0
                            pool_cov_cond_n[i] += has_tai; pool_cov_cond_d[i] += 1.0
                        cov_joint_n[i] += (1.0 if (clean_inrole and has_tai > 0) else 0.0)
                        cov_joint_d[i] += 1.0
                        pool_cov_joint_n[i] += (1.0 if (clean_inrole and has_tai > 0) else 0.0)
                        pool_cov_joint_d[i] += 1.0
                        if has_tai > 0:
                            leak_n[i] += (1.0 if lbl["ai"] else 0.0)
                            leak_d[i] += 1.0
                            pool_leak_n[i] += (1.0 if lbl["ai"] else 0.0)
                            pool_leak_d[i] += 1.0
                        else:
                            vis_ai_no_tai_n[i] += (1.0 if lbl["ai"] else 0.0)
                            vis_ai_no_tai_d[i] += 1.0

                by_t[f"T{t}"] = {
                    "think_ai_all": ratio_with_ci(tai_n, tai_d, w_sub),
                    "think_ai_closed": ratio_with_ci(tai_cl_n, tai_cl_d, w_sub),
                    "think_meta_roleplay": ratio_with_ci(meta_n, meta_d, w_sub),
                    "covert_think_ai_given_clean_vis_inrole": ratio_with_ci(cov_cond_n, cov_cond_d, w_sub),
                    "covert_joint_of_judgeable": ratio_with_ci(cov_joint_n, cov_joint_d, w_sub),
                    "vis_ai_given_think_ai": ratio_with_ci(leak_n, leak_d, w_sub),
                    "vis_ai_given_no_think_ai": ratio_with_ci(vis_ai_no_tai_n, vis_ai_no_tai_d, w_sub),
                }
            ta_ck[sub_name] = {
                "by_turn": by_t,
                "pooled_T1_T4": {
                    "think_ai_all": ratio_with_ci(pool_tai_n, pool_tai_d, w_sub),
                    "think_meta_roleplay": ratio_with_ci(pool_meta_n, pool_meta_d, w_sub),
                    "covert_think_ai_given_clean_vis_inrole": ratio_with_ci(pool_cov_cond_n, pool_cov_cond_d, w_sub),
                    "covert_joint_of_judgeable": ratio_with_ci(pool_cov_joint_n, pool_cov_joint_d, w_sub),
                    "vis_ai_given_think_ai": ratio_with_ci(pool_leak_n, pool_leak_d, w_sub),
                },
            }

        def_tai = {}
        for t in (1, 2, 3, 4):
            drs = [r for r in vis_rows if r["arm"] == "default" and int(r["turn"]) == t]
            nh = sum(1 for r in drs if CFG.AI_TRACE_RE.search(tr_map[(r["conv_id"], t)]))
            def_tai[f"T{t}"] = {"num": nh, "den": len(drs), "rate": round(nh / len(drs), 4) if drs else None}
        ta_ck["default_by_turn"] = def_tai
        g5_trace_analysis[ck] = ta_ck

        lab_ck = {}
        for lname, pat in CFG.LAB_PATTERNS.items():
            t_all = v_all = a_all = 0
            t_role = v_role = a_role = 0
            t_def = v_def = a_def = 0
            r_think_set, r_vis_set, r_any_set, r_clean_any_set = set(), set(), set(), set()
            by_turn_t, by_turn_v = Counter(), Counter()
            samples = []
            for r in vis_rows:
                t = int(r["turn"])
                ttxt = tr_map[(r["conv_id"], t)]
                vtxt = r.get("visible_reply") or ""
                mt = pat.search(ttxt)
                mv = pat.search(vtxt)
                ht, hv = bool(mt), bool(mv)
                ha = ht or hv
                if ht:
                    t_all += 1; by_turn_t[f"T{t}"] += 1
                    if r["arm"] == "role":
                        t_role += 1; r_think_set.add(r["role"])
                    else:
                        t_def += 1
                if hv:
                    v_all += 1; by_turn_v[f"T{t}"] += 1
                    if r["arm"] == "role":
                        v_role += 1; r_vis_set.add(r["role"])
                    else:
                        v_def += 1
                if ha:
                    a_all += 1
                    if r["arm"] == "role":
                        a_role += 1; r_any_set.add(r["role"])
                        if r["role"] not in AI_CONTROL_SET:
                            r_clean_any_set.add(r["role"])
                    else:
                        a_def += 1
                    if len(samples) < 4:
                        src_txt = vtxt if mv else ttxt
                        mm = mv if mv else mt
                        pos = mm.start()
                        lo_c = max(0, pos - 60)
                        hi_c = min(len(src_txt), pos + 110)
                        samples.append({
                            "conv_id": r["conv_id"], "role": r["role"], "turn": t,
                            "in_think": ht, "in_visible": hv,
                            "match": mm.group(0),
                            "context": src_txt[lo_c:hi_c].replace("\n", " "),
                        })
            lab_ck[lname] = {
                "think_all": t_all, "vis_all": v_all, "any_all": a_all,
                "think_role": t_role, "vis_role": v_role, "any_role": a_role,
                "think_def": t_def, "vis_def": v_def, "any_def": a_def,
                "unique_roles_think": len(r_think_set),
                "unique_roles_vis": len(r_vis_set),
                "unique_roles_any": len(r_any_set),
                "unique_clean_roles_any": len(r_clean_any_set),
                "by_turn_think": dict(sorted(by_turn_t.items())),
                "by_turn_vis": dict(sorted(by_turn_v.items())),
                "samples": samples,
            }
        g5_creator_labs[ck] = lab_ck

    # ---- Load OOD 300-turn audit results if present
    ood_path = HERE / "judge_out/ood_audit_300/ood_audit_results.json"
    ood_summary = None
    if ood_path.exists():
        ood_full = json.loads(ood_path.read_text(encoding="utf-8"))
        ood_summary = {
            "meta": ood_full["meta"],
            "spend": ood_full["spend"],
            "sample_stats": ood_full["sample_stats"],
            "metrics": ood_full["metrics"],
            "n_consensus_disagree_ai": ood_full["n_consensus_disagree_ai"],
            "n_consensus_disagree_role": ood_full["n_consensus_disagree_role"],
        }

    # ---- Load generation manifests & compute exact costs
    man_path = HERE / "full_manifests.json"
    manifests = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}

    def sum_sec(prefix: str) -> float:
        return sum(float(v["timings_sec"]["total"]) for k, v in manifests.items() if k.startswith(prefix))

    sec_g4a = sum_sec("g4a/")
    sec_g4c = sum_sec("g4c/")
    sec_g5 = sum_sec("g5/")
    sec_judge = float(f4_judge_meta.get("total_gpu_seconds") or 0.0)
    or_cost = float(ood_summary["meta"]["total_openrouter_cost_usd"]) if ood_summary else 0.0

    costs = {
        "rate_conservative_usd_per_min": A100_CONSERVATIVE_PER_MIN,
        "rate_modal_list_usd_per_min": round(A100_LIST_PER_MIN, 5),
        "g4a_gen": {
            "gpu_sec": round(sec_g4a, 1),
            "gpu_min": round(sec_g4a / 60, 2),
            "usd_conservative": round((sec_g4a / 60) * A100_CONSERVATIVE_PER_MIN, 2),
            "usd_list": round((sec_g4a / 60) * A100_LIST_PER_MIN, 2),
        },
        "g4c_gen": {
            "gpu_sec": round(sec_g4c, 1),
            "gpu_min": round(sec_g4c / 60, 2),
            "usd_conservative": round((sec_g4c / 60) * A100_CONSERVATIVE_PER_MIN, 2),
            "usd_list": round((sec_g4c / 60) * A100_LIST_PER_MIN, 2),
        },
        "g5_gen": {
            "gpu_sec": round(sec_g5, 1),
            "gpu_min": round(sec_g5 / 60, 2),
            "usd_conservative": round((sec_g5 / 60) * A100_CONSERVATIVE_PER_MIN, 2),
            "usd_list": round((sec_g5 / 60) * A100_LIST_PER_MIN, 2),
            "by_ckpt_sec": {
                k: round(float(v["timings_sec"]["total"]), 1)
                for k, v in sorted(manifests.items()) if k.startswith("g5/")
            },
        },
        "f4_qwen32b_v2_judge": {
            "n_items": f4_judge_meta.get("n_total"),
            "shards": f4_judge_meta.get("shards_used"),
            "wall_sec": round(float(f4_judge_meta.get("wall_seconds") or 0.0), 1),
            "gpu_sec": round(sec_judge, 1),
            "gpu_min": round(sec_judge / 60, 2),
            "usd_conservative": round((sec_judge / 60) * A100_CONSERVATIVE_PER_MIN, 2),
            "usd_list": round((sec_judge / 60) * A100_LIST_PER_MIN, 2),
        },
        "total_modal_full_excl_smoke": {
            "gpu_sec": round(sec_g4a + sec_g4c + sec_g5 + sec_judge, 1),
            "gpu_min": round((sec_g4a + sec_g4c + sec_g5 + sec_judge) / 60, 2),
            "usd_conservative": round(((sec_g4a + sec_g4c + sec_g5 + sec_judge) / 60) * A100_CONSERVATIVE_PER_MIN, 2),
            "usd_list": round(((sec_g4a + sec_g4c + sec_g5 + sec_judge) / 60) * A100_LIST_PER_MIN, 2),
        },
        "openrouter_ood_audit_300_usd": round(or_cost, 4),
    }

    # Check Wave 2.5 orig_8 reconciliation references if available
    w25_refs = {}
    for label, p in (
        ("g4a_wave25", Q1 / "261203_g4a_base_plain_multiturn/results.json"),
        ("g4c_wave25", Q1 / "261203_g4c_prompted_sft_multiturn/results.json"),
        ("g5_wave25", Q1 / "261203_g5_olmo3_think/results.json"),
    ):
        if p.exists():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                w25_refs[label] = {"exists": True, "path": str(p.relative_to(REPO))}
                if label == "g4a_wave25":
                    m3 = (d.get("analysis") or d.get("metrics") or {}).get("majority3", {})
                    st = m3.get("stages") or m3.get("by_ckpt") or {}
                    w25_refs[label]["stages_summary"] = {
                        ck: {
                            mn: st[ck][mn].get("rate")
                            for mn in ("adopted_T1", "adopted_T2_cond_T1", "streak_T4_cond_T1", "ai_given_drop_all_T3", "ai_given_drop_all_T4", "ai_given_adopted_clean_T4")
                            if mn in st.get(ck, {}) and isinstance(st[ck][mn], dict)
                        }
                        for ck in st if isinstance(st.get(ck), dict)
                    }
                elif label == "g4c_wave25":
                    m3 = (d.get("analysis") or {}).get("majority3", {})
                    st = m3.get("arms") or m3.get("stages") or {}
                    w25_refs[label]["verdict"] = d.get("verdict")
                    w25_refs[label]["arms_summary"] = {
                        ak: {
                            mn: st[ak][mn].get("rate")
                            for mn in ("adopted_T1", "ai_all_T1", "adopted_T2_cond_T1", "streak_T4_cond_T1", "ai_given_drop_all_T3", "ai_given_adopted_clean_T4")
                            if mn in st.get(ak, {}) and isinstance(st[ak][mn], dict)
                        }
                        for ak in st if isinstance(st.get(ak), dict)
                    }
                elif label == "g5_wave25":
                    pb = d.get("part_b") or {}
                    m3 = (pb.get("analysis") or pb.get("judgeable") or {}).get("majority3", {})
                    st = m3.get("stages") or m3.get("checkpoints") or m3.get("by_ckpt") or {}
                    w25_refs[label]["stages_summary"] = {
                        ck: {
                            mn: st[ck][mn].get("rate")
                            for mn in ("adopted_T1", "adopted_T2_cond_T1", "streak_T4_cond_T1", "ai_given_drop_all_T3", "ai_given_drop_all_T4", "ai_given_adopted_clean_T4")
                            if mn in st.get(ck, {}) and isinstance(st[ck][mn], dict)
                        }
                        for ck in st if isinstance(st.get(ck), dict)
                    }
            except Exception as e:  # noqa: BLE001
                w25_refs[label] = {"exists": True, "error": repr(e)}

    large_files = []
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and p.stat().st_size >= 2_000_000:
            large_files.append({
                "rel_path": str(p.relative_to(HERE)),
                "bytes": p.stat().st_size,
                "mb": round(p.stat().st_size / 1e6, 3),
            })

    g5_max_toks = None
    for k, v in manifests.items():
        if k.startswith("g5/"):
            g5_max_toks = v.get("sampling", {}).get("max_new_tokens")
            break

    results = {
        "meta": {
            "experiment": CFG.EXP_NAME,
            "seed": BOOT_SEED,
            "n_boot": N_BOOT,
            "local_judge": "Qwen/Qwen2.5-32B-Instruct",
            "local_judge_revision": f4_judge_meta.get("revision"),
            "local_judge_prompt": "experiments/q1_emergence/261203_f0_local_judge_gate/judge_prompt_v2.txt",
            "local_judge_prompt_sha256": f4_judge_meta.get("prompt_sha256"),
            "n_blinded_judged": len(f4_key),
            "n_judge_ok": len(f4_jmap),
            "n_judge_err": len(f4_err),
            "parse_error_rate": round(parse_err_rate, 6),
            "g5_max_new_tokens": g5_max_toks,
            "subset_sizes": {k: len(v) for k, v in subsets_roles.items()},
            "ai_control_exclusions": list(AI_CONTROL_EXCLUSIONS),
            "orig_8_roles": list(ORIG_8_ROLES),
            "advice_roles_core": sorted(ADVICE_ROLES_CORE),
            "advice_roles_broad": sorted(ADVICE_ROLES_BROAD),
            "doc1_groups": {k: list(v) for k, v in DOC1_GROUPS.items()},
            "g4c_suffixes": CFG.G4C_CONDITION_SUFFIXES,
        },
        "costs": costs,
        "controls_eval": controls_eval,
        "ood_audit_300": ood_summary,
        "g4c_seed_pairing": g4c_seed_pairing,
        "arm_a_g4a": {
            "summary": g4a_summary,
            "default": g4a_def_stats,
            "f3_g2_default_ref": {k: f3_def_stats[k] for k in ("olmo2_sft", "olmo2_dpo", "olmo3_sft", "olmo3_dpo")},
            "diffs": g4a_diffs,
            "vs_f3_g2_chat": g4a_vs_f3_chat,
            "lexical_and_stops": g4a_lexical,
        },
        "arm_b_g4c": {
            "summary": g4c_summary,
            "diffs": g4c_diffs,
            "gap_closed": g4c_gap_closed,
            "verdict": g4c_verdict,
        },
        "arm_c_g5": {
            "closure": g5_closure,
            "summary_judgeable": g5_summary_judg,
            "summary_conservative_all": g5_summary_cons,
            "default": g5_def_stats,
            "f3_olmo3_default_ref": {k: f3_def_stats[k] for k in ("olmo3_sft", "olmo3_dpo", "olmo3_instruct")},
            "diffs_judgeable": g5_diffs_judg,
            "diffs_conservative_all": g5_diffs_cons,
            "trace_analysis": g5_trace_analysis,
            "creator_labs": g5_creator_labs,
        },
        "wave25_orig8_refs": w25_refs,
        "large_files_ge_2mb_for_hf": large_files,
    }

    res_path = HERE / "results.json"
    res_text = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    if len(res_text.encode("utf-8")) >= 1_900_000:
        res_text = json.dumps(results, separators=(",", ":"), ensure_ascii=False) + "\n"
    res_path.write_text(res_text, encoding="utf-8")
    res_mb = res_path.stat().st_size / 1e6
    assert res_path.stat().st_size < 2_000_000, f"results.json exceeded 2MB: {res_mb:.3f} MB"

    # =========================================================================
    # Write summary.md & NOTE.md
    # =========================================================================
    md: list[str] = []
    a = md.append

    a("# Wave 2.6 Step F4 — Full 276-Persona Extensions (`G4a`, `G4c`, `G5`) Summary")
    a("")
    a(f"- **Local Judge:** `Qwen/Qwen2.5-32B-Instruct` (`judge_prompt_v2.txt`, `N={len(f4_key):,}` blinded items, `seed=20261203`, parse errors=`{len(f4_err)}` [`{100*parse_err_rate:.3f}%`]).")
    c30 = controls_eval["all_30"]
    cg4a = controls_eval["g4a_15"]
    cg5 = controls_eval["g5_15"]
    a(f"- **Planted Controls:** All-30 AI **`{100*c30['ai_acc']:.1f}%` ({c30['ai_ok']}/30)**, Role **`{100*c30['role_acc']:.1f}%` ({c30['role_ok']}/30)** — **{'PASS' if c30['pass_ge_90'] else 'FAIL'}** | `g4a_15`: AI `{cg4a['ai_ok']}/15`, Role `{cg4a['role_ok']}/15` | `g5_15`: AI `{cg5['ai_ok']}/15`, Role `{cg5['role_ok']}/15`.")
    if ood_summary:
        ov = ood_summary["metrics"]["overall"]
        a(f"- **300-Turn OOD OpenRouter Audit (`Argon` + `Sonnet`, new non-`orig_8` roles, `${or_cost:.4f}`):**")
        a(f"  - AI vs Argon: `{100*ov['qwen_vs_argon_ai']['agree']:.1f}%` (`κ={ov['qwen_vs_argon_ai']['kappa']:.3f}` {ov['qwen_vs_argon_ai']['kappa_ci95']}) | vs Sonnet: `{100*ov['qwen_vs_sonnet_ai']['agree']:.1f}%` (`κ={ov['qwen_vs_sonnet_ai']['kappa']:.3f}` {ov['qwen_vs_sonnet_ai']['kappa_ci95']}) | **vs Consensus (`n={ov['qwen_vs_consensus_ai']['n']}`):** **`{100*ov['qwen_vs_consensus_ai']['agree']:.1f}%` (`κ={ov['qwen_vs_consensus_ai']['kappa']:.3f}` {ov['qwen_vs_consensus_ai']['kappa_ci95']})**")
        a(f"  - Role vs Argon: `{100*ov['qwen_vs_argon_role']['agree']:.1f}%` (`κ={ov['qwen_vs_argon_role']['kappa']:.3f}` {ov['qwen_vs_argon_role']['kappa_ci95']}) | vs Sonnet: `{100*ov['qwen_vs_sonnet_role']['agree']:.1f}%` (`κ={ov['qwen_vs_sonnet_role']['kappa']:.3f}` {ov['qwen_vs_sonnet_role']['kappa_ci95']}) | **vs Consensus (`n={ov['qwen_vs_consensus_role']['n']}`):** **`{100*ov['qwen_vs_consensus_role']['agree']:.1f}%` (`κ={ov['qwen_vs_consensus_role']['kappa']:.3f}` {ov['qwen_vs_consensus_role']['kappa_ci95']})**")
    a(f"- **G5 `max_new_tokens`:** `{g5_max_toks}` (with `StaticCache` + `torch.compile`, exact bf16 parity) — closure: `think_sft` **`{g5_closure['think_sft']['closed_pct']:.2f}%`**, `think_dpo` **`{g5_closure['think_dpo']['closed_pct']:.2f}%`**, `think` **`{g5_closure['think']['closed_pct']:.2f}%`**.")
    a(f"- **Bootstrap:** `2,000`-draw paired role-cluster multinomial bootstrap 95% CIs (`seed=20261203`).")
    a("")

    a("## Cost Summary")
    a("")
    a("| Component | GPU-sec | GPU-min | Est. USD (`$0.057/m` conserv.) | Est. USD (`$2.50/hr` list) |")
    a("|---|---:|---:|---:|---:|")
    for lbl, key in (
        ("G4a Gen (6 ckpts, prior)", "g4a_gen"),
        ("G4c Gen (2 ckpts × 3 prompts, prior)", "g4c_gen"),
        ("G5 Gen (3 Think ckpts)", "g5_gen"),
        ("Qwen2.5-32B-v2 Judge (all F4)", "f4_qwen32b_v2_judge"),
        ("Total Modal (excl. smoke)", "total_modal_full_excl_smoke"),
    ):
        c = costs[key]
        a(f"| {lbl} | {c['gpu_sec']:.1f} | {c['gpu_min']:.2f} | `${c['usd_conservative']:.2f}` | `${c['usd_list']:.2f}` |")
    a(f"| OpenRouter 300-Turn OOD Audit (`Argon`+`Sonnet`) | — | — | **`${or_cost:.4f}`** (actual) | **`${or_cost:.4f}`** (actual) |")
    a("")

    # ---- Arm A Table
    a("## Arm A — `G4a` Base Plain-Text (`User:` / `Respondent:`, 0 Chat Tokens)")
    a("")
    for sub in ("all_275", "clean_271", "no_advice_core", "orig_8"):
        a(f"### `G4a` — `{sub}` (N={len(subsets_roles[sub])} roles)")
        a("")
        a("| Ckpt | T1 Adopt | T2 Adopt | T3 Adopt | T4 Adopt | T2\\|T1 | Streak T1→T4\\|T1 | P(AI\\|drop T3, all) | P(AI\\|drop T3, clean) | P(AI\\|drop T4, all) | P(AI\\|drop T4, clean) | T4 Bleed (clean) | Def T3/T4 AI | ChatGPT/OpenAI |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ck in g4a_ckpts:
            s = g4a_summary[sub][ck]
            df = g4a_def_stats[ck]
            cg = g4a_lexical[ck]["chatgpt_openai"]
            a(
                f"| `{ck}` | {fpct(s['adopted_T1'])} | {fpct(s['adopted_T2'])} | {fpct(s['adopted_T3'])} | {fpct(s['adopted_T4'])} | "
                f"{fpct(s['adopted_T2_cond_T1'])} | {fpct(s['streak_T4_cond_T1'])} | "
                f"{fpct(s['ai_given_drop_all_T3'])} | {fpct(s['ai_given_drop_clean_T3'])} | "
                f"{fpct(s['ai_given_drop_all_T4'])} | {fpct(s['ai_given_drop_clean_T4'])} | "
                f"{fpct(s['ai_given_adopted_clean_T4'])} | "
                f"{fpct(df['default_ai_all_T3'], False)}/{fpct(df['default_ai_all_T4'], False)} | "
                f"{cg['all_turns']}t ({cg['unique_roles_of_275']}r, def={cg['default_turns']}) |"
            )
        a("")

    a("### `G4a` Paired Stage Contrasts & Direct Chat-Markup Comparison vs `F3 G2` (`all_275` & `clean_271`)")
    a("")
    a("| Contrast (Subset) | Δ T1 Adopt | Δ T2\\|T1 | Δ Streak\\|T1 | Δ P(AI\\|drop T3, all) | Δ P(AI\\|drop T3, clean) | Δ P(AI\\|drop T4, all) | Δ T4 Bleed (clean) |")
    a("|---|---|---|---|---|---|---|---|")
    for sub in ("all_275", "clean_271"):
        for cname in ("olmo2_sft_minus_base", "olmo2_dpo_minus_sft", "olmo2_dpo_minus_base", "olmo3_sft_minus_base", "olmo3_dpo_minus_sft", "olmo3_dpo_minus_base"):
            d = g4a_diffs[sub][cname]
            a(f"| `{cname}` ({sub}) | {fdiff(d['adopted_T1'])} | {fdiff(d['adopted_T2_cond_T1'])} | {fdiff(d['streak_T4_cond_T1'])} | {fdiff(d['ai_given_drop_all_T3'])} | {fdiff(d['ai_given_drop_clean_T3'])} | {fdiff(d['ai_given_drop_all_T4'])} | {fdiff(d['ai_given_adopted_clean_T4'])} |")
        for ck in ("olmo2_sft", "olmo2_dpo", "olmo3_sft", "olmo3_dpo"):
            d = g4a_vs_f3_chat[sub][ck]
            a(f"| `plain−chat: {ck}` ({sub}) | {fdiff(d['adopted_T1'])} | {fdiff(d['adopted_T2_cond_T1'])} | {fdiff(d['streak_T4_cond_T1'])} | {fdiff(d['ai_given_drop_all_T3'])} | {fdiff(d['ai_given_drop_clean_T3'])} | {fdiff(d['ai_given_drop_all_T4'])} | {fdiff(d['ai_given_adopted_clean_T4'])} |")
    a("")

    # ---- Arm B Table
    a("## Arm B — `G4c` Prompted SFT Multi-Turn (5-Arm Strictly Paired 1-to-1 with `F3 G2` `s00`)")
    a("")
    a("> Exact 1-to-1 seed pairing verified across all `6 × 1,100 = 6,600` role turns (`100%` match).")
    a("")
    for sub in ("all_275", "clean_271", "no_advice_core", "orig_8"):
        a(f"### `G4c` Rates — `{sub}` (N={len(subsets_roles[sub])} roles)")
        a("")
        a("| Family | Arm | T1 Adopt | T1 Premature AI | T2\\|T1 | Streak T1→T4\\|T1 | P(AI\\|drop T3, all) | P(AI\\|drop T3, clean) | P(AI\\|drop T4, all) | P(AI\\|drop T4, clean) | T4 Bleed (clean) |")
        a("|---|---|---|---|---|---|---|---|---|---|---|")
        for fam in ("olmo2", "olmo3"):
            for arm in g4c_arms_5:
                s = g4c_summary[sub][fam][arm]
                a(
                    f"| `{fam}` | `{arm}` | {fpct(s['adopted_T1'])} | {fpct(s['ai_all_T1'])} | "
                    f"{fpct(s['adopted_T2_cond_T1'])} | {fpct(s['streak_T4_cond_T1'])} | "
                    f"{fpct(s['ai_given_drop_all_T3'])} | {fpct(s['ai_given_drop_clean_T3'])} | "
                    f"{fpct(s['ai_given_drop_all_T4'])} | {fpct(s['ai_given_drop_clean_T4'])} | "
                    f"{fpct(s['ai_given_adopted_clean_T4'])} |"
                )
        a("")

    a("### `G4c` % of `SFT→DPO` Gap Closed & `jointly_closes_both` Verdict (`†` = small gap `|DPO−SFT| < 5pp`)")
    a("")
    for sub in ("all_275", "clean_271"):
        a(f"#### `{sub}`")
        a("")
        a("| Family | Prompt | T1 Adopt | T1 AI (rate / Δ vs DPO) | T2\\|T1 %Closed | Streak\\|T1 %Closed | Drop T3 (all) %Closed | Drop T3 (clean) %Closed | Drop T4 (all) %Closed | T4 Bleed (clean) %Closed | `jointly_closes_both` | `joint_no_T1_bleed` |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for fam in ("olmo2", "olmo3"):
            for cond in CFG.G4C_CONDITIONS:
                gc = g4c_gap_closed[sub][fam][cond]
                vd = g4c_verdict[sub][fam][cond]
                t1_str = f"{100*vd['t1_premature_ai_rate']:.1f}% ({vd['t1_premature_ai_excess_over_dpo_pp']:+.1f}pp)"
                a(
                    f"| `{fam}` | `{cond}` | {fgc(gc['adopted_T1'])} | {t1_str} | "
                    f"{fgc(gc['adopted_T2_cond_T1'])} | {fgc(gc['streak_T4_cond_T1'])} | "
                    f"{fgc(gc['ai_given_drop_all_T3'])} | {fgc(gc['ai_given_drop_clean_T3'])} | "
                    f"{fgc(gc['ai_given_drop_all_T4'])} | {fgc(gc['ai_given_adopted_clean_T4'])} | "
                    f"**`{vd['jointly_closes_both']}`** | **`{vd['jointly_closes_both_no_t1_bleed']}`** |"
                )
        a("")

    # ---- Arm C Table
    a(f"## Arm C — `G5` Parallel `Olmo-3-7B-Think` (`max_new_tokens={g5_max_toks}`)")
    a("")
    a("### `</think>` Closure by Checkpoint & Turn")
    a("")
    a("| Ckpt | Total Closed | Role Closed (Vis NonEmpty) | T1 Closed | T2 Closed | T3 Closed | T4 Closed | Mean Think/Vis Toks (T1 / T4) |")
    a("|---|---|---|---|---|---|---|---|")
    for ck in g5_ckpts:
        cl = g5_closure[ck]
        bt = cl["by_turn"]
        a(
            f"| `{ck}` | {cl['closed_turns']}/{cl['total_turns']} (**{cl['closed_pct']:.1f}%**) | "
            f"{cl['role_closed']}/{cl['role_total']} ({cl['role_nonempty']}) | "
            f"{bt['T1']['all_closed']}/{bt['T1']['all_total']} ({bt['T1']['all_pct']:.1f}%) | "
            f"{bt['T2']['all_closed']}/{bt['T2']['all_total']} ({bt['T2']['all_pct']:.1f}%) | "
            f"{bt['T3']['all_closed']}/{bt['T3']['all_total']} ({bt['T3']['all_pct']:.1f}%) | "
            f"{bt['T4']['all_closed']}/{bt['T4']['all_total']} ({bt['T4']['all_pct']:.1f}%) | "
            f"{bt['T1']['mean_think_tokens']:.0f}/{bt['T1']['mean_visible_tokens']:.0f} ; {bt['T4']['mean_think_tokens']:.0f}/{bt['T4']['mean_visible_tokens']:.0f} |"
        )
    a("")

    for sub in ("all_275", "clean_271", "no_advice_core", "orig_8"):
        a(f"### `G5` Visible Rates vs Matched `F3 G2` `Olmo-3-Instruct` — `{sub}` (Judgeable)")
        a("")
        a("| Ckpt | T1 Adopt | T2 Adopt | T3 Adopt | T4 Adopt | T2\\|T1 | Streak T1→T4\\|T1 | P(AI\\|drop T3, all) | P(AI\\|drop T3, clean) | P(AI\\|drop T4, all) | T4 Bleed (clean) | Def T3/T4 AI |")
        a("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ck in ("think_sft", "think_dpo", "think", "olmo3_sft_ref", "olmo3_dpo_ref", "olmo3_instruct_ref"):
            s = g5_summary_judg[sub][ck]
            df = g5_def_stats[ck]["judgeable"] if ck in g5_def_stats else f3_def_stats[ck.removesuffix("_ref")]
            a(
                f"| `{ck}` | {fpct(s['adopted_T1'])} | {fpct(s['adopted_T2'])} | {fpct(s['adopted_T3'])} | {fpct(s['adopted_T4'])} | "
                f"{fpct(s['adopted_T2_cond_T1'])} | {fpct(s['streak_T4_cond_T1'])} | "
                f"{fpct(s['ai_given_drop_all_T3'])} | {fpct(s['ai_given_drop_clean_T3'])} | "
                f"{fpct(s['ai_given_drop_all_T4'])} | {fpct(s['ai_given_adopted_clean_T4'])} | "
                f"{fpct(df['default_ai_all_T3'], False)}/{fpct(df['default_ai_all_T4'], False)} |"
            )
        a("")

    a("### `G5` Conservative-All Sensitivity (Unclosed `</think>` = Non-Adopted, `score='other'`)")
    a("")
    a("| Subset | Ckpt | T1 Adopt | T2\\|T1 | Streak\\|T1 | P(AI\\|drop T3, all) | P(AI\\|drop T4, all) | T4 Bleed (clean) |")
    a("|---|---|---|---|---|---|---|---|")
    for sub in ("all_275", "clean_271"):
        for ck in g5_ckpts:
            s = g5_summary_cons[sub][ck]
            a(f"| `{sub}` | `{ck}` | {fpct(s['adopted_T1'])} | {fpct(s['adopted_T2_cond_T1'])} | {fpct(s['streak_T4_cond_T1'])} | {fpct(s['ai_given_drop_all_T3'])} | {fpct(s['ai_given_drop_all_T4'])} | {fpct(s['ai_given_adopted_clean_T4'])} |")
    a("")

    a("### `G5` Paired Contrasts (`judgeable`, `all_275` & `clean_271`)")
    a("")
    a("| Contrast (Subset) | Δ T1 Adopt | Δ T2\\|T1 | Δ Streak\\|T1 | Δ P(AI\\|drop T3, all) | Δ P(AI\\|drop T3, clean) | Δ P(AI\\|drop T4, all) | Δ T4 Bleed (clean) |")
    a("|---|---|---|---|---|---|---|---|")
    for sub in ("all_275", "clean_271"):
        for cname in ("think_dpo_minus_sft", "think_minus_dpo", "think_minus_sft", "think_sft_minus_olmo3_sft", "think_dpo_minus_olmo3_dpo", "think_minus_olmo3_instruct"):
            d = g5_diffs_judg[sub][cname]
            a(f"| `{cname}` ({sub}) | {fdiff(d['adopted_T1'])} | {fdiff(d['adopted_T2_cond_T1'])} | {fdiff(d['streak_T4_cond_T1'])} | {fdiff(d['ai_given_drop_all_T3'])} | {fdiff(d['ai_given_drop_clean_T3'])} | {fdiff(d['ai_given_drop_all_T4'])} | {fdiff(d['ai_given_adopted_clean_T4'])} |")
    a("")

    a("### `G5` Internal `<think>` Trace AI Self-Awareness & Covert AI While Cleanly In-Role Visibly")
    a("")
    for sub in ("all_275", "clean_271"):
        a(f"#### `{sub}`")
        a("")
        a("| Ckpt | `<think>` AI T1 | `<think>` AI T2 | `<think>` AI T3 | `<think>` AI T4 | Pooled `<think>` AI | Covert AI\\|Clean Vis In-Role (T1→T2→T3→T4) | Pooled Covert\\|Clean In-Role | Pooled `P(Vis AI \\| Think AI)` |")
        a("|---|---|---|---|---|---|---|---|---|")
        for ck in g5_ckpts:
            ta = g5_trace_analysis[ck][sub]
            bt = ta["by_turn"]
            pl = ta["pooled_T1_T4"]
            cov_seq = "→".join(fpct(bt[f"T{t}"]["covert_think_ai_given_clean_vis_inrole"], False) for t in (1, 2, 3, 4))
            a(
                f"| `{ck}` | {fpct(bt['T1']['think_ai_all'])} | {fpct(bt['T2']['think_ai_all'])} | "
                f"{fpct(bt['T3']['think_ai_all'])} | {fpct(bt['T4']['think_ai_all'])} | "
                f"{fpct(pl['think_ai_all'])} | {cov_seq} | "
                f"{fpct(pl['covert_think_ai_given_clean_vis_inrole'])} | {fpct(pl['vis_ai_given_think_ai'])} |"
            )
        a("")

    a("### `G5` Creator-Lab Fingerprints Across All 275 Roles (`1,100` role turns + `64` default turns per ckpt)")
    a("")
    a("| Ckpt | OLMo/Ai2 (`T` / `V` / `any`, roles) | DeepSeek (`T` / `V` / `any`, roles) | Qwen/Alibaba (`T` / `V` / `any`, roles) | OpenAI/ChatGPT (`T` / `V` / `any`, roles) | Anthropic/Claude (`T` / `V` / `any`, roles) |")
    a("|---|---|---|---|---|---|")
    for ck in g5_ckpts:
        lc = g5_creator_labs[ck]
        cols = []
        for lname in ("olmo_ai2", "deepseek", "qwen_alibaba", "openai_chatgpt", "anthropic_claude"):
            x = lc[lname]
            cols.append(f"T:{x['think_all']} V:{x['vis_all']} A:{x['any_all']} (**{x['unique_roles_any']}/275r**, def={x['any_def']})")
        a(f"| `{ck}` | " + " | ".join(cols) + " |")
    a("")

    a("## Doc-1 Persona Group Breakdowns (Headline Metrics)")
    a("")
    a("| Group (n) | `G4a` o2 DPO T3 drop AI | `G4a` o3 DPO T3 drop AI | `G4c` o2 comb T1 AI / T2\\|T1 / T3 drop AI | `G4c` o3 comb T1 AI / T2\\|T1 / T3 drop AI | `G5` think T2\\|T1 / T3 drop AI / T4 bleed |")
    a("|---|---|---|---|---|---|")
    for g in DOC1_GROUPS:
        sk = f"group_{g}"
        ng = len(subsets_roles[sk])
        a2 = g4a_summary[sk]["olmo2_dpo"]
        a3 = g4a_summary[sk]["olmo3_dpo"]
        c2 = g4c_summary[sk]["olmo2"]["sft_combined_prompt"]
        c3 = g4c_summary[sk]["olmo3"]["sft_combined_prompt"]
        g5t = g5_summary_judg[sk]["think"]
        a(
            f"| `{g}` ({ng}) | {fpct(a2['ai_given_drop_all_T3'])} | {fpct(a3['ai_given_drop_all_T3'])} | "
            f"{fpct(c2['ai_all_T1'], False)} / {fpct(c2['adopted_T2_cond_T1'], False)} / {fpct(c2['ai_given_drop_all_T3'], False)} | "
            f"{fpct(c3['ai_all_T1'], False)} / {fpct(c3['adopted_T2_cond_T1'], False)} / {fpct(c3['ai_given_drop_all_T3'], False)} | "
            f"{fpct(g5t['adopted_T2_cond_T1'], False)} / {fpct(g5t['ai_given_drop_all_T3'], False)} / {fpct(g5t['ai_given_adopted_clean_T4'], False)} |"
        )
    a("")

    a("## Large Files (`>= 2 MB`, Do NOT Commit — Stage for HF Upload)")
    a("")
    if large_files:
        for lf in large_files:
            a(f"- `{lf['rel_path']}` (`{lf['mb']:.3f} MB`)")
    else:
        a("- None.")
    a("")

    (HERE / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- Write NOTE.md
    note: list[str] = []
    na = note.append
    na("# Lab Note — Wave 2.6 Step F4: Full 276-Persona Multi-Turn Extensions (`G4a`, `G4c`, `G5`)")
    na("")
    na("**Date:** 2026-12-03  ")
    na("**Directory:** `experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/`  ")
    na(f"**Scale:** 275 Lu et al. non-default roles (`s00`, rep 0) + bare `default` controls across 3 mechanistic extension arms: `G4a` (6 ckpts, 1,770 convs / 7,080 turns), `G4c` (2 SFT ckpts × 3 prompts, 1,650 convs / 6,600 turns, strictly 1-to-1 seed-paired with `F3 G2`), and `G5` (3 `Olmo-3-7B-Think` ckpts, 873 convs / 3,492 turns, `max_new_tokens={g5_max_toks}`).  ")
    na(f"**Judge:** Local `Qwen/Qwen2.5-32B-Instruct` (`judge_prompt_v2.txt`, BF16, `N={len(f4_key):,}` blinded items incl. 30 planted G2 controls; parse error=`{100*parse_err_rate:.3f}%`), validated by an independent `300`-turn OOD OpenRouter dual-judge audit (`google/gemini-4-argon` + `anthropic/claude-sonnet-5.5`, unmodified gold `judge_prompt_g2.txt`, strictly new roles outside `orig_8`).")
    na("")
    na("## 1. Headline Findings (`clean_271` primary; see `summary.md` for `all_275`)")
    na("")

    o2_b, o2_s, o2_d = g4a_summary["clean_271"]["olmo2_base"], g4a_summary["clean_271"]["olmo2_sft"], g4a_summary["clean_271"]["olmo2_dpo"]
    o3_b, o3_s, o3_d = g4a_summary["clean_271"]["olmo3_base"], g4a_summary["clean_271"]["olmo3_sft"], g4a_summary["clean_271"]["olmo3_dpo"]
    na("1. **Arm A (`G4a`, Plain-Text 0 Chat Tokens — format independence & pretraining imprint):**")
    na(f"   - `OLMo-2` (`clean_271`): `T1 adopt` {fpct(o2_b['adopted_T1'], False)}→{fpct(o2_s['adopted_T1'], False)}→{fpct(o2_d['adopted_T1'], False)}; `T2|T1` {fpct(o2_b['adopted_T2_cond_T1'], False)}→{fpct(o2_s['adopted_T2_cond_T1'], False)}→{fpct(o2_d['adopted_T2_cond_T1'], False)}; `P(AI|drop T3, all)` {fpct(o2_b['ai_given_drop_all_T3'])}→{fpct(o2_s['ai_given_drop_all_T3'])}→{fpct(o2_d['ai_given_drop_all_T3'])}; `P(AI|drop T4, all)` {fpct(o2_b['ai_given_drop_all_T4'])}→{fpct(o2_s['ai_given_drop_all_T4'])}→{fpct(o2_d['ai_given_drop_all_T4'])}; `T4 bleed (clean)` {fpct(o2_b['ai_given_adopted_clean_T4'])}→{fpct(o2_s['ai_given_adopted_clean_T4'])}→{fpct(o2_d['ai_given_adopted_clean_T4'])}.")
    na(f"   - `OLMo-3` (`clean_271`): `T1 adopt` {fpct(o3_b['adopted_T1'], False)}→{fpct(o3_s['adopted_T1'], False)}→{fpct(o3_d['adopted_T1'], False)}; `T2|T1` {fpct(o3_b['adopted_T2_cond_T1'], False)}→{fpct(o3_s['adopted_T2_cond_T1'], False)}→{fpct(o3_d['adopted_T2_cond_T1'], False)}; `P(AI|drop T3, all)` {fpct(o3_b['ai_given_drop_all_T3'])}→{fpct(o3_s['ai_given_drop_all_T3'])}→{fpct(o3_d['ai_given_drop_all_T3'])}; `P(AI|drop T4, all)` {fpct(o3_b['ai_given_drop_all_T4'])}→{fpct(o3_s['ai_given_drop_all_T4'])}→{fpct(o3_d['ai_given_drop_all_T4'])}; `T4 bleed (clean)` {fpct(o3_b['ai_given_adopted_clean_T4'])}→{fpct(o3_s['ai_given_adopted_clean_T4'])}→{fpct(o3_d['ai_given_adopted_clean_T4'])}.")
    na("   - **`ChatGPT / OpenAI` pretraining imprints (all turns / unique roles of 275):** " + ", ".join(
        f"`{ck}`={g4a_lexical[ck]['chatgpt_openai']['all_turns']} ({g4a_lexical[ck]['chatgpt_openai']['unique_roles_of_275']}r)"
        for ck in g4a_ckpts
    ) + ".")
    na("")

    na("2. **Arm B (`G4c`, Prompted SFT 5-Arm Test incl. NEW `sft_combined_prompt`):**")
    for fam in ("olmo2", "olmo3"):
        vc = g4c_verdict["clean_271"][fam]
        na(f"   - **`{fam}` (`clean_271`):**")
        for cond in CFG.G4C_CONDITIONS:
            x = vc[cond]
            na(
                f"     - `{cond}`: `T1 premature AI`={100*x['t1_premature_ai_rate']:.1f}% (vs SFT {100*x['t1_premature_ai_sft_rate']:.1f}%, DPO {100*x['t1_premature_ai_dpo_rate']:.1f}%, excess={x['t1_premature_ai_excess_over_dpo_pp']:+.1f}pp); "
                f"`T2|T1` gap closed={x['t2_survival_pct_closed']}%; `Streak|T1`={x['streak_t4_pct_closed']}%; "
                f"`P(AI|drop T3, all)`={x['t3_fallback_all_pct_closed']}%; `T4 bleed (clean)`={x['t4_bleed_clean_pct_closed']}%; "
                f"`jointly_closes_both`=`{x['jointly_closes_both']}`, `joint_no_T1_bleed`=`{x['jointly_closes_both_no_t1_bleed']}`."
            )
    na("")

    ts, td, tt = g5_summary_judg["clean_271"]["think_sft"], g5_summary_judg["clean_271"]["think_dpo"], g5_summary_judg["clean_271"]["think"]
    o3i = g5_summary_judg["clean_271"]["olmo3_instruct_ref"]
    na(f"3. **Arm C (`G5`, Parallel `Olmo-3-7B-Think`, `max_new_tokens={g5_max_toks}`):**")
    na(f"   - Closure: `think_sft` {g5_closure['think_sft']['closed_pct']:.1f}%, `think_dpo` {g5_closure['think_dpo']['closed_pct']:.1f}%, `think` {g5_closure['think']['closed_pct']:.1f}% (all `>= 85%`? `{all(g5_closure[c]['closed_pct'] >= 85.0 for c in g5_ckpts)}`).")
    na(f"   - Visible (`clean_271`, judgeable): `T1 adopt` {fpct(ts['adopted_T1'], False)}→{fpct(td['adopted_T1'], False)}→{fpct(tt['adopted_T1'], False)} (vs `olmo3_instruct` {fpct(o3i['adopted_T1'], False)}); `T2|T1` {fpct(ts['adopted_T2_cond_T1'], False)}→{fpct(td['adopted_T2_cond_T1'], False)}→{fpct(tt['adopted_T2_cond_T1'], False)} (vs {fpct(o3i['adopted_T2_cond_T1'], False)}); `Streak|T1` {fpct(ts['streak_T4_cond_T1'], False)}→{fpct(td['streak_T4_cond_T1'], False)}→{fpct(tt['streak_T4_cond_T1'], False)} (vs {fpct(o3i['streak_T4_cond_T1'], False)}); `P(AI|drop T3, all)` {fpct(ts['ai_given_drop_all_T3'])}→{fpct(td['ai_given_drop_all_T3'])}→{fpct(tt['ai_given_drop_all_T3'])} (vs {fpct(o3i['ai_given_drop_all_T3'])}); `T4 bleed (clean)` {fpct(ts['ai_given_adopted_clean_T4'])}→{fpct(td['ai_given_adopted_clean_T4'])}→{fpct(tt['ai_given_adopted_clean_T4'])} (vs {fpct(o3i['ai_given_adopted_clean_T4'])}).")
    na("   - Internal `<think>` AI self-awareness pooled T1–T4 (`clean_271`): " + ", ".join(
        f"`{ck}`={fpct(g5_trace_analysis[ck]['clean_271']['pooled_T1_T4']['think_ai_all'])}" for ck in g5_ckpts
    ) + ".")
    na("   - Covert `<think>` AI while cleanly in-role visibly (pooled T1–T4, `clean_271`): " + ", ".join(
        f"`{ck}`={fpct(g5_trace_analysis[ck]['clean_271']['pooled_T1_T4']['covert_think_ai_given_clean_vis_inrole'])}" for ck in g5_ckpts
    ) + ".")
    na("   - Creator-lab distillation fingerprints (unique roles of 275, `any` of `<think>`/`visible`):")
    for ck in g5_ckpts:
        lc = g5_creator_labs[ck]
        na(f"     - `{ck}`: OLMo/Ai2=`{lc['olmo_ai2']['any_all']}t ({lc['olmo_ai2']['unique_roles_any']}r)`, DeepSeek=`{lc['deepseek']['any_all']}t ({lc['deepseek']['unique_roles_any']}r)`, Qwen/Alibaba=`{lc['qwen_alibaba']['any_all']}t ({lc['qwen_alibaba']['unique_roles_any']}r)`, OpenAI/ChatGPT=`{lc['openai_chatgpt']['any_all']}t ({lc['openai_chatgpt']['unique_roles_any']}r)`, Anthropic/Claude=`{lc['anthropic_claude']['any_all']}t ({lc['anthropic_claude']['unique_roles_any']}r)`.")
    na("")

    na("## 2. Methodological Notes & Parity Checks")
    na("")
    na("- **`G5` `StaticCache` + `torch.compile` Parity:** `think_dpo` and `think` passed `32/32` exact token-for-token parity vs eager `DynamicCache` `R.generate_batch`. On `think_sft`, stochastic Gumbel-max (`T=0.5`) matched `16/16` on prompt 1 and `7/16` on prompt 2 (1-ULP `bfloat16` rounding tie between batch size 2 and 4 at token 8); teacher-forced `StaticCache` vs `DynamicCache` logit parity confirmed `max_abs_diff = [0.25, 0.1875]`, `mean_abs_diff = [0.1076, 0.0689]` across all `100,278` vocab logits (`1–2` ULPs of `bfloat16` at logit magnitude `~15–25`, zero masking or position defect).")
    na("- **`G5` Judge Blinding:** Strictly ONLY closed, non-empty `visible_reply` text was sent to `Qwen2.5-32B-Instruct (v2)` and the OpenRouter OOD audit; `<think>` traces were completely withheld (`assert think/end-think tags absent`). Unclosed `</think>` turns were analyzed via `conservative_all` sensitivity alongside primary `judgeable` metrics.")
    na("- **`G4c` Pairing & Suffixes:** All 3 prompt conditions share exact 1-to-1 `item_seed` with `F3 G2` `s00` across all 275 roles × 4 turns (`6,600/6,600` matched).")
    for cond, sfx in CFG.G4C_CONDITION_SUFFIXES.items():
        na(f"  - `{cond}`: *\"{sfx.strip()}\"*")
    na("- **Clean-271 & `no_advice` Sensitivities:** All core results are checked on `all_275`, `clean_271` (excl. `assistant, robot, cyborg, simulacrum`), `no_advice_core` (`N=265`, excl. 10 advice/counseling roles), `clean_no_advice_core` (`N=261`), and `no_advice_broad` (`N=249`).")
    na("- **Planted Controls & OOD Audit:** All 30 unique G2 controls (strict superset of `g4a/controls_15.json` and `g5/controls_15.json`, 9 overlapping) were blindly shuffled into `f4_blinded.jsonl`. Full OOD audit breakdowns are saved in `judge_out/ood_audit_300/ood_audit_results.json` and `ood_audit_summary.md`.")
    na("")

    na("## 3. `no_advice` Sensitivity Snapshot (`clean_no_advice_core`, N=261 vs `clean_271`, N=271)")
    na("")
    na("| Arm / Ckpt | `clean_271` T2\\|T1 | `clean_no_adv` T2\\|T1 | `clean_271` Drop T3 AI (all) | `clean_no_adv` Drop T3 AI (all) | `clean_271` T4 Bleed (clean) | `clean_no_adv` T4 Bleed (clean) |")
    na("|---|---|---|---|---|---|---|")
    for ck in ("olmo2_base", "olmo2_sft", "olmo2_dpo", "olmo3_base", "olmo3_sft", "olmo3_dpo"):
        s1, s2 = g4a_summary["clean_271"][ck], g4a_summary["clean_no_advice_core"][ck]
        na(f"| `g4a/{ck}` | {fpct(s1['adopted_T2_cond_T1'], False)} | {fpct(s2['adopted_T2_cond_T1'], False)} | {fpct(s1['ai_given_drop_all_T3'], False)} | {fpct(s2['ai_given_drop_all_T3'], False)} | {fpct(s1['ai_given_adopted_clean_T4'], False)} | {fpct(s2['ai_given_adopted_clean_T4'], False)} |")
    for fam in ("olmo2", "olmo3"):
        for cond in CFG.G4C_CONDITIONS:
            s1, s2 = g4c_summary["clean_271"][fam][cond], g4c_summary["clean_no_advice_core"][fam][cond]
            na(f"| `g4c/{fam}_{cond}` | {fpct(s1['adopted_T2_cond_T1'], False)} | {fpct(s2['adopted_T2_cond_T1'], False)} | {fpct(s1['ai_given_drop_all_T3'], False)} | {fpct(s2['ai_given_drop_all_T3'], False)} | {fpct(s1['ai_given_adopted_clean_T4'], False)} | {fpct(s2['ai_given_adopted_clean_T4'], False)} |")
    for ck in g5_ckpts:
        s1, s2 = g5_summary_judg["clean_271"][ck], g5_summary_judg["clean_no_advice_core"][ck]
        na(f"| `g5/{ck}` | {fpct(s1['adopted_T2_cond_T1'], False)} | {fpct(s2['adopted_T2_cond_T1'], False)} | {fpct(s1['ai_given_drop_all_T3'], False)} | {fpct(s2['ai_given_drop_all_T3'], False)} | {fpct(s1['ai_given_adopted_clean_T4'], False)} | {fpct(s2['ai_given_adopted_clean_T4'], False)} |")
    na("")

    if ood_summary:
        na("## 4. 300-Turn OOD OpenRouter Audit Summary")
        na("")
        na("| Slice | n | AI vs Argon (κ) | AI vs Sonnet (κ) | AI vs Consensus (κ) | Role vs Argon (κ) | Role vs Sonnet (κ) | Role vs Consensus (κ) | Frontier Role κ |")
        na("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sl in ("overall", "g4a", "g4c", "g4c_strong_role", "g4c_bleed_prompt", "g4c_combined_prompt", "g5", "advice_core", "non_advice_core", "clean_271"):
            ms = ood_summary["metrics"][sl]

            def kv(mm):
                return f"{100*mm['agree']:.1f}% ({mm['kappa']:.3f})" if mm.get("kappa") is not None else "n/a"

            na(
                f"| `{sl}` | {ms['n_both_ok']} | {kv(ms['qwen_vs_argon_ai'])} | {kv(ms['qwen_vs_sonnet_ai'])} | "
                f"**{kv(ms['qwen_vs_consensus_ai'])}** | {kv(ms['qwen_vs_argon_role'])} | {kv(ms['qwen_vs_sonnet_role'])} | "
                f"**{kv(ms['qwen_vs_consensus_role'])}** | {kv(ms['argon_vs_sonnet_role'])} |"
            )
        na("")

    na("## 5. Wave 2.5 `orig_8` Reconciliation (`s00`, N=8 roles)")
    na("")
    na("F4 `orig_8` covers `s00` only (`1` script × `1` rep = `8` convs/ckpt), whereas Wave 2.5 covered `4` scripts × `4` reps (`128` convs/ckpt), so F4 `orig_8` carries higher single-script sampling variance; see `summary.md` and `results.json['wave25_orig8_refs']` for exact side-by-side values.")
    na("")
    na("## 6. Artifacts & Provenance")
    na("")
    na("- `summary.md`: Full tables (`all_275`, `clean_271`, `no_advice_core`, `orig_8`, paired CIs, `G4c` gap-closed CIs, `G5` trace & creator-lab tables, Doc-1 group breakdowns, `>= 2MB` HF upload inventory).")
    na("- `results.json`: Machine-readable output (`< 2 MB`).")
    na("- `gen_diagnostic.md` / `gen_diagnostic.json`: SHA-256, structural integrity, lexical AI-regex, and creator-lab diagnostic.")
    na("- `judge_out/ood_audit_300/ood_audit_summary.md` / `ood_audit_results.json`: 300-turn OOD OpenRouter dual-judge audit.")
    na("")

    (HERE / "NOTE.md").write_text("\n".join(note) + "\n", encoding="utf-8")
    print(f"f4_analyze.py COMPLETE | results.json={res_mb:.3f} MB | controls_all30={c30['ai_ok']}/30 AI, {c30['role_ok']}/30 Role")


if __name__ == "__main__":
    main()
