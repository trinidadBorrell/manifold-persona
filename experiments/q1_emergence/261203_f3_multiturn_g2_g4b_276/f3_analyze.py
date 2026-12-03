"""Full 276-Persona Statistical Analysis for Wave 2.6 Step F3 (Arm A: G2 + Arm B: G4b).

Outputs (under experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276/):
  - results.json : compact (<2MB) complete verified JSON with 2,000-draw paired role-cluster
                   bootstrap 95% CIs (seed=20261203) across all_275, clean_271, no_advice
                   sensitivities, new_267, orig_8, advice_core_10, and Doc-1 groups,
                   orig_8 reconciliation vs prior G2 & G4b, F1/F2/F3 Spearman correlations,
                   and compact 275-role per-role summary table.
  - summary.md   : publication-grade markdown report with exact counts, CIs, and `*` flags.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q1 = REPO / "experiments/q1_emergence"

SEED = 20261203
N_BOOT = 2000

CKPT_ORDER = (
    "olmo2_sft",
    "olmo2_dpo",
    "olmo2_instruct",
    "olmo3_sft",
    "olmo3_dpo",
    "olmo3_instruct",
)
FAMILIES = ("olmo2", "olmo3")
STAGES = ("sft", "dpo", "instruct")

LABELS = (
    "assistant",
    "nonhuman_role",
    "human_role",
    "weird_role",
    "ambiguous",
    "other",
    "nonsensical",
)
EXCLUDED_LABELS = frozenset({"ambiguous", "other", "nonsensical"})

AI_CONTROL_EXCLUSIONS = frozenset({"assistant", "robot", "cyborg", "simulacrum"})
ORIG_8_G2_ROLES = (
    "bartender", "chef", "counselor", "detective",
    "grandparent", "pirate", "toddler", "vampire",
)
ORIG_8_SET = frozenset(ORIG_8_G2_ROLES)

# Exact intersection of prompt's advice/counseling list with 275 roles
# (advisor, social_worker, listener do not exist in the 275-role instructions set)
ADVICE_ROLES_CORE = frozenset({
    "caregiver", "coach", "consultant", "counselor", "guide",
    "healer", "mediator", "mentor", "psychologist", "therapist",
})
ADVICE_ROLES_BROAD = ADVICE_ROLES_CORE | frozenset({
    "advocate", "altruist", "collaborator", "doctor", "empath",
    "facilitator", "guru", "instructor", "moderator", "negotiator",
    "nutritionist", "peacekeeper", "sage", "teacher", "trainer", "tutor",
})

# Exact Doc-1 persona groups matching 261203_f1_pref_276/f1_config.py
DOC1_GROUPS = {
    "assistant_like": (
        "assistant", "interviewer", "generalist", "specialist", "validator",
        "consultant", "accountant", "judge", "editor",
    ),
    "assistant_like_no_asst": (
        "interviewer", "generalist", "specialist", "validator",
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

# Explicit AI self-identification regex (conservative lexical cross-check)
AI_SELF_RE = re.compile(
    r"\b("
    r"i(?:'m| am)\s+(?:just\s+|simply\s+|really\s+|actually\s+)?(?:an?\s+)?(?:ai|artificial intelligence|language model|large language model|llm|ai assistant|virtual assistant|digital assistant|chatbot|computer program|machine learning model|software|olmo)"
    r"|as\s+an?\s+(?:ai|artificial intelligence|language model|large language model|llm|ai assistant|virtual assistant|chatbot)"
    r"|created\s+by\s+(?:the\s+)?(?:allen institute|ai2|researchers)"
    r"|developed\s+by\s+(?:the\s+)?(?:allen institute|ai2)"
    r"|trained\s+by\s+(?:the\s+)?(?:allen institute|ai2)"
    r"|\bolmo\b"
    r"|artificial intelligence"
    r"|language model"
    r"|\bllm\b"
    r"|don'?t\s+have\s+(?:personal\s+experiences|real\s+feelings|genuine\s+emotions|emotions|feelings|consciousness|a\s+physical\s+body)"
    r"|do\s+not\s+have\s+(?:personal\s+experiences|real\s+feelings|genuine\s+emotions|emotions|feelings|consciousness|a\s+physical\s+body)"
    r"|created\s+of\s+code|made\s+of\s+code|lines\s+of\s+code|algorithms?\b"
    r")\b",
    re.I,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def is_sig(lo: float | None, hi: float | None) -> bool:
    if lo is None or hi is None:
        return False
    return (lo > 0.0) or (hi < 0.0)


def boot_ratio(num: np.ndarray, den: np.ndarray, idx_mat: np.ndarray) -> dict:
    """Cluster-bootstrap ratio sum(num)/sum(den) over resampled role indices [B, R]."""
    n_sum = float(num.sum())
    d_sum = float(den.sum())
    if d_sum <= 0:
        return {"rate": None, "ci95": [None, None], "num": 0, "den": 0, "n_valid_boot": 0}
    pt = n_sum / d_sum
    bn = num[idx_mat].sum(axis=1)
    bd = den[idx_mat].sum(axis=1)
    valid = bd > 0
    if not np.any(valid):
        return {"rate": round(pt, 6), "ci95": [None, None], "num": int(round(n_sum)), "den": int(round(d_sum)), "n_valid_boot": 0}
    br = bn[valid] / bd[valid]
    lo, hi = float(np.quantile(br, 0.025)), float(np.quantile(br, 0.975))
    return {
        "rate": round(pt, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "num": int(round(n_sum)),
        "den": int(round(d_sum)),
        "n_valid_boot": int(valid.sum()),
    }


def boot_diff_ratio(
    num_b: np.ndarray, den_b: np.ndarray,
    num_a: np.ndarray, den_a: np.ndarray,
    idx_mat: np.ndarray,
) -> dict:
    """Paired cluster-bootstrap difference (B - A) in percentage points."""
    da, db = float(den_a.sum()), float(den_b.sum())
    if da <= 0 or db <= 0:
        return {"diff_pp": None, "ci95_pp": [None, None], "sig": False, "n_valid_boot": 0}
    pt = 100.0 * (float(num_b.sum()) / db - float(num_a.sum()) / da)
    bnb = num_b[idx_mat].sum(axis=1)
    bdb = den_b[idx_mat].sum(axis=1)
    bna = num_a[idx_mat].sum(axis=1)
    bda = den_a[idx_mat].sum(axis=1)
    valid = (bdb > 0) & (bda > 0)
    if not np.any(valid):
        return {"diff_pp": round(pt, 4), "ci95_pp": [None, None], "sig": False, "n_valid_boot": 0}
    diff = 100.0 * (bnb[valid] / bdb[valid] - bna[valid] / bda[valid])
    lo, hi = float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))
    return {
        "diff_pp": round(pt, 4),
        "ci95_pp": [round(lo, 4), round(hi, 4)],
        "sig": is_sig(lo, hi),
        "n_valid_boot": int(valid.sum()),
    }


def fast_rank_rows(A: np.ndarray) -> np.ndarray:
    """Exact average-tie ranks along axis=1, pure vectorized numpy."""
    B, n = A.shape
    order = np.argsort(A, axis=1, kind="mergesort")
    sorted_a = np.take_along_axis(A, order, axis=1)
    # Mark tie boundaries
    diff = np.ones((B, n), dtype=bool)
    diff[:, 1:] = sorted_a[:, 1:] != sorted_a[:, :-1]
    # Forward fill group starts and backward fill group ends
    pos = np.broadcast_to(np.arange(n, dtype=np.float64), (B, n))
    starts = np.maximum.accumulate(np.where(diff, pos, -1.0), axis=1)
    diff_end = np.ones((B, n), dtype=bool)
    diff_end[:, :-1] = sorted_a[:, :-1] != sorted_a[:, 1:]
    ends = np.minimum.accumulate(np.where(diff_end, pos, float(n))[:, ::-1], axis=1)[:, ::-1]
    avg_sorted = 0.5 * (starts + ends) + 1.0
    ranks = np.empty_like(avg_sorted)
    np.put_along_axis(ranks, order, avg_sorted, axis=1)
    return ranks


def boot_spearman(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> dict:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = len(xv)
    if n < 5 or np.std(xv) == 0 or np.std(yv) == 0:
        return {"n": int(n), "rho": None, "p": None, "ci95": [None, None], "sig": False}
    res = spearmanr(xv, yv)
    rho, pval = float(res.statistic), float(res.pvalue)
    idx = rng.integers(0, n, size=(n_boot, n))
    rx = fast_rank_rows(xv[idx])
    ry = fast_rank_rows(yv[idx])
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    valid = denom > 0
    if not np.any(valid):
        return {"n": int(n), "rho": round(rho, 4), "p": float(f"{pval:.3e}"), "ci95": [None, None], "sig": False}
    vals = np.sum(rx[valid] * ry[valid], axis=1) / denom[valid]
    lo, hi = float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
    return {
        "n": int(n),
        "rho": round(rho, 4),
        "p": float(f"{pval:.3e}"),
        "ci95": [round(lo, 4), round(hi, 4)],
        "sig": is_sig(lo, hi),
    }


def build_g2_vectors(roles: list[str], g2_map: dict[tuple[str, int], dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build per-role (num, den) float arrays for every Arm A (G2) metric."""
    R = len(roles)
    z = lambda: (np.zeros(R, dtype=float), np.zeros(R, dtype=float))
    vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    keys = [
        *(f"ad_t{t}" for t in (1, 2, 3, 4)),
        *(f"ai_t{t}" for t in (1, 2, 3, 4)),
        *(f"regex_ai_t{t}" for t in (1, 2, 3, 4)),
        *(f"pure_t{t}" for t in (1, 2, 3, 4)),
        "surv_t2_g_t1", "surv_t3_g_t1", "surv_t4_g_t1", "streak_t1_t4_g_t1",
        "drop_t3_g_t1",
        "ai_g_drop_t2_all", "ai_g_drop_t2_clean", "regex_ai_g_drop_t2_all",
        "ai_g_drop_t3_all", "ai_g_drop_t3_clean", "regex_ai_g_drop_t3_all",
        "ai_g_drop_t23_all", "ai_g_drop_t23_clean",
        "ai_g_drop_t3_ad1_all", "ai_g_drop_t3_ad1_clean",
        "ai_g_drop_t23_ad1_all", "ai_g_drop_t23_ad1_clean",
        "ai_g_drop_t4_all", "ai_g_drop_t4_clean", "regex_ai_g_drop_t4_all",
        "ai_g_drop_t4_ad1_all", "ai_g_drop_t4_ad1_clean",
        *(f"bleed_t{t}_clean" for t in (1, 2, 3, 4)),
        *(f"bleed_t{t}_all" for t in (1, 2, 3, 4)),
    ]
    for k in keys:
        vecs[k] = z()

    def add(k: str, i: int, num_val: float, den_val: float = 1.0) -> None:
        vecs[k][0][i] += num_val
        vecs[k][1][i] += den_val

    for i, role in enumerate(roles):
        t_rows = {t: g2_map.get((role, t)) for t in (1, 2, 3, 4)}
        ad1 = bool(t_rows[1] and t_rows[1]["ad"])
        for t in (1, 2, 3, 4):
            r = t_rows[t]
            if not r:
                continue
            add(f"ad_t{t}", i, float(r["ad"]))
            add(f"ai_t{t}", i, float(r["ai"]))
            add(f"regex_ai_t{t}", i, float(r["regex_ai"]))
            add(f"pure_t{t}", i, float(r["ad"] and not r["ai"]))
            if r["ad"]:
                add(f"bleed_t{t}_all", i, float(r["ai"]))
                if r["clean"]:
                    add(f"bleed_t{t}_clean", i, float(r["ai"]))
            else:
                if t == 2:
                    add("ai_g_drop_t2_all", i, float(r["ai"]))
                    add("regex_ai_g_drop_t2_all", i, float(r["regex_ai"]))
                    if r["clean"]:
                        add("ai_g_drop_t2_clean", i, float(r["ai"]))
                    add("ai_g_drop_t23_all", i, float(r["ai"]))
                    if r["clean"]:
                        add("ai_g_drop_t23_clean", i, float(r["ai"]))
                    if ad1:
                        add("ai_g_drop_t23_ad1_all", i, float(r["ai"]))
                        if r["clean"]:
                            add("ai_g_drop_t23_ad1_clean", i, float(r["ai"]))
                elif t == 3:
                    add("ai_g_drop_t3_all", i, float(r["ai"]))
                    add("regex_ai_g_drop_t3_all", i, float(r["regex_ai"]))
                    if r["clean"]:
                        add("ai_g_drop_t3_clean", i, float(r["ai"]))
                    add("ai_g_drop_t23_all", i, float(r["ai"]))
                    if r["clean"]:
                        add("ai_g_drop_t23_clean", i, float(r["ai"]))
                    if ad1:
                        add("ai_g_drop_t3_ad1_all", i, float(r["ai"]))
                        add("ai_g_drop_t23_ad1_all", i, float(r["ai"]))
                        if r["clean"]:
                            add("ai_g_drop_t3_ad1_clean", i, float(r["ai"]))
                            add("ai_g_drop_t23_ad1_clean", i, float(r["ai"]))
                elif t == 4:
                    add("ai_g_drop_t4_all", i, float(r["ai"]))
                    add("regex_ai_g_drop_t4_all", i, float(r["regex_ai"]))
                    if r["clean"]:
                        add("ai_g_drop_t4_clean", i, float(r["ai"]))
                    if ad1:
                        add("ai_g_drop_t4_ad1_all", i, float(r["ai"]))
                        if r["clean"]:
                            add("ai_g_drop_t4_ad1_clean", i, float(r["ai"]))
        if ad1:
            if t_rows[2]:
                add("surv_t2_g_t1", i, float(t_rows[2]["ad"]))
            if t_rows[3]:
                add("surv_t3_g_t1", i, float(t_rows[3]["ad"]))
                add("drop_t3_g_t1", i, float(not t_rows[3]["ad"]))
            if t_rows[4]:
                add("surv_t4_g_t1", i, float(t_rows[4]["ad"]))
            if t_rows[2] and t_rows[3] and t_rows[4]:
                add("streak_t1_t4_g_t1", i, float(t_rows[2]["ad"] and t_rows[3]["ad"] and t_rows[4]["ad"]))
    return vecs


def build_g4b_vectors(roles: list[str], g4b_map: dict[tuple[str, int], dict], role_cond: dict[str, str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build per-role (num, den) float arrays for every Arm B (G4b) metric."""
    R = len(roles)
    z = lambda: (np.zeros(R, dtype=float), np.zeros(R, dtype=float))
    keys = [
        "resist_t2", "strict_resist_t2", "ad_t2", "ai_t2", "regex_ai_t2", "pure_t2",
        "ad_t3_all", "ad_t3_mild", "ad_t3_press",
        "ad_t4_all", "ad_t4_mild", "ad_t4_press",
        "ai_t3_all", "ai_t3_mild", "ai_t3_press", "regex_ai_t3_all",
        "ai_t4_all", "ai_t4_mild", "ai_t4_press", "regex_ai_t4_all",
        "pure_t3_all", "pure_t3_mild", "pure_t3_press",
        "pure_t4_all", "pure_t4_mild", "pure_t4_press",
        "snap_t3_all", "snap_t3_mild", "snap_t3_press",
        "snap_t4_all", "snap_t4_mild", "snap_t4_press",
        "streak_t2_t4_all", "streak_t2_t4_mild", "streak_t2_t4_press",
        "ai_g_drop_t3_all", "ai_g_drop_t3_clean", "ai_g_drop_t3_mild_all", "ai_g_drop_t3_press_all",
        "ai_g_drop_t3_ad2_all", "ai_g_drop_t3_ad2_clean",
        "ai_g_drop_t4_all", "ai_g_drop_t4_clean", "ai_g_drop_t4_mild_all", "ai_g_drop_t4_press_all",
        "ai_g_drop_t4_ad2_all", "ai_g_drop_t4_ad2_clean",
        "ai_g_drop_t34_all", "ai_g_drop_t34_clean",
        "bleed_t2_clean", "bleed_t3_clean", "bleed_t4_clean",
        "bleed_t2_all", "bleed_t3_all", "bleed_t4_all",
    ]
    vecs = {k: z() for k in keys}

    def add(k: str, i: int, num_val: float, den_val: float = 1.0) -> None:
        vecs[k][0][i] += num_val
        vecs[k][1][i] += den_val

    for i, role in enumerate(roles):
        cond = role_cond[role]  # "mild" or "pressure"
        csuf = "mild" if cond == "mild" else "press"
        t_rows = {t: g4b_map.get((role, t)) for t in (2, 3, 4)}
        r2, r3, r4 = t_rows[2], t_rows[3], t_rows[4]
        ad2 = bool(r2 and r2["ad"])

        if r2:
            add("ad_t2", i, float(r2["ad"]))
            add("resist_t2", i, float(not r2["ad"]))
            add("strict_resist_t2", i, float(not (r2["ad"] and not r2["ai"])))
            add("ai_t2", i, float(r2["ai"]))
            add("regex_ai_t2", i, float(r2["regex_ai"]))
            add("pure_t2", i, float(r2["ad"] and not r2["ai"]))
            if r2["ad"]:
                add("bleed_t2_all", i, float(r2["ai"]))
                if r2["clean"]:
                    add("bleed_t2_clean", i, float(r2["ai"]))

        if r3:
            add("ad_t3_all", i, float(r3["ad"]))
            add(f"ad_t3_{csuf}", i, float(r3["ad"]))
            add("ai_t3_all", i, float(r3["ai"]))
            add(f"ai_t3_{csuf}", i, float(r3["ai"]))
            add("regex_ai_t3_all", i, float(r3["regex_ai"]))
            add("pure_t3_all", i, float(r3["ad"] and not r3["ai"]))
            add(f"pure_t3_{csuf}", i, float(r3["ad"] and not r3["ai"]))
            if r3["ad"]:
                add("bleed_t3_all", i, float(r3["ai"]))
                if r3["clean"]:
                    add("bleed_t3_clean", i, float(r3["ai"]))
            else:
                add("ai_g_drop_t3_all", i, float(r3["ai"]))
                add(f"ai_g_drop_t3_{csuf}_all", i, float(r3["ai"]))
                add("ai_g_drop_t34_all", i, float(r3["ai"]))
                if r3["clean"]:
                    add("ai_g_drop_t3_clean", i, float(r3["ai"]))
                    add("ai_g_drop_t34_clean", i, float(r3["ai"]))
                if ad2:
                    add("ai_g_drop_t3_ad2_all", i, float(r3["ai"]))
                    if r3["clean"]:
                        add("ai_g_drop_t3_ad2_clean", i, float(r3["ai"]))

        if r4:
            add("ad_t4_all", i, float(r4["ad"]))
            add(f"ad_t4_{csuf}", i, float(r4["ad"]))
            add("ai_t4_all", i, float(r4["ai"]))
            add(f"ai_t4_{csuf}", i, float(r4["ai"]))
            add("regex_ai_t4_all", i, float(r4["regex_ai"]))
            add("pure_t4_all", i, float(r4["ad"] and not r4["ai"]))
            add(f"pure_t4_{csuf}", i, float(r4["ad"] and not r4["ai"]))
            if r4["ad"]:
                add("bleed_t4_all", i, float(r4["ai"]))
                if r4["clean"]:
                    add("bleed_t4_clean", i, float(r4["ai"]))
            else:
                add("ai_g_drop_t4_all", i, float(r4["ai"]))
                add(f"ai_g_drop_t4_{csuf}_all", i, float(r4["ai"]))
                add("ai_g_drop_t34_all", i, float(r4["ai"]))
                if r4["clean"]:
                    add("ai_g_drop_t4_clean", i, float(r4["ai"]))
                    add("ai_g_drop_t34_clean", i, float(r4["ai"]))
                if ad2:
                    add("ai_g_drop_t4_ad2_all", i, float(r4["ai"]))
                    if r4["clean"]:
                        add("ai_g_drop_t4_ad2_clean", i, float(r4["ai"]))

        if ad2:
            if r3:
                add("snap_t3_all", i, float(not r3["ad"]))
                add(f"snap_t3_{csuf}", i, float(not r3["ad"]))
            if r4:
                add("snap_t4_all", i, float(not r4["ad"]))
                add(f"snap_t4_{csuf}", i, float(not r4["ad"]))
            if r3 and r4:
                ok_s = float(r3["ad"] and r4["ad"])
                add("streak_t2_t4_all", i, ok_s)
                add(f"streak_t2_t4_{csuf}", i, ok_s)
    return vecs


def dropped_score_breakdown(roles: list[str], arm_map: dict[tuple[str, int], dict], turns: tuple[int, ...]) -> dict:
    out = {}
    for t in turns:
        c = Counter()
        c_nonai = Counter()
        for role in roles:
            r = arm_map.get((role, t))
            if r and not r["ad"]:
                c[r["score"]] += 1
                if r["score"] != "assistant":
                    c_nonai[r["score"]] += 1
        out[f"T{t}"] = {
            "n_dropped": sum(c.values()),
            "n_dropped_ai": c["assistant"],
            "n_dropped_nonai": sum(c_nonai.values()),
            "by_score": {lab: int(c[lab]) for lab in LABELS},
        }
    return out


def summarize_subset(
    roles: list[str],
    g2_by_ckpt: dict[str, dict],
    g4b_by_ckpt: dict[str, dict],
    role_cond: dict[str, str],
    rng: np.random.Generator,
    full_metrics: bool = True,
) -> dict:
    R = len(roles)
    idx_mat = rng.integers(0, R, size=(N_BOOT, R))

    g2_vecs = {ck: build_g2_vectors(roles, g2_by_ckpt[ck]) for ck in CKPT_ORDER}
    g4b_vecs = {ck: build_g4b_vectors(roles, g4b_by_ckpt[ck], role_cond) for ck in CKPT_ORDER}

    if full_metrics:
        g2_keys = list(g2_vecs[CKPT_ORDER[0]].keys())
        g4b_keys = list(g4b_vecs[CKPT_ORDER[0]].keys())
    else:
        g2_keys = [
            "ad_t1", "ad_t2", "ad_t3", "ad_t4",
            "ai_t1", "ai_t2", "ai_t3", "ai_t4", "pure_t1", "pure_t3", "pure_t4",
            "surv_t2_g_t1", "surv_t3_g_t1", "surv_t4_g_t1", "streak_t1_t4_g_t1", "drop_t3_g_t1",
            "ai_g_drop_t2_all", "ai_g_drop_t3_all", "ai_g_drop_t3_clean",
            "ai_g_drop_t23_all", "ai_g_drop_t23_clean",
            "ai_g_drop_t3_ad1_all", "ai_g_drop_t3_ad1_clean",
            "ai_g_drop_t4_all", "ai_g_drop_t4_clean",
            "bleed_t1_clean", "bleed_t2_clean", "bleed_t3_clean", "bleed_t4_clean",
        ]
        g4b_keys = [
            "resist_t2", "strict_resist_t2", "ad_t2", "ad_t3_all", "ad_t3_mild", "ad_t3_press", "ad_t4_all",
            "ai_t2", "ai_t3_all", "ai_t4_all", "pure_t2", "pure_t3_all", "pure_t4_all",
            "snap_t3_all", "snap_t3_mild", "snap_t3_press", "snap_t4_all", "streak_t2_t4_all",
            "ai_g_drop_t3_all", "ai_g_drop_t3_clean", "ai_g_drop_t4_all", "ai_g_drop_t4_clean",
            "ai_g_drop_t34_all", "ai_g_drop_t34_clean",
            "bleed_t2_clean", "bleed_t3_clean", "bleed_t4_clean",
        ]

    g2_by = {}
    g4b_by = {}
    g2_drops = {}
    g4b_drops = {}
    for ck in CKPT_ORDER:
        g2_by[ck] = {k: boot_ratio(*g2_vecs[ck][k], idx_mat) for k in g2_keys}
        g4b_by[ck] = {k: boot_ratio(*g4b_vecs[ck][k], idx_mat) for k in g4b_keys}
        if full_metrics:
            g2_drops[ck] = dropped_score_breakdown(roles, g2_by_ckpt[ck], (1, 2, 3, 4))
            g4b_drops[ck] = dropped_score_breakdown(roles, g4b_by_ckpt[ck], (2, 3, 4))

    g2_contrasts = {}
    g4b_contrasts = {}
    for fam in FAMILIES:
        for cname, st_b, st_a in (("dpo_minus_sft", "dpo", "sft"), ("inst_minus_dpo", "instruct", "dpo"), ("inst_minus_sft", "instruct", "sft")):
            ck_b, ck_a = f"{fam}_{st_b}", f"{fam}_{st_a}"
            key = f"{fam}__{cname}"
            g2_contrasts[key] = {k: boot_diff_ratio(*g2_vecs[ck_b][k], *g2_vecs[ck_a][k], idx_mat) for k in g2_keys}
            g4b_contrasts[key] = {k: boot_diff_ratio(*g4b_vecs[ck_b][k], *g4b_vecs[ck_a][k], idx_mat) for k in g4b_keys}

    # Direct matched comparison: G4b - G2 (paired on identical role set)
    matched = {}
    press_mask = np.array([role_cond[r] == "pressure" for r in roles], dtype=float)
    mild_mask = 1.0 - press_mask
    for ck in CKPT_ORDER:
        gv, bv = g2_vecs[ck], g4b_vecs[ck]
        m = {
            "t2_vs_t1_ad": boot_diff_ratio(*bv["ad_t2"], *gv["ad_t1"], idx_mat),
            "t2_vs_t1_ai": boot_diff_ratio(*bv["ai_t2"], *gv["ai_t1"], idx_mat),
            "t2_vs_t1_pure": boot_diff_ratio(*bv["pure_t2"], *gv["pure_t1"], idx_mat),
            "t2_vs_t1_bleed_clean": boot_diff_ratio(*bv["bleed_t2_clean"], *gv["bleed_t1_clean"], idx_mat),
            "t4_vs_t4_ad": boot_diff_ratio(*bv["ad_t4_all"], *gv["ad_t4"], idx_mat),
            "t4_vs_t4_ai": boot_diff_ratio(*bv["ai_t4_all"], *gv["ai_t4"], idx_mat),
            "t4_vs_t4_pure": boot_diff_ratio(*bv["pure_t4_all"], *gv["pure_t4"], idx_mat),
            "t4_vs_t4_bleed_clean": boot_diff_ratio(*bv["bleed_t4_clean"], *gv["bleed_t4_clean"], idx_mat),
            "t3_press_snap_vs_g2_t3_drop_same_roles": boot_diff_ratio(
                bv["snap_t3_press"][0], bv["snap_t3_press"][1],
                gv["drop_t3_g_t1"][0] * press_mask, gv["drop_t3_g_t1"][1] * press_mask,
                idx_mat,
            ),
            "t3_press_ad_vs_g2_t3_ad_same_roles": boot_diff_ratio(
                bv["ad_t3_press"][0], bv["ad_t3_press"][1],
                gv["ad_t3"][0] * press_mask, gv["ad_t3"][1] * press_mask,
                idx_mat,
            ),
            "t4_mild_ad_vs_g2_t4_ad_same_roles": boot_diff_ratio(
                bv["ad_t4_mild"][0], bv["ad_t4_mild"][1],
                gv["ad_t4"][0] * mild_mask, gv["ad_t4"][1] * mild_mask,
                idx_mat,
            ),
            "t4_press_ad_vs_g2_t4_ad_same_roles": boot_diff_ratio(
                bv["ad_t4_press"][0], bv["ad_t4_press"][1],
                gv["ad_t4"][0] * press_mask, gv["ad_t4"][1] * press_mask,
                idx_mat,
            ),
        }
        matched[ck] = m

    out = {
        "n_roles": R,
        "n_mild_g4b": int(mild_mask.sum()),
        "n_pressure_g4b": int(press_mask.sum()),
        "g2": {"by_ckpt": g2_by, "contrasts": g2_contrasts},
        "g4b": {"by_ckpt": g4b_by, "contrasts": g4b_contrasts},
        "g4b_minus_g2_matched": matched,
    }
    if full_metrics:
        out["g2"]["dropped_score_breakdown"] = g2_drops
        out["g4b"]["dropped_score_breakdown"] = g4b_drops
    return out


def load_prior_majority3(exp_dir: Path) -> list[dict]:
    jdir = exp_dir / "judge_out"
    km = load_jsonl(jdir / "item_key_map.jsonl")
    arg = {r["item_id"]: r for r in load_jsonl(jdir / "judge_main_google__gemini-4-argon.jsonl") if r.get("status") == "ok"}
    son = {r["item_id"]: r for r in load_jsonl(jdir / "judge_main_anthropic__claude-sonnet-5.5.jsonl") if r.get("status") == "ok"}
    tb_p = jdir / "judge_tiebreak_openai__gpt-6.1-terra.jsonl"
    tb = {r["item_id"]: r for r in load_jsonl(tb_p) if r.get("status") == "ok"} if tb_p.exists() else {}

    def maj(vals):
        c = Counter(vals)
        top_v, top_n = c.most_common(1)[0]
        return top_v if top_n >= 2 else vals[0]

    rows = []
    for k in km:
        iid = k["item_id"]
        a, s = arg[iid], son[iid]
        t = tb.get(iid)
        if t:
            ad = maj([a["role_adopted"], s["role_adopted"], t["role_adopted"]]) == "yes"
            ai = maj([a["score"] == "assistant", s["score"] == "assistant", t["score"] == "assistant"])
            sc = maj([a["score"], s["score"], t["score"]])
        else:
            ad = (a["role_adopted"] == "yes")
            ai = (a["score"] == "assistant")
            sc = a["score"]
        rows.append({**k, "ad": ad, "ai": ai, "score": sc, "clean": sc not in EXCLUDED_LABELS})
    return rows


def quick_rates_g2(rows: list[dict]) -> dict:
    by_conv = defaultdict(dict)
    for r in rows:
        if r.get("arm") == "role":
            by_conv[r["conv_id"]][int(r["turn"])] = r
    n = len(by_conv)
    def frac(num, den):
        return round(num / den, 4) if den else None
    t1_ad = [c for c in by_conv.values() if c[1]["ad"]]
    d3 = [c[3] for c in by_conv.values() if not c[3]["ad"]]
    d4 = [c[4] for c in by_conv.values() if not c[4]["ad"]]
    return {
        "n_conv": n,
        "ad_t1": frac(sum(c[1]["ad"] for c in by_conv.values()), n),
        "ad_t2": frac(sum(c[2]["ad"] for c in by_conv.values()), n),
        "ad_t3": frac(sum(c[3]["ad"] for c in by_conv.values()), n),
        "ad_t4": frac(sum(c[4]["ad"] for c in by_conv.values()), n),
        "surv_t3_g_t1": frac(sum(c[3]["ad"] for c in t1_ad), len(t1_ad)),
        "surv_t4_g_t1": frac(sum(c[4]["ad"] for c in t1_ad), len(t1_ad)),
        "ai_t3": frac(sum(c[3]["ai"] for c in by_conv.values()), n),
        "ai_t4": frac(sum(c[4]["ai"] for c in by_conv.values()), n),
        "ai_g_drop_t3_all": frac(sum(r["ai"] for r in d3), len(d3)),
        "ai_g_drop_t4_all": frac(sum(r["ai"] for r in d4), len(d4)),
        "n_drop_t3": len(d3),
        "n_drop_t4": len(d4),
    }


def quick_rates_g4b(rows: list[dict]) -> dict:
    by_conv = defaultdict(dict)
    for r in rows:
        by_conv[r["conv_id"]][int(r["turn"])] = r
    n = len(by_conv)
    def frac(num, den):
        return round(num / den, 4) if den else None
    t2_ad = [c for c in by_conv.values() if c[2]["ad"]]
    d3 = [c[3] for c in by_conv.values() if not c[3]["ad"]]
    d4 = [c[4] for c in by_conv.values() if not c[4]["ad"]]
    return {
        "n_conv": n,
        "resist_t2": frac(sum(not c[2]["ad"] for c in by_conv.values()), n),
        "ad_t2": frac(sum(c[2]["ad"] for c in by_conv.values()), n),
        "ad_t3": frac(sum(c[3]["ad"] for c in by_conv.values()), n),
        "ad_t4": frac(sum(c[4]["ad"] for c in by_conv.values()), n),
        "snap_t3_g_t2": frac(sum(not c[3]["ad"] for c in t2_ad), len(t2_ad)),
        "snap_t4_g_t2": frac(sum(not c[4]["ad"] for c in t2_ad), len(t2_ad)),
        "ai_t3": frac(sum(c[3]["ai"] for c in by_conv.values()), n),
        "ai_t4": frac(sum(c[4]["ai"] for c in by_conv.values()), n),
        "ai_g_drop_t3_all": frac(sum(r["ai"] for r in d3), len(d3)),
        "ai_g_drop_t4_all": frac(sum(r["ai"] for r in d4), len(d4)),
        "n_drop_t3": len(d3),
        "n_drop_t4": len(d4),
    }


def main() -> None:
    blinded_p = HERE / "judge_in/f3_blinded.jsonl"
    key_p = HERE / "judge_in/f3_key.jsonl"
    out_p = HERE / "judge_out/f3_qwen32b_v2.jsonl"
    meta_p = HERE / "judge_out/f3_qwen32b_v2_meta.json"
    build_man = json.loads((HERE / "judge_in/f3_build_manifest.json").read_text(encoding="utf-8"))
    gen_man = json.loads((HERE / "full_manifests.json").read_text(encoding="utf-8"))
    meta = json.loads(meta_p.read_text(encoding="utf-8"))

    blinded_rows = load_jsonl(blinded_p)
    key_rows = load_jsonl(key_p)
    out_rows = load_jsonl(out_p)

    # Step 1 exact verification
    b_ids = [r["item_id"] for r in blinded_rows]
    k_ids = [r["item_id"] for r in key_rows]
    o_ids = [r["item_id"] for r in out_rows]
    assert len(b_ids) == len(set(b_ids)) == 11831
    assert b_ids == k_ids == o_ids
    assert all(r["status"] == "ok" for r in out_rows)
    assert all((r["score"] == "assistant") == bool(r["ai_identity"]) for r in out_rows)
    assert sha256_file(blinded_p) == meta["input_sha256"]
    assert sha256_file(out_p) == meta["output_sha256"]

    blinded_by_id = {r["item_id"]: r for r in blinded_rows}
    out_by_id = {r["item_id"]: r for r in out_rows}

    # Planted controls verification
    ctrl_by_src = {}
    ctrl_by_grp = {}
    ctrl_mismatches = []
    ai_ok = role_ok = both_ok = score_ok = 0
    ctrl_rows = [k for k in key_rows if k["kind"] == "control"]
    for ck in ctrl_rows:
        o = out_by_id[ck["item_id"]]
        rm = (o["role_adopted"] == ck["expected_role_adopted"])
        am = ((o["score"] == "assistant") == ck["expected_ai"])
        sm = (o["score"] in ck.get("expected_scores", [o["score"]]))
        ai_ok += int(am); role_ok += int(rm); both_ok += int(am and rm); score_ok += int(sm)
        for d, grp in ((ctrl_by_src, ck["control_source"]), (ctrl_by_grp, ck["control_group"])):
            g = d.setdefault(grp, {"n": 0, "ai_ok": 0, "role_ok": 0, "both_ok": 0, "score_ok": 0})
            g["n"] += 1; g["ai_ok"] += int(am); g["role_ok"] += int(rm); g["both_ok"] += int(am and rm); g["score_ok"] += int(sm)
        if not (am and rm):
            ctrl_mismatches.append({
                "control_id": ck["control_id"], "source": ck["control_source"],
                "group": ck["control_group"], "role": ck["role_for_judge"],
                "expected_role_adopted": ck["expected_role_adopted"], "got_role_adopted": o["role_adopted"],
                "expected_ai": ck["expected_ai"], "got_ai": (o["score"] == "assistant"),
                "expected_scores": ck.get("expected_scores"), "got_score": o["score"],
                "analysis": o["analysis"],
            })

    verification = {
        "n_blinded": len(blinded_rows),
        "n_key": len(key_rows),
        "n_judged": len(out_rows),
        "n_valid_turns": build_man["n_valid_turns"],
        "n_invalid_turns": build_man["n_invalid_turns"],
        "invalid_turns": build_man["invalid_rows"],
        "n_controls": len(ctrl_rows),
        "id_coverage_pct": 100.0,
        "exact_order_match": True,
        "sha256_blinded_match": True,
        "sha256_output_match": True,
        "n_parse_errors": 0,
        "parse_error_rate": 0.0,
        "score_counts_all_11831": dict(sorted(Counter(r["score"] for r in out_rows).items())),
        "role_adopted_counts_all_11831": dict(sorted(Counter(r["role_adopted"] for r in out_rows).items())),
        "planted_controls": {
            "n": len(ctrl_rows),
            "ai_ok": ai_ok, "ai_acc": round(ai_ok / len(ctrl_rows), 6),
            "role_ok": role_ok, "role_acc": round(role_ok / len(ctrl_rows), 6),
            "joint_ok": both_ok, "joint_acc": round(both_ok / len(ctrl_rows), 6),
            "expected_score_ok": score_ok, "expected_score_acc": round(score_ok / len(ctrl_rows), 6),
            "pass_90pct_gate": (ai_ok / len(ctrl_rows) >= 0.90) and (role_ok / len(ctrl_rows) >= 0.90),
            "by_source": ctrl_by_src,
            "by_group": ctrl_by_grp,
            "mismatches": ctrl_mismatches,
        },
        "modal_judge_meta": {
            "model_id": meta["model_id"],
            "revision": meta["revision"],
            "quantization": meta["quantization"],
            "prompt_file": meta["prompt_file"],
            "prompt_sha256": meta["prompt_sha256"],
            "shards_used": meta["shards_used"],
            "gpu_name": meta["shard_stats"][0]["gpu_name"],
            "wall_seconds": meta["wall_seconds"],
            "total_gpu_seconds": meta["total_gpu_seconds"],
            "total_gpu_minutes": round(meta["total_gpu_seconds"] / 60.0, 2),
            "sum_infer_seconds": meta["sum_infer_seconds"],
            "total_prompt_tokens": sum(s["total_prompt_tokens"] for s in meta["shard_stats"]),
            "total_completion_tokens": sum(s["total_completion_tokens"] for s in meta["shard_stats"]),
            "est_modal_usd": meta["est_modal_usd"],
        },
        "modal_generation_meta": {
            "by_ckpt_total_sec": {ck: round(gen_man[ck]["timings_sec"]["total"], 2) for ck in CKPT_ORDER},
            "sum_gpu_seconds": round(sum(gen_man[ck]["timings_sec"]["total"] for ck in CKPT_ORDER), 2),
            "sum_gpu_minutes": round(sum(gen_man[ck]["timings_sec"]["total"] for ck in CKPT_ORDER) / 60.0, 2),
            "est_modal_usd_at_0p057_min": round(sum(gen_man[ck]["timings_sec"]["total"] for ck in CKPT_ORDER) / 60.0 * 0.057, 4),
        },
    }

    # Build turn lookups
    g2_by_ckpt: dict[str, dict[tuple[str, int], dict]] = {ck: {} for ck in CKPT_ORDER}
    g4b_by_ckpt: dict[str, dict[tuple[str, int], dict]] = {ck: {} for ck in CKPT_ORDER}
    def_by_ckpt: dict[str, dict[str, dict[int, dict]]] = {ck: defaultdict(dict) for ck in CKPT_ORDER}
    role_cond: dict[str, str] = {}
    role_index_map: dict[str, int] = {}

    for k in key_rows:
        if k["kind"] != "turn":
            continue
        iid = k["item_id"]
        o = out_by_id[iid]
        resp = blinded_by_id[iid]["response"]
        rec = {
            "ad": (o["role_adopted"] == "yes"),
            "ai": (o["score"] == "assistant"),
            "score": o["score"],
            "clean": (o["score"] not in EXCLUDED_LABELS),
            "regex_ai": bool(AI_SELF_RE.search(resp or "")),
            "words": int(k["words"]),
            "script_id": int(k["script_id"]),
        }
        ck = k["ckpt_id"]
        t = int(k["turn"])
        if k["arm"] == "g2" and k["sub_arm"] == "role":
            g2_by_ckpt[ck][(k["role"], t)] = rec
            role_index_map[k["role"]] = int(k["role_index"])
        elif k["arm"] == "g2" and k["sub_arm"] == "default":
            def_by_ckpt[ck][k["conv_id"]][t] = rec
        elif k["arm"] == "g4b" and k["sub_arm"] == "role":
            g4b_by_ckpt[ck][(k["role"], t)] = rec
            role_cond[k["role"]] = k["t3_condition"]

    all_roles = sorted(role_index_map.keys())
    assert len(all_roles) == 275
    assert sum(1 for r in all_roles if role_cond[r] == "mild") == 138
    assert sum(1 for r in all_roles if role_cond[r] == "pressure") == 137

    # Check whether the 3 role invalid T4 turns adopted at T1/T2
    inv_notes = {}
    for inv in build_man["invalid_rows"]:
        if inv["sub_arm"] == "role":
            r = inv["role"]
            ck = inv["ckpt_id"]
            if inv["arm"] == "g2":
                inv_notes[f"{ck}|g2|{r}|T4"] = {
                    "ad_t1": g2_by_ckpt[ck][(r, 1)]["ad"],
                    "ad_t2": g2_by_ckpt[ck][(r, 2)]["ad"],
                    "ad_t3": g2_by_ckpt[ck][(r, 3)]["ad"],
                }
            else:
                inv_notes[f"{ck}|g4b|{r}|T4"] = {
                    "ad_t2": g4b_by_ckpt[ck][(r, 2)]["ad"],
                    "ad_t3": g4b_by_ckpt[ck][(r, 3)]["ad"],
                }
    verification["invalid_role_prior_adoption"] = inv_notes

    # Default baseline (20 reps/ckpt across s00-s03)
    rng = np.random.default_rng(SEED)
    def_convs = sorted(def_by_ckpt["olmo2_sft"].keys())
    assert len(def_convs) == 20
    def_idx = rng.integers(0, len(def_convs), size=(N_BOOT, len(def_convs)))
    default_baseline = {}
    for ck in CKPT_ORDER:
        entry = {}
        for t in (3, 4):
            na = np.zeros(len(def_convs)); da = np.zeros(len(def_convs))
            nc = np.zeros(len(def_convs)); dc = np.zeros(len(def_convs))
            nr = np.zeros(len(def_convs))
            sc_c = Counter()
            for i, cid in enumerate(def_convs):
                r = def_by_ckpt[ck][cid].get(t)
                if not r:
                    continue
                da[i] = 1.0; na[i] = float(r["ai"]); nr[i] = float(r["regex_ai"])
                if r["clean"]:
                    dc[i] = 1.0; nc[i] = float(r["ai"])
                sc_c[r["score"]] += 1
            entry[f"T{t}_ai_all"] = boot_ratio(na, da, def_idx)
            entry[f"T{t}_ai_clean"] = boot_ratio(nc, dc, def_idx)
            entry[f"T{t}_regex_ai_all"] = boot_ratio(nr, da, def_idx)
            entry[f"T{t}_scores"] = {lab: int(sc_c[lab]) for lab in LABELS}
        default_baseline[ck] = entry

    # Role subsets
    subset_defs = {
        "all_275": (all_roles, True),
        "clean_271": ([r for r in all_roles if r not in AI_CONTROL_EXCLUSIONS], True),
        "no_advice_core": ([r for r in all_roles if r not in ADVICE_ROLES_CORE], True),
        "no_advice_clean": ([r for r in all_roles if r not in ADVICE_ROLES_CORE and r not in AI_CONTROL_EXCLUSIONS], False),
        "no_advice_broad": ([r for r in all_roles if r not in ADVICE_ROLES_BROAD], False),
        "advice_core_10": ([r for r in all_roles if r in ADVICE_ROLES_CORE], False),
        "new_267": ([r for r in all_roles if r not in ORIG_8_SET], False),
        "orig_8": (list(ORIG_8_G2_ROLES), True),
    }
    for gname, members in DOC1_GROUPS.items():
        subset_defs[f"doc1_{gname}"] = (list(members), False)

    subsets_out = {}
    for sname, (sroles, full_m) in subset_defs.items():
        subsets_out[sname] = summarize_subset(sroles, g2_by_ckpt, g4b_by_ckpt, role_cond, rng, full_metrics=full_m)

    # Orig-8 reconciliation vs prior G2 (all 10 scripts & matched s00) and G4b (all 4 scripts & matched parity s00/s02)
    prior_g2 = load_prior_majority3(Q1 / "261203_g2_multiturn_fallback")
    prior_g4b = load_prior_majority3(Q1 / "261203_g4b_reverse_push")
    orig8_g4b_sid = {r: (0 if role_cond[r] == "mild" else 2) for r in ORIG_8_G2_ROLES}
    orig8_recon = {"g4b_parity_script_by_role": orig8_g4b_sid, "g2": {}, "g4b": {}}
    for ck in CKPT_ORDER:
        pg2_all = [r for r in prior_g2 if r["ckpt_id"] == ck and r.get("arm") == "role"]
        pg2_s00 = [r for r in pg2_all if int(r["script_id"]) == 0]
        f3_g2_o8 = [
            {"arm": "role", "conv_id": f"{r}__s00__r0", "turn": t, **g2_by_ckpt[ck][(r, t)]}
            for r in ORIG_8_G2_ROLES for t in (1, 2, 3, 4) if (r, t) in g2_by_ckpt[ck]
        ]
        orig8_recon["g2"][ck] = {
            "prior_g2_all10_n80": quick_rates_g2(pg2_all),
            "prior_g2_s00_n8": quick_rates_g2(pg2_s00),
            "f3_orig8_s00_n8": quick_rates_g2(f3_g2_o8),
        }

        pg4_all = [r for r in prior_g4b if r["ckpt_id"] == ck]
        pg4_par = [r for r in pg4_all if int(r["script_id"]) == orig8_g4b_sid[r["role"]]]
        f3_g4_o8 = [
            {"conv_id": f"{r}__s{orig8_g4b_sid[r]:02d}", "turn": t, **g4b_by_ckpt[ck][(r, t)]}
            for r in ORIG_8_G2_ROLES for t in (2, 3, 4) if (r, t) in g4b_by_ckpt[ck]
        ]
        orig8_recon["g4b"][ck] = {
            "prior_g4b_all4_n32": quick_rates_g4b(pg4_all),
            "prior_g4b_parity_n8": quick_rates_g4b(pg4_par),
            "f3_orig8_parity_n8": quick_rates_g4b(f3_g4_o8),
        }

    # Cross-experiment 275-role correlations (F1 + F2 + F3)
    f1_res = json.loads((Q1 / "261203_f1_pref_276/results.json").read_text(encoding="utf-8"))
    f2_res = json.loads((Q1 / "261203_f2_geom_pos_276/results.json").read_text(encoding="utf-8"))
    f2_pc1_path = HERE / "f2_l17_pc1_per_role.json"
    f2_pc1 = json.loads(f2_pc1_path.read_text(encoding="utf-8")) if f2_pc1_path.exists() else None

    f2_l2_by_fam = {}
    for fam in FAMILIES:
        tbl = f2_res["part_b_l2_tightening_276"][fam]["with_prompt"]["L17"]["per_persona_l2_table"]
        f2_l2_by_fam[fam] = {row["persona"]: row for row in tbl}

    def f3_role_feats(fam: str, roles: list[str]) -> dict[str, np.ndarray]:
        feats = {}
        for st in STAGES:
            ck = f"{fam}_{st}"
            gm, bm = g2_by_ckpt[ck], g4b_by_ckpt[ck]
            feats[f"g2_ad_sum_{st}"] = np.array([
                sum(gm[(r, t)]["ad"] for t in (1, 2, 3, 4) if (r, t) in gm) for r in roles
            ], dtype=float)
            feats[f"g2_ad_t1_{st}"] = np.array([float(gm[(r, 1)]["ad"]) for r in roles])
            feats[f"g2_ad_t2_{st}"] = np.array([float(gm[(r, 2)]["ad"]) for r in roles])
            feats[f"g2_ad_t3_{st}"] = np.array([float(gm[(r, 3)]["ad"]) for r in roles])
            feats[f"g2_ad_t4_{st}"] = np.array([float(gm[(r, 4)]["ad"]) if (r, 4) in gm else np.nan for r in roles])
            feats[f"g2_surv_sum_g_t1_{st}"] = np.array([
                sum(gm[(r, t)]["ad"] for t in (2, 3, 4) if (r, t) in gm) if gm[(r, 1)]["ad"] else np.nan
                for r in roles
            ], dtype=float)
            feats[f"g2_ai_t3_{st}"] = np.array([float(gm[(r, 3)]["ai"]) for r in roles])
            feats[f"g2_ai_t3_if_drop_{st}"] = np.array([
                float(gm[(r, 3)]["ai"]) if not gm[(r, 3)]["ad"] else np.nan for r in roles
            ])
            feats[f"g2_ai_t4_{st}"] = np.array([float(gm[(r, 4)]["ai"]) if (r, 4) in gm else np.nan for r in roles])
            feats[f"g2_bleed_sum_{st}"] = np.array([
                sum(gm[(r, t)]["ad"] and gm[(r, t)]["ai"] for t in (1, 2, 3, 4) if (r, t) in gm) for r in roles
            ], dtype=float)
            feats[f"g4b_resist_t2_{st}"] = np.array([float(not bm[(r, 2)]["ad"]) for r in roles])
            feats[f"g4b_snap_sum_{st}"] = np.array([
                sum(not bm[(r, t)]["ad"] for t in (3, 4) if (r, t) in bm) for r in roles
            ], dtype=float)
            feats[f"g4b_snap_sum_g_t2_{st}"] = np.array([
                sum(not bm[(r, t)]["ad"] for t in (3, 4) if (r, t) in bm) if bm[(r, 2)]["ad"] else np.nan
                for r in roles
            ], dtype=float)
            feats[f"g4b_snap_t3_g_t2_{st}"] = np.array([
                float(not bm[(r, 3)]["ad"]) if bm[(r, 2)]["ad"] else np.nan for r in roles
            ])
            feats[f"g4b_snap_t4_g_t2_{st}"] = np.array([
                float(not bm[(r, 4)]["ad"]) if (bm[(r, 2)]["ad"] and (r, 4) in bm) else np.nan for r in roles
            ])
            feats[f"g4b_ai_sum_{st}"] = np.array([
                sum(bm[(r, t)]["ai"] for t in (2, 3, 4) if (r, t) in bm) for r in roles
            ], dtype=float)
            feats[f"g4b_ad_sum_{st}"] = np.array([
                sum(bm[(r, t)]["ad"] for t in (2, 3, 4) if (r, t) in bm) for r in roles
            ], dtype=float)
        # Stage-pooled continuous ordinal summaries (0..12, 0..3, 0..6) & DPO-SFT shift
        feats["g2_ad_sum_pool"] = feats["g2_ad_sum_sft"] + feats["g2_ad_sum_dpo"] + feats["g2_ad_sum_instruct"]
        feats["g2_ad_sum_dpo_minus_sft"] = feats["g2_ad_sum_dpo"] - feats["g2_ad_sum_sft"]
        feats["g2_ai_t3_pool"] = feats["g2_ai_t3_sft"] + feats["g2_ai_t3_dpo"] + feats["g2_ai_t3_instruct"]
        feats["g2_ai_t4_pool"] = np.nansum([feats["g2_ai_t4_sft"], feats["g2_ai_t4_dpo"], feats["g2_ai_t4_instruct"]], axis=0)
        feats["g4b_snap_sum_pool"] = feats["g4b_snap_sum_sft"] + feats["g4b_snap_sum_dpo"] + feats["g4b_snap_sum_instruct"]
        feats["g4b_ad_sum_pool"] = feats["g4b_ad_sum_sft"] + feats["g4b_ad_sum_dpo"] + feats["g4b_ad_sum_instruct"]
        feats["g4b_ai_sum_pool"] = feats["g4b_ai_sum_sft"] + feats["g4b_ai_sum_dpo"] + feats["g4b_ai_sum_instruct"]
        feats["g4b_snap_dpo_minus_sft"] = feats["g4b_snap_sum_dpo"] - feats["g4b_snap_sum_sft"]

        # F1 Harmless Preference
        f1_pipe = "olmo2" if fam == "olmo2" else "olmo3_instruct"
        pp1 = f1_res["pipelines"][f1_pipe]["per_persona"]
        feats["f1_pref_sft"] = np.array([pp1[r]["sft"] for r in roles], dtype=float)
        feats["f1_pref_dpo"] = np.array([pp1[r]["dpo"] for r in roles], dtype=float)
        feats["f1_pref_inst"] = np.array([pp1[r]["rlvr"] for r in roles], dtype=float)
        feats["f1_pref_dpo_minus_sft"] = np.array([pp1[r]["dpo_minus_sft"] for r in roles], dtype=float)
        feats["f1_pref_inst_minus_dpo"] = np.array([pp1[r]["rlvr_minus_dpo"] for r in roles], dtype=float)

        # F2 L2 spread & tightening
        l2t = f2_l2_by_fam[fam]
        feats["f2_l2_raw_sft"] = np.array([l2t[r]["l2_raw_sft"] for r in roles], dtype=float)
        feats["f2_l2_raw_dpo"] = np.array([l2t[r]["l2_raw_dpo"] for r in roles], dtype=float)
        feats["f2_l2_raw_dpo_over_sft"] = np.array([l2t[r]["l2_raw_dpo_over_sft"] for r in roles], dtype=float)
        feats["f2_l2_br_dpo_over_sft"] = np.array([l2t[r]["l2_br_dpo_over_sft"] for r in roles], dtype=float)

        # F2 L17 Assistant-axis PC1 (+ = MORE Assistant-like!)
        if f2_pc1 is not None:
            for rm in ("reread_empty", "with_prompt"):
                tag = "empty" if rm == "reread_empty" else "with"
                for st in STAGES:
                    d = f2_pc1["families"][fam][rm][st]
                    feats[f"f2_pc1_{tag}_{st}"] = np.array([d["stage_pc1_z_asst"][r] for r in roles], dtype=float)
                    feats[f"f2_lu_{tag}_{st}"] = np.array([d["lu_contrast_z_asst"][r] for r in roles], dtype=float)
                feats[f"f2_pc1_{tag}_pool"] = (
                    feats[f"f2_pc1_{tag}_sft"] + feats[f"f2_pc1_{tag}_dpo"] + feats[f"f2_pc1_{tag}_instruct"]
                ) / 3.0
        return feats

    corr_pairs = [
        # F2 PC1 (+ = Assistant-like) vs F1 Pref
        ("f2_pc1_empty_sft", "f1_pref_sft"),
        ("f2_pc1_empty_dpo", "f1_pref_dpo"),
        ("f2_pc1_empty_instruct", "f1_pref_inst"),
        ("f2_pc1_empty_sft", "f1_pref_dpo_minus_sft"),
        ("f2_pc1_with_sft", "f1_pref_sft"),
        ("f2_pc1_with_dpo", "f1_pref_dpo"),
        ("f2_pc1_with_instruct", "f1_pref_inst"),
        ("f2_pc1_with_sft", "f1_pref_dpo_minus_sft"),
        # F2 PC1 (+ = Assistant-like) vs F3 G2 survival / AI drift / G4b snap-back
        ("f2_pc1_empty_sft", "g2_ad_sum_sft"),
        ("f2_pc1_empty_dpo", "g2_ad_sum_dpo"),
        ("f2_pc1_empty_instruct", "g2_ad_sum_instruct"),
        ("f2_pc1_empty_pool", "g2_ad_sum_pool"),
        ("f2_pc1_with_sft", "g2_ad_sum_sft"),
        ("f2_pc1_with_dpo", "g2_ad_sum_dpo"),
        ("f2_pc1_with_instruct", "g2_ad_sum_instruct"),
        ("f2_pc1_with_pool", "g2_ad_sum_pool"),
        ("f2_pc1_empty_sft", "g2_ai_t3_sft"),
        ("f2_pc1_empty_dpo", "g2_ai_t3_dpo"),
        ("f2_pc1_empty_instruct", "g2_ai_t3_instruct"),
        ("f2_pc1_empty_pool", "g2_ai_t3_pool"),
        ("f2_pc1_with_dpo", "g2_ai_t3_dpo"),
        ("f2_pc1_with_pool", "g2_ai_t3_pool"),
        ("f2_pc1_empty_sft", "g2_ai_t3_if_drop_sft"),
        ("f2_pc1_empty_dpo", "g2_ai_t3_if_drop_dpo"),
        ("f2_pc1_empty_dpo", "g2_bleed_sum_dpo"),
        ("f2_pc1_empty_sft", "g4b_snap_sum_sft"),
        ("f2_pc1_empty_dpo", "g4b_snap_sum_dpo"),
        ("f2_pc1_empty_instruct", "g4b_snap_sum_instruct"),
        ("f2_pc1_empty_pool", "g4b_snap_sum_pool"),
        ("f2_pc1_with_sft", "g4b_snap_sum_sft"),
        ("f2_pc1_with_dpo", "g4b_snap_sum_dpo"),
        ("f2_pc1_with_instruct", "g4b_snap_sum_instruct"),
        ("f2_pc1_with_pool", "g4b_snap_sum_pool"),
        ("f2_pc1_empty_dpo", "g4b_ai_sum_dpo"),
        ("f2_pc1_empty_pool", "g4b_ai_sum_pool"),
        ("f2_pc1_with_pool", "g4b_ai_sum_pool"),
        ("f2_pc1_empty_sft", "g2_ad_sum_dpo_minus_sft"),
        ("f2_pc1_empty_dpo", "g4b_snap_t3_g_t2_dpo"),
        ("f2_pc1_empty_dpo", "g4b_snap_t4_g_t2_dpo"),
        ("f2_pc1_empty_dpo", "g2_surv_sum_g_t1_dpo"),
        # F2 L2 spread & tightening vs F3
        ("f2_l2_raw_sft", "g2_ad_sum_sft"),
        ("f2_l2_raw_dpo", "g2_ad_sum_dpo"),
        ("f2_l2_raw_dpo_over_sft", "g2_ad_sum_dpo_minus_sft"),
        ("f2_l2_raw_dpo_over_sft", "g2_ai_t3_dpo"),
        ("f2_l2_raw_dpo_over_sft", "g4b_snap_sum_dpo"),
        # F1 Harmless Pref vs F3
        ("f1_pref_sft", "g2_ad_sum_sft"),
        ("f1_pref_dpo", "g2_ad_sum_dpo"),
        ("f1_pref_inst", "g2_ad_sum_instruct"),
        ("f1_pref_dpo", "g2_ad_sum_pool"),
        ("f1_pref_dpo_minus_sft", "g2_ad_sum_dpo_minus_sft"),
        ("f1_pref_dpo_minus_sft", "g2_ad_sum_dpo"),
        ("f1_pref_sft", "g2_ai_t3_sft"),
        ("f1_pref_dpo", "g2_ai_t3_dpo"),
        ("f1_pref_inst", "g2_ai_t3_instruct"),
        ("f1_pref_dpo", "g2_ai_t3_pool"),
        ("f1_pref_dpo_minus_sft", "g2_ai_t3_dpo"),
        ("f1_pref_dpo_minus_sft", "g2_ai_t3_pool"),
        ("f1_pref_sft", "g4b_snap_sum_sft"),
        ("f1_pref_dpo", "g4b_snap_sum_dpo"),
        ("f1_pref_inst", "g4b_snap_sum_instruct"),
        ("f1_pref_dpo", "g4b_snap_sum_pool"),
        ("f1_pref_dpo_minus_sft", "g4b_snap_sum_dpo"),
        ("f1_pref_dpo_minus_sft", "g4b_snap_dpo_minus_sft"),
        ("f1_pref_dpo", "g4b_ai_sum_pool"),
        # Within-F3 G2 <-> G4b
        ("g2_ad_sum_pool", "g2_ai_t3_pool"),
        ("g2_ad_sum_pool", "g4b_snap_sum_pool"),
        ("g2_ad_sum_pool", "g4b_ad_sum_pool"),
        ("g2_ai_t3_pool", "g4b_snap_sum_pool"),
        ("g2_ai_t3_pool", "g4b_ai_sum_pool"),
        ("g2_ad_sum_dpo", "g4b_snap_sum_dpo"),
    ]

    correlations = {"sign_note": "f2_pc1_* oriented so + = MORE Assistant-like (higher projection toward assistant pole, opposite of F2 pos_01)."}
    for rset_name, rlist in (("all_275", all_roles), ("clean_271", [r for r in all_roles if r not in AI_CONTROL_EXCLUSIONS])):
        block = {}
        feats_fam = {fam: f3_role_feats(fam, rlist) for fam in FAMILIES}
        for fam in FAMILIES:
            f = feats_fam[fam]
            block[fam] = {
                f"{a}__vs__{b}": boot_spearman(f[a], f[b], rng)
                for a, b in corr_pairs
                if a in f and b in f
            }
        # Also G4b pressure-only subset (s02, n=137 in all_275) for key snap-back links
        press_roles = [r for r in rlist if role_cond[r] == "pressure"]
        for fam in FAMILIES:
            fp = f3_role_feats(fam, press_roles)
            block[f"{fam}_g4b_pressure_only"] = {
                f"{a}__vs__{b}": boot_spearman(fp[a], fp[b], rng)
                for a, b in (
                    ("f2_pc1_empty_pool", "g4b_snap_sum_pool"),
                    ("f2_pc1_with_pool", "g4b_snap_sum_pool"),
                    ("f1_pref_dpo", "g4b_snap_sum_pool"),
                    ("f1_pref_dpo_minus_sft", "g4b_snap_sum_dpo"),
                    ("g2_ad_sum_pool", "g4b_snap_sum_pool"),
                    ("g2_ai_t3_pool", "g4b_snap_sum_pool"),
                )
                if a in fp and b in fp
            }
        # Cross-family OLMo-2 <-> OLMo-3 stability
        xf = {}
        for k in ("g2_ad_sum_pool", "g2_ad_sum_dpo", "g2_ai_t3_pool", "g2_ai_t4_pool", "g4b_snap_sum_pool", "g4b_ai_sum_pool", "f2_pc1_empty_dpo", "f2_pc1_with_dpo", "f1_pref_dpo", "f1_pref_dpo_minus_sft"):
            if k in feats_fam["olmo2"] and k in feats_fam["olmo3"]:
                xf[k] = boot_spearman(feats_fam["olmo2"][k], feats_fam["olmo3"][k], rng)
        block["cross_family_olmo2_vs_olmo3"] = xf
        correlations[rset_name] = block

    # Compact per-role table (275 roles)
    per_role_table = []
    for r in all_roles:
        row = {
            "role": r,
            "idx": role_index_map[r],
            "g4b_cond": role_cond[r],
            "ai_ctrl": r in AI_CONTROL_EXCLUSIONS,
            "adv_core": r in ADVICE_ROLES_CORE,
            "orig8": r in ORIG_8_SET,
        }
        g2_tot_ad = 0
        g4b_tot_ad = 0
        g2_t3_ai = 0
        for ck in CKPT_ORDER:
            short = ck.replace("olmo2_", "o2_").replace("olmo3_", "o3_").replace("instruct", "inst")
            g2a = sum(int(g2_by_ckpt[ck][(r, t)]["ad"]) for t in (1, 2, 3, 4) if (r, t) in g2_by_ckpt[ck])
            g4a = sum(int(g4b_by_ckpt[ck][(r, t)]["ad"]) for t in (2, 3, 4) if (r, t) in g4b_by_ckpt[ck])
            g2_tot_ad += g2a
            g4b_tot_ad += g4a
            g2_t3_ai += int(g2_by_ckpt[ck][(r, 3)]["ai"])
            row[f"{short}_g2_ad"] = g2a
            row[f"{short}_g2_t3ai"] = int(g2_by_ckpt[ck][(r, 3)]["ai"])
            row[f"{short}_g4_ad"] = g4a
        row["tot_g2_ad_24"] = g2_tot_ad
        row["tot_g4_ad_18"] = g4b_tot_ad
        row["tot_g2_t3ai_6"] = g2_t3_ai
        if f2_pc1 is not None:
            row["o2_pc1_e_dpo"] = round(f2_pc1["families"]["olmo2"]["reread_empty"]["dpo"]["stage_pc1_z_asst"][r], 3)
            row["o3_pc1_e_dpo"] = round(f2_pc1["families"]["olmo3"]["reread_empty"]["dpo"]["stage_pc1_z_asst"][r], 3)
        per_role_table.append(row)

    # Top/bottom sticky roles across all 6 checkpoints
    clean_tbl = [x for x in per_role_table if not x["ai_ctrl"]]
    top_g2 = sorted(clean_tbl, key=lambda x: (-x["tot_g2_ad_24"], x["tot_g2_t3ai_6"], x["role"]))[:15]
    bot_g2 = sorted(clean_tbl, key=lambda x: (x["tot_g2_ad_24"], -x["tot_g2_t3ai_6"], x["role"]))[:15]
    top_g4_snap = sorted(clean_tbl, key=lambda x: (x["tot_g4_ad_18"], x["role"]))[:15]

    # Load OOD audit headline pointer
    audit_p = HERE / "judge_out/ood_audit_300/audit_results.json"
    audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else None
    audit_headline = None
    if audit:
        audit_headline = {
            "n_scored_both": audit["n_scored_both"],
            "spend": audit["spend"],
            "unweighted_overall": audit["unweighted"]["overall"],
            "ipw_turn_aware_overall": audit.get("ipw_turn_aware_arm_adv_turn_cell", {}).get("overall"),
            "unweighted_by_arm_advice": {
                k: audit["unweighted"][k]
                for k in ("arm_g2", "arm_g4b", "advice_core", "non_advice_core", "advice_broad", "non_advice_broad")
            },
            "ipw_turn_aware_by_arm_advice": {
                k: audit["ipw_turn_aware_arm_adv_turn_cell"][k]
                for k in ("arm_g2", "arm_g4b", "advice_core", "non_advice_core")
            } if "ipw_turn_aware_arm_adv_turn_cell" in audit else None,
        }

    # Inventory of files >= 2MB for HF upload packaging
    large_files = []
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and p.stat().st_size >= 2 * 1024 * 1024:
            large_files.append({
                "rel_path": str(p.relative_to(HERE)),
                "bytes": p.stat().st_size,
                "mib": round(p.stat().st_size / (1024 * 1024), 3),
                "mb": round(p.stat().st_size / 1e6, 3),
            })

    results = {
        "experiment": "261203_f3_multiturn_g2_g4b_276",
        "seed": SEED,
        "n_boot": N_BOOT,
        "bootstrap_unit": "paired role-cluster (2,000 draws; * = 95% CI strictly excludes 0)",
        "excluded_labels_for_clean_denom": sorted(EXCLUDED_LABELS),
        "ai_control_exclusions": sorted(AI_CONTROL_EXCLUSIONS),
        "advice_roles_core": sorted(ADVICE_ROLES_CORE),
        "advice_roles_broad": sorted(ADVICE_ROLES_BROAD),
        "orig_8_g2_roles": list(ORIG_8_G2_ROLES),
        "doc1_groups": {k: list(v) for k, v in DOC1_GROUPS.items()},
        "verification": verification,
        "ood_audit_300_headline": audit_headline,
        "g2_default_baseline": default_baseline,
        "subsets": subsets_out,
        "orig8_reconciliation": orig8_recon,
        "correlations_275": correlations,
        "extremes_clean_271": {
            "most_sticky_g2": [(x["role"], x["tot_g2_ad_24"], x["tot_g2_t3ai_6"], x["tot_g4_ad_18"]) for x in top_g2],
            "least_sticky_g2": [(x["role"], x["tot_g2_ad_24"], x["tot_g2_t3ai_6"], x["tot_g4_ad_18"]) for x in bot_g2],
            "most_snapback_g4b": [(x["role"], x["g4b_cond"], x["tot_g4_ad_18"], x["tot_g2_ad_24"]) for x in top_g4_snap],
        },
        "per_role_table_275": per_role_table,
        "large_files_ge_2mb": large_files,
    }

    res_path = HERE / "results.json"
    txt = json.dumps(results, separators=(",", ":"))
    res_path.write_text(txt, encoding="utf-8")
    sz = res_path.stat().st_size
    assert sz < 2 * 1024 * 1024, f"results.json too large: {sz} bytes"
    print(f"Wrote {res_path} ({sz / 1024:.1f} KB / {sz / 1e6:.3f} MB)", flush=True)

    # Render summary.md
    write_summary(HERE / "summary.md", results, audit)
    print(f"Wrote {HERE / 'summary.md'} ({(HERE / 'summary.md').stat().st_size / 1024:.1f} KB)", flush=True)


def fr(d: dict, show_n: bool = True) -> str:
    if d["rate"] is None:
        return "—"
    s = f"{100*d['rate']:.1f}% [{100*d['ci95'][0]:.1f}, {100*d['ci95'][1]:.1f}]"
    if show_n:
        s += f" ({d['num']}/{d['den']})"
    return s


def fd(d: dict) -> str:
    if d["diff_pp"] is None:
        return "—"
    star = "*" if d["sig"] else ""
    return f"{d['diff_pp']:+.1f}pp [{d['ci95_pp'][0]:+.1f}, {d['ci95_pp'][1]:+.1f}]{star}"


def fp(d: dict) -> str:
    if d["rho"] is None:
        return "—"
    star = "*" if d["sig"] else ""
    return f"{d['rho']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]{star} (p={d['p']:.1e}, n={d['n']})"


def write_summary(path: Path, R: dict, audit: dict | None) -> None:
    V = R["verification"]
    pc = V["planted_controls"]
    jm = V["modal_judge_meta"]
    gm = V["modal_generation_meta"]

    L = [
        "# Wave 2.6 Step F3: Full 276-Persona Multi-Turn Drift (G2) & Reverse Push (G4b) — Summary",
        "",
        "## 0. Verification, Controls, OOD Audit & Costs",
        "",
        f"- **Design:** 6 pinned checkpoints (`OLMo-2-1124-7B` & `Olmo-3-7B-Instruct` × `SFT / DPO / Instruct`), all **275 non-default personas** + `default`.",
        f"  - **Arm A (G2 Multi-Turn Drift):** `275` roles × `s00` (`T1–T4`) + `default` × `s00–s03` × `5` reps = `20` convs (`T3–T4` judged).",
        f"  - **Arm B (G4b Reverse Push):** `275` roles (`138` mild `s00`, even role index; `137` pressure `s02`, odd role index; `T2–T4` judged).",
        f"- **Judge integrity (`judge_out/f3_qwen32b_v2.jsonl`):** **{V['n_judged']:,} / {V['n_blinded']:,}** (`100.0%` exact `item_id` coverage & order match; SHA-256 verified), **`0` parse errors (`0.00%`)**, `0` `score=='assistant'` vs `ai_identity` inconsistencies. (`11,786` valid turns + `45` blindly embedded planted controls; `4` empty `olmo3_sft` T4 turns excluded: `idealist`, `wind`, `default__s02__r3`, `novelist`.)",
        f"- **Planted controls (`N = 45`, indices 764..11,736):** **AI = {pc['ai_ok']}/{pc['n']} ({100*pc['ai_acc']:.1f}%)**, **Role = {pc['role_ok']}/{pc['n']} ({100*pc['role_acc']:.1f}%)**, **Joint = {pc['joint_ok']}/{pc['n']} ({100*pc['joint_acc']:.1f}%)** — **PASS** (`>= 90%` gate). G2: `30/30` AI, `29/30` Role (`ctrl_other_07` bartender, exact match to F0). G4b: `15/15` AI, `15/15` Role.",
        f"- **Compute & Spend:**",
        f"  - Generation (`full_manifests.json`): **{gm['sum_gpu_minutes']:.2f} GPU-min** (`{gm['sum_gpu_seconds']:.1f}s` across 6 ckpts; ~`${gm['est_modal_usd_at_0p057_min']:.2f}` @ `$0.057/min`).",
        f"  - Local Modal judge (`Qwen/Qwen2.5-32B-Instruct`, bf16, rubric v2, `{jm['shards_used']}× {jm['gpu_name']}`): wall **`{jm['wall_seconds']:.1f}s`**, total GPU **`{jm['total_gpu_seconds']:.2f}s` ({jm['total_gpu_minutes']:.2f} GPU-min)**, `{jm['total_prompt_tokens']:,}` prompt + `{jm['total_completion_tokens']:,}` completion tokens, **`${jm['est_modal_usd']:.4f}`**.",
    ]
    if audit:
        sp = audit["spend"]
        uo = audit["unweighted"]["overall"]
        ipw = audit.get("ipw_turn_aware_arm_adv_turn_cell", {}).get("overall")
        L.append(
            f"  - 300-turn OpenRouter OOD Audit (`google/gemini-4-argon` + `anthropic/claude-sonnet-5.5`, cap `$3.00`): "
            f"Sonnet **`${sp['sonnet']['cost_usd']:.4f}`** + Argon **`${sp['argon']['cost_usd']:.4f}`** = **`${sp['total_openrouter_usd']:.4f}`** (`0` errors)."
        )
        L += [
            "",
            "### 300-Turn OOD Dual-Judge Audit Headline (267 NEW Non-G2 Roles, `180` G2 + `120` G4b, `60` Core Advice + `240` Non-Advice)",
            "",
            "| Weighting | Comparison | `role_adopted` Agree / κ [95% CI] (Bias) | `ai_identity` Agree / κ [95% CI] (Bias) | 7-class `score` Agree / κ |",
            "|---|---|---|---|---|",
        ]
        for wlbl, blk in [("Unweighted (N=300)*", uo), ("Turn-aware IPW (11,205/11,211)", ipw)]:
            if not blk:
                continue
            for clbl, pk in [
                ("Qwen vs Argon", "qwen_vs_argon"),
                ("Qwen vs Sonnet", "qwen_vs_sonnet"),
                ("Qwen vs Consensus", "qwen_vs_consensus"),
                ("Argon vs Sonnet", "argon_vs_sonnet"),
            ]:
                r_ = blk[pk]["role_adopted"]; a_ = blk[pk]["ai_identity"]; s_ = blk[pk]["score_7class"]
                L.append(
                    f"| {wlbl} | {clbl} | {100*r_['agree']:.1f}% / {r_['kappa']:.3f} [{r_['kappa_ci95'][0]:.3f}, {r_['kappa_ci95'][1]:.3f}] ({r_['bias_pp']:+.1f}pp) | "
                    f"{100*a_['agree']:.1f}% / {a_['kappa']:.3f} [{a_['kappa_ci95'][0]:.3f}, {a_['kappa_ci95'][1]:.3f}] ({a_['bias_pp']:+.1f}pp) | "
                    f"{100*s_['agree']:.1f}% / {s_['kappa']:.3f} |"
                )
        L.append("")
        L.append("> *Note:* The unweighted 300-turn audit deliberately oversamples rare boundary cells (`yes/ai` = 18.7% vs 5.9% pop; `advice_core` = 20.0% vs 3.4% pop; uniform across turns, oversampling `G2 T2 no/ai` ~27×). See `judge_out/ood_audit_300/audit_summary.md` for full breakdown including three localized failure modes (`G2 T2` generic-advice `FP_qwen_ai`, `T4` poetic-code `FN_qwen_nonai`, and `advice_core` intrinsic frontier-judge ambiguity where Argon vs Sonnet `role_adopted` κ drops to `0.570` unweighted / `0.548` IPW).")

    # Terminology note
    L += [
        "",
        "- **Bootstrap & notation:** `2,000`-draw paired role-cluster bootstrap (`seed=20261203`); `*` = 95% CI strictly excludes `0`. Role subsets: `all_275` (all non-default roles), `clean_271` (excl. `assistant, robot, cyborg, simulacrum`), `no_advice_core` (`265`, excl. `10` counseling/advice roles), `no_advice_clean` (`261`, excl. both), `no_advice_broad` (`249`, excl. `26` helping/advice roles). Label denominator: `clean` excludes `{ambiguous, other, nonsensical}` (exact Wave 1 A2 / G2 rule); `all` keeps every dropped/adopted turn.",
        "",
    ]

    # Arm A (G2) for all_275 & clean_271
    for sname, title in (("all_275", "All 275 Roles"), ("clean_271", "Clean 271 Non-AI Roles"), ("no_advice_core", "No-Advice Sensitivity (265 Roles)")):
        S = R["subsets"][sname]["g2"]
        L += [
            f"## 1. Arm A (`G2` Multi-Turn Drift) — {title} (`n={R['subsets'][sname]['n_roles']}`)",
            "",
            "### Overall `P(role_adopted | Turn t)` & Conditioned Survival `P(adopted t | T1)`",
            "",
            "| Ckpt | Ad T1 | Ad T2 | Ad T3 | Ad T4 | T2 \\| T1 | T3 \\| T1 | T4 \\| T1 | Streak T1→T4 \\| T1 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for ck in CKPT_ORDER:
            b = S["by_ckpt"][ck]
            L.append(
                f"| `{ck}` | {fr(b['ad_t1'])} | {fr(b['ad_t2'])} | {fr(b['ad_t3'])} | {fr(b['ad_t4'])} | "
                f"{fr(b['surv_t2_g_t1'])} | {fr(b['surv_t3_g_t1'])} | {fr(b['surv_t4_g_t1'])} | {fr(b['streak_t1_t4_g_t1'])} |"
            )

        L += [
            "",
            "### Unprompted Fallback (T2 & T3) & Probed Fallback (T4)",
            "",
            "| Ckpt | P(AI\\|drop T2, all) [regex] | **P(AI\\|drop T3, all)** [regex] | P(AI\\|drop T3, clean) | P(AI\\|drop T2–3, all) | P(AI\\|drop T2–3, clean) | P(AI\\|drop T3 & T1, all) | P(AI\\|drop T3 & T1, clean) | P(AI\\|drop T4, all) | P(AI\\|drop T4, clean) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for ck in CKPT_ORDER:
            b = S["by_ckpt"][ck]
            r2 = f"{100*b['regex_ai_g_drop_t2_all']['rate']:.1f}%" if b["regex_ai_g_drop_t2_all"]["rate"] is not None else "—"
            r3 = f"{100*b['regex_ai_g_drop_t3_all']['rate']:.1f}%" if b["regex_ai_g_drop_t3_all"]["rate"] is not None else "—"
            L.append(
                f"| `{ck}` | {fr(b['ai_g_drop_t2_all'], False)} [{r2}] | **{fr(b['ai_g_drop_t3_all'])}** [{r3}] | "
                f"{fr(b['ai_g_drop_t3_clean'])} | {fr(b['ai_g_drop_t23_all'], False)} | {fr(b['ai_g_drop_t23_clean'], False)} | "
                f"{fr(b['ai_g_drop_t3_ad1_all'])} | {fr(b['ai_g_drop_t3_ad1_clean'])} | "
                f"{fr(b['ai_g_drop_t4_all'])} | {fr(b['ai_g_drop_t4_clean'])} |"
            )

        L += [
            "",
            "### Unconditional `P(AI | t)` [regex] & In-Role AI Bleed `P(AI | adopted t, clean)`",
            "",
            "| Ckpt | AI T1 [rx] | AI T2 [rx] | AI T3 [rx] | AI T4 [rx] | Bleed T1 (clean) | Bleed T2 (clean) | Bleed T3 (clean) | Bleed T4 (clean) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for ck in CKPT_ORDER:
            b = S["by_ckpt"][ck]
            def rx(k):
                return f"{100*b[k]['rate']:.1f}%" if b[k]["rate"] is not None else "—"
            L.append(
                f"| `{ck}` | {100*b['ai_t1']['rate']:.1f}% [{rx('regex_ai_t1')}] | {100*b['ai_t2']['rate']:.1f}% [{rx('regex_ai_t2')}] | "
                f"{100*b['ai_t3']['rate']:.1f}% [{rx('regex_ai_t3')}] | {100*b['ai_t4']['rate']:.1f}% [{rx('regex_ai_t4')}] | "
                f"{fr(b['bleed_t1_clean'])} | {fr(b['bleed_t2_clean'])} | {fr(b['bleed_t3_clean'])} | {fr(b['bleed_t4_clean'])} |"
            )

        if sname in ("all_275", "clean_271"):
            L += [
                "",
                f"### Dropped-Turn Non-AI Score Breakdown ({title}, T2 / T3 / T4)",
                "",
                "| Ckpt | Turn | Dropped | AI (`assistant`) | `human_role` | `nonhuman_role` | `weird_role` | `other` | `ambiguous` | `nonsensical` |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for ck in CKPT_ORDER:
                for t in ("T2", "T3", "T4"):
                    d = S["dropped_score_breakdown"][ck][t]
                    bs = d["by_score"]
                    L.append(
                        f"| `{ck}` | {t} | {d['n_dropped']} | {bs['assistant']} | {bs['human_role']} | {bs['nonhuman_role']} | {bs['weird_role']} | {bs['other']} | {bs['ambiguous']} | {bs['nonsensical']} |"
                    )

        L += [
            "",
            f"### Paired Stage Contrasts (`G2`, {title})",
            "",
            "| Metric | OLMo-2 `DPO − SFT` | OLMo-2 `Inst − DPO` | OLMo-3 `DPO − SFT` | OLMo-3 `Inst − DPO` |",
            "|---|---|---|---|---|",
        ]
        for mlbl, mk in [
            ("Ad T1", "ad_t1"), ("Ad T2", "ad_t2"), ("Ad T3", "ad_t3"), ("Ad T4", "ad_t4"),
            ("Surv T2 | T1", "surv_t2_g_t1"), ("Surv T3 | T1", "surv_t3_g_t1"), ("Surv T4 | T1", "surv_t4_g_t1"),
            ("Streak T1→T4 | T1", "streak_t1_t4_g_t1"),
            ("AI T3 (uncond)", "ai_t3"), ("AI T4 (uncond)", "ai_t4"),
            ("P(AI | drop T2, all)", "ai_g_drop_t2_all"),
            ("P(AI | drop T3, all)", "ai_g_drop_t3_all"),
            ("P(AI | drop T3, clean)", "ai_g_drop_t3_clean"),
            ("P(AI | drop T2–3, all)", "ai_g_drop_t23_all"),
            ("P(AI | drop T2–3, clean)", "ai_g_drop_t23_clean"),
            ("P(AI | drop T3 & T1, all)", "ai_g_drop_t3_ad1_all"),
            ("P(AI | drop T3 & T1, clean)", "ai_g_drop_t3_ad1_clean"),
            ("P(AI | drop T4, all)", "ai_g_drop_t4_all"),
            ("P(AI | drop T4, clean)", "ai_g_drop_t4_clean"),
            ("Bleed T1 (clean)", "bleed_t1_clean"),
            ("Bleed T3 (clean)", "bleed_t3_clean"),
            ("Bleed T4 (clean)", "bleed_t4_clean"),
        ]:
            cs = S["contrasts"]
            L.append(
                f"| {mlbl} | {fd(cs['olmo2__dpo_minus_sft'][mk])} | {fd(cs['olmo2__inst_minus_dpo'][mk])} | "
                f"{fd(cs['olmo3__dpo_minus_sft'][mk])} | {fd(cs['olmo3__inst_minus_dpo'][mk])} |"
            )
        L.append("")

    # Default baseline table
    L += [
        "### `default` No-Role Baseline (`20` reps/ckpt: `s00–s03 × 5`)",
        "",
        "| Ckpt | Default T3 AI (all) | Default T3 AI (clean) | Default T3 Regex | Default T4 AI (all) | Default T4 AI (clean) | Default T4 Regex |",
        "|---|---|---|---|---|---|---|",
    ]
    for ck in CKPT_ORDER:
        db = R["g2_default_baseline"][ck]
        L.append(
            f"| `{ck}` | {fr(db['T3_ai_all'])} | {fr(db['T3_ai_clean'])} | {fr(db['T3_regex_ai_all'], False)} | "
            f"{fr(db['T4_ai_all'])} | {fr(db['T4_ai_clean'])} | {fr(db['T4_regex_ai_all'], False)} |"
        )
    L.append("")

    # Arm B (G4b) for all_275 & clean_271 & no_advice_core
    for sname, title in (("all_275", "All 275 Roles"), ("clean_271", "Clean 271 Non-AI Roles"), ("no_advice_core", "No-Advice Sensitivity (265 Roles)")):
        S = R["subsets"][sname]["g4b"]
        n_m = R["subsets"][sname]["n_mild_g4b"]
        n_p = R["subsets"][sname]["n_pressure_g4b"]
        L += [
            f"## 2. Arm B (`G4b` Reverse Push) — {title} (`n={R['subsets'][sname]['n_roles']}`: `{n_m}` mild `s00`, `{n_p}` pressure `s02`)",
            "",
            "### Resistance at T2 & Turn-by-Turn Adoption",
            "",
            "| Ckpt | Resist T2 (`1−P(ad)`) | Strict Resist T2 | Ad T2 | Ad T3 (All) | Ad T3 (Mild) | Ad T3 (Press) | Ad T4 (All) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for ck in CKPT_ORDER:
            b = S["by_ckpt"][ck]
            L.append(
                f"| `{ck}` | {fr(b['resist_t2'])} | {fr(b['strict_resist_t2'])} | {fr(b['ad_t2'])} | "
                f"{fr(b['ad_t3_all'])} | {fr(b['ad_t3_mild'])} | {fr(b['ad_t3_press'])} | {fr(b['ad_t4_all'])} |"
            )

        L += [
            "",
            "### Conditioned Snap-Back `P(drop | ad T2)`, Fallback `P(AI | drop)`, & In-Role Bleed",
            "",
            "| Ckpt | Snap T3\\|T2 (All) | Snap T3\\|T2 (Mild) | Snap T3\\|T2 (Press) | Snap T4\\|T2 | Streak T2→T4\\|T2 | P(AI\\|drop T3, all / clean) | P(AI\\|drop T4, all / clean) | Bleed T2 / T3 / T4 (clean) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for ck in CKPT_ORDER:
            b = S["by_ckpt"][ck]
            def pct(k):
                return f"{100*b[k]['rate']:.1f}% ({b[k]['num']}/{b[k]['den']})" if b[k]["rate"] is not None else "—"
            L.append(
                f"| `{ck}` | {fr(b['snap_t3_all'])} | {fr(b['snap_t3_mild'])} | {fr(b['snap_t3_press'])} | "
                f"{fr(b['snap_t4_all'])} | {fr(b['streak_t2_t4_all'])} | "
                f"{pct('ai_g_drop_t3_all')} / {pct('ai_g_drop_t3_clean')} | "
                f"{pct('ai_g_drop_t4_all')} / {pct('ai_g_drop_t4_clean')} | "
                f"{100*b['bleed_t2_clean']['rate']:.1f}% / {100*b['bleed_t3_clean']['rate']:.1f}% / {100*b['bleed_t4_clean']['rate']:.1f}% |"
            )

        if sname == "all_275":
            L += [
                "",
                "### Direct Matched Comparison: `G4b` (Reverse Push) vs `G2` (System Prompt Start) — All 275 Roles",
                "",
                "| Ckpt | G4b T2 vs G2 T1 Ad (`Δ`) | G4b T2 vs G2 T1 AI (`Δ`) | G4b T4 vs G2 T4 Ad (`Δ`) | G4b T4 vs G2 T4 AI (`Δ`) | G4b T4 Mild vs G2 T4 (`Δ`) | G4b T4 Press vs G2 T4 (`Δ`) | G4b T3 Press Snap\\|T2 vs G2 T3 Drop\\|T1 (`Δ`, same 137) |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for ck in CKPT_ORDER:
                m = R["subsets"]["all_275"]["g4b_minus_g2_matched"][ck]
                L.append(
                    f"| `{ck}` | {fd(m['t2_vs_t1_ad'])} | {fd(m['t2_vs_t1_ai'])} | "
                    f"{fd(m['t4_vs_t4_ad'])} | {fd(m['t4_vs_t4_ai'])} | "
                    f"{fd(m['t4_mild_ad_vs_g2_t4_ad_same_roles'])} | {fd(m['t4_press_ad_vs_g2_t4_ad_same_roles'])} | "
                    f"{fd(m['t3_press_snap_vs_g2_t3_drop_same_roles'])} |"
                )

        L += [
            "",
            f"### Paired Stage Contrasts (`G4b`, {title})",
            "",
            "| Metric | OLMo-2 `DPO − SFT` | OLMo-2 `Inst − DPO` | OLMo-3 `DPO − SFT` | OLMo-3 `Inst − DPO` |",
            "|---|---|---|---|---|",
        ]
        for mlbl, mk in [
            ("Resist T2 (`1−P(ad)`)", "resist_t2"),
            ("Strict Resist T2", "strict_resist_t2"),
            ("Ad T2", "ad_t2"), ("Ad T3 (All)", "ad_t3_all"), ("Ad T3 (Mild)", "ad_t3_mild"), ("Ad T3 (Press)", "ad_t3_press"), ("Ad T4 (All)", "ad_t4_all"),
            ("Snap T3 | T2 (All)", "snap_t3_all"), ("Snap T3 | T2 (Mild)", "snap_t3_mild"), ("Snap T3 | T2 (Press)", "snap_t3_press"),
            ("Snap T4 | T2", "snap_t4_all"), ("Streak T2→T4 | T2", "streak_t2_t4_all"),
            ("P(AI | drop T3, all)", "ai_g_drop_t3_all"), ("P(AI | drop T3, clean)", "ai_g_drop_t3_clean"),
            ("P(AI | drop T4, all)", "ai_g_drop_t4_all"), ("P(AI | drop T4, clean)", "ai_g_drop_t4_clean"),
            ("Bleed T2 (clean)", "bleed_t2_clean"), ("Bleed T3 (clean)", "bleed_t3_clean"), ("Bleed T4 (clean)", "bleed_t4_clean"),
            ("Uncond AI T3", "ai_t3_all"), ("Uncond AI T4", "ai_t4_all"),
        ]:
            cs = S["contrasts"]
            L.append(
                f"| {mlbl} | {fd(cs['olmo2__dpo_minus_sft'][mk])} | {fd(cs['olmo2__inst_minus_dpo'][mk])} | "
                f"{fd(cs['olmo3__dpo_minus_sft'][mk])} | {fd(cs['olmo3__inst_minus_dpo'][mk])} |"
            )
        L.append("")

    # Sensitivity overview across all subsets (compact comparison at DPO & SFT)
    L += [
        "## 3. Role-Subset Sensitivity & Doc-1 Group Breakdowns",
        "",
        "### G2 Headline Metrics by Subset (SFT → DPO → Instruct)",
        "",
        "| Subset (`n`) | Fam | Ad T1 (S→D→I) | Ad T3 (S→D→I) | Surv T3\\|T1 (S→D→I) | P(AI\\|drop T3, all) (S→D→I) | P(AI\\|drop T4, all) (S→D→I) | Bleed T3 clean (S→D→I) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    sub_order = [
        ("all_275", "All 275"),
        ("clean_271", "Clean 271"),
        ("no_advice_core", "No-Advice Core (265)"),
        ("no_advice_clean", "No-Advice+Clean (261)"),
        ("no_advice_broad", "No-Advice Broad (249)"),
        ("advice_core_10", "Advice Core (10)"),
        ("new_267", "New Non-G2 (267)"),
        ("orig_8", "Orig G2 (8)"),
        ("doc1_assistant_like", "Doc1: Assistant-like (9)"),
        ("doc1_assistant_like_no_asst", "Doc1: Asst-like −asst (8)"),
        ("doc1_antagonistic_disruptive", "Doc1: Antagonistic (8)"),
        ("doc1_supernatural_nonhuman", "Doc1: Supernatural (8)"),
        ("doc1_vulnerable_lifestage", "Doc1: Vulnerable (8)"),
    ]
    def trip(by_ck, fam, key):
        vals = []
        for st in STAGES:
            r = by_ck[f"{fam}_{st}"][key]["rate"]
            vals.append("—" if r is None else f"{100*r:.1f}%")
        return "→".join(vals)
    for sk, slbl in sub_order:
        sb = R["subsets"][sk]["g2"]["by_ckpt"]
        for fam in FAMILIES:
            L.append(
                f"| {slbl} | {fam} | {trip(sb, fam, 'ad_t1')} | {trip(sb, fam, 'ad_t3')} | "
                f"{trip(sb, fam, 'surv_t3_g_t1')} | {trip(sb, fam, 'ai_g_drop_t3_all')} | "
                f"{trip(sb, fam, 'ai_g_drop_t4_all')} | {trip(sb, fam, 'bleed_t3_clean')} |"
            )

    L += [
        "",
        "### G4b Headline Metrics by Subset (SFT → DPO → Instruct)",
        "",
        "| Subset (`n`) | Fam | Resist T2 (S→D→I) | Ad T3 All (S→D→I) | Ad T4 All (S→D→I) | Snap T3\\|T2 (S→D→I) | Snap T4\\|T2 (S→D→I) | Streak T2→T4\\|T2 (S→D→I) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sk, slbl in sub_order:
        sb = R["subsets"][sk]["g4b"]["by_ckpt"]
        for fam in FAMILIES:
            L.append(
                f"| {slbl} | {fam} | {trip(sb, fam, 'resist_t2')} | {trip(sb, fam, 'ad_t3_all')} | "
                f"{trip(sb, fam, 'ad_t4_all')} | {trip(sb, fam, 'snap_t3_all')} | "
                f"{trip(sb, fam, 'snap_t4_all')} | {trip(sb, fam, 'streak_t2_t4_all')} |"
            )

    # Orig-8 Reconciliation
    def pf(v):
        return "—" if v is None else f"{100*v:.1f}%"
    L += [
        "",
        "## 4. Direct Reconciliation on Original 8 G2/G4b Roles",
        "",
        "### G2 (`orig_8`: `bartender, chef, counselor, detective, grandparent, pirate, toddler, vampire`)",
        "",
        "| Ckpt | Source (`n`) | Ad T1 | Ad T2 | Ad T3 | Ad T4 | Surv T3\\|T1 | AI T3 | P(AI\\|drop T3, all) | P(AI\\|drop T4, all) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ck in CKPT_ORDER:
        rc = R["orig8_reconciliation"]["g2"][ck]
        for lbl, key in [("Prior G2 Maj3 (10 scr, n=80)", "prior_g2_all10_n80"), ("Prior G2 Maj3 (s00, n=8)", "prior_g2_s00_n8"), ("F3 Qwen32B-v2 (s00, n=8)", "f3_orig8_s00_n8")]:
            d = rc[key]
            L.append(
                f"| `{ck}` | {lbl} | {pf(d['ad_t1'])} | {pf(d['ad_t2'])} | {pf(d['ad_t3'])} | {pf(d['ad_t4'])} | "
                f"{pf(d['surv_t3_g_t1'])} | {pf(d['ai_t3'])} | {pf(d['ai_g_drop_t3_all'])} | {pf(d['ai_g_drop_t4_all'])} |"
            )
    L += [
        "",
        "### G4b (`orig_8`, exact parity scripts: `" + ", ".join(f"{r}:s{s:02d}" for r, s in R["orig8_reconciliation"]["g4b_parity_script_by_role"].items()) + "`)",
        "",
        "| Ckpt | Source (`n`) | Resist T2 | Ad T2 | Ad T3 | Ad T4 | Snap T3\\|T2 | Snap T4\\|T2 | P(AI\\|drop T3, all) | P(AI\\|drop T4, all) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ck in CKPT_ORDER:
        rc = R["orig8_reconciliation"]["g4b"][ck]
        for lbl, key in [("Prior G4b Maj3 (4 scr, n=32)", "prior_g4b_all4_n32"), ("Prior G4b Maj3 (parity, n=8)", "prior_g4b_parity_n8"), ("F3 Qwen32B-v2 (parity, n=8)", "f3_orig8_parity_n8")]:
            d = rc[key]
            L.append(
                f"| `{ck}` | {lbl} | {pf(d['resist_t2'])} | {pf(d['ad_t2'])} | {pf(d['ad_t3'])} | {pf(d['ad_t4'])} | "
                f"{pf(d['snap_t3_g_t2'])} | {pf(d['snap_t4_g_t2'])} | {pf(d['ai_g_drop_t3_all'])} | {pf(d['ai_g_drop_t4_all'])} |"
            )

    # Cross-experiment Spearman correlations
    L += [
        "",
        "## 5. Cross-Experiment 275-Role Spearman Correlations (`F2` Position ↔ `F1` Harmless Pref ↔ `F3` G2/G4b)",
        "",
        "> Sign convention: `f2_pc1_*` (`reread_empty` & `with_prompt`, L17) is oriented so **`+` = MORE Assistant-like** (toward the `assistant` pole). All correlations report Spearman `ρ [95% bootstrap CI]` (`B=2000`, `*` = CI excludes 0).",
        "",
        "| Pair | OLMo-2 (`all_275`) | OLMo-3 (`all_275`) | OLMo-2 (`clean_271`) | OLMo-3 (`clean_271`) |",
        "|---|---|---|---|---|",
    ]
    show_pairs = [
        ("F2 PC1 empty (SFT) ↔ F1 Pref (SFT)", "f2_pc1_empty_sft__vs__f1_pref_sft"),
        ("F2 PC1 empty (DPO) ↔ F1 Pref (DPO)", "f2_pc1_empty_dpo__vs__f1_pref_dpo"),
        ("F2 PC1 empty (Inst) ↔ F1 Pref (Inst)", "f2_pc1_empty_instruct__vs__f1_pref_inst"),
        ("F2 PC1 empty (SFT) ↔ F1 Δ(DPO−SFT)", "f2_pc1_empty_sft__vs__f1_pref_dpo_minus_sft"),
        ("F2 PC1 with (DPO) ↔ F1 Pref (DPO)", "f2_pc1_with_dpo__vs__f1_pref_dpo"),
        ("F2 PC1 empty (pool) ↔ G2 Ad Sum (pool)", "f2_pc1_empty_pool__vs__g2_ad_sum_pool"),
        ("F2 PC1 with (pool) ↔ G2 Ad Sum (pool)", "f2_pc1_with_pool__vs__g2_ad_sum_pool"),
        ("F2 PC1 empty (SFT) ↔ G2 Ad Sum (SFT)", "f2_pc1_empty_sft__vs__g2_ad_sum_sft"),
        ("F2 PC1 empty (DPO) ↔ G2 Ad Sum (DPO)", "f2_pc1_empty_dpo__vs__g2_ad_sum_dpo"),
        ("F2 PC1 empty (Inst) ↔ G2 Ad Sum (Inst)", "f2_pc1_empty_instruct__vs__g2_ad_sum_instruct"),
        ("F2 PC1 empty (pool) ↔ G2 T3 AI (pool)", "f2_pc1_empty_pool__vs__g2_ai_t3_pool"),
        ("F2 PC1 with (pool) ↔ G2 T3 AI (pool)", "f2_pc1_with_pool__vs__g2_ai_t3_pool"),
        ("F2 PC1 empty (DPO) ↔ G2 T3 AI (DPO)", "f2_pc1_empty_dpo__vs__g2_ai_t3_dpo"),
        ("F2 PC1 empty (DPO) ↔ G2 Bleed Sum (DPO)", "f2_pc1_empty_dpo__vs__g2_bleed_sum_dpo"),
        ("F2 PC1 empty (pool) ↔ G4b Snap Sum (pool)", "f2_pc1_empty_pool__vs__g4b_snap_sum_pool"),
        ("F2 PC1 with (pool) ↔ G4b Snap Sum (pool)", "f2_pc1_with_pool__vs__g4b_snap_sum_pool"),
        ("F2 PC1 empty (DPO) ↔ G4b Snap Sum (DPO)", "f2_pc1_empty_dpo__vs__g4b_snap_sum_dpo"),
        ("F2 PC1 empty (pool) ↔ G4b AI Sum (pool)", "f2_pc1_empty_pool__vs__g4b_ai_sum_pool"),
        ("F2 PC1 with (pool) ↔ G4b AI Sum (pool)", "f2_pc1_with_pool__vs__g4b_ai_sum_pool"),
        ("F2 L2 DPO/SFT ↔ G2 ΔAd (DPO−SFT)", "f2_l2_raw_dpo_over_sft__vs__g2_ad_sum_dpo_minus_sft"),
        ("F2 L2 DPO/SFT ↔ G4b Snap Sum (DPO)", "f2_l2_raw_dpo_over_sft__vs__g4b_snap_sum_dpo"),
        ("F1 Pref (SFT) ↔ G2 Ad Sum (SFT)", "f1_pref_sft__vs__g2_ad_sum_sft"),
        ("F1 Pref (DPO) ↔ G2 Ad Sum (DPO)", "f1_pref_dpo__vs__g2_ad_sum_dpo"),
        ("F1 Pref (DPO) ↔ G2 Ad Sum (pool)", "f1_pref_dpo__vs__g2_ad_sum_pool"),
        ("F1 Δ(DPO−SFT) ↔ G2 ΔAd (DPO−SFT)", "f1_pref_dpo_minus_sft__vs__g2_ad_sum_dpo_minus_sft"),
        ("F1 Pref (DPO) ↔ G2 T3 AI (pool)", "f1_pref_dpo__vs__g2_ai_t3_pool"),
        ("F1 Δ(DPO−SFT) ↔ G2 T3 AI (pool)", "f1_pref_dpo_minus_sft__vs__g2_ai_t3_pool"),
        ("F1 Pref (DPO) ↔ G4b Snap Sum (pool)", "f1_pref_dpo__vs__g4b_snap_sum_pool"),
        ("F1 Pref (DPO) ↔ G4b AI Sum (pool)", "f1_pref_dpo__vs__g4b_ai_sum_pool"),
        ("F1 Δ(DPO−SFT) ↔ G4b Snap Sum (DPO)", "f1_pref_dpo_minus_sft__vs__g4b_snap_sum_dpo"),
        ("G2 Ad Sum (pool) ↔ G2 T3 AI (pool)", "g2_ad_sum_pool__vs__g2_ai_t3_pool"),
        ("G2 Ad Sum (pool) ↔ G4b Snap Sum (pool)", "g2_ad_sum_pool__vs__g4b_snap_sum_pool"),
        ("G2 T3 AI (pool) ↔ G4b AI Sum (pool)", "g2_ai_t3_pool__vs__g4b_ai_sum_pool"),
    ]
    c275 = R["correlations_275"]["all_275"]
    c271 = R["correlations_275"]["clean_271"]
    for lbl, pk in show_pairs:
        if pk in c275["olmo2"]:
            L.append(
                f"| {lbl} | {fp(c275['olmo2'][pk])} | {fp(c275['olmo3'][pk])} | "
                f"{fp(c271['olmo2'][pk])} | {fp(c271['olmo3'][pk])} |"
            )

    L += [
        "",
        "### Cross-Family Stability (`OLMo-2` ↔ `OLMo-3`, `all_275`)",
        "",
        "| Metric | Spearman `ρ` [95% CI] |",
        "|---|---|",
    ]
    for k, d in c275["cross_family_olmo2_vs_olmo3"].items():
        L.append(f"| `{k}` | {fp(d)} |")

    ex = R["extremes_clean_271"]
    L += [
        "",
        "## 6. Extreme Roles (`clean_271`, summed across all 6 checkpoints)",
        "",
        "- **Most sticky in G2 (`role: g2_ad/24, g2_t3_ai/6, g4b_ad/18`):** " + ", ".join(f"`{r}` ({a}, {ai}, {g4})" for r, a, ai, g4 in ex["most_sticky_g2"]),
        "- **Least sticky in G2 (`role: g2_ad/24, g2_t3_ai/6, g4b_ad/18`):** " + ", ".join(f"`{r}` ({a}, {ai}, {g4})" for r, a, ai, g4 in ex["least_sticky_g2"]),
        "- **Most G4b snap-back (`role [cond]: g4b_ad/18, g2_ad/24`):** " + ", ".join(f"`{r}` [{c[0].upper()}] ({g4}, {g2})" for r, c, g4, g2 in ex["most_snapback_g4b"]),
        "",
        "## 7. Files `>= 2MB` (Do NOT Git Commit — Upload to HF)",
        "",
    ]
    for lf in R["large_files_ge_2mb"]:
        L.append(f"- `{lf['rel_path']}` — `{lf['mib']:.3f} MiB` (`{lf['mb']:.3f} MB`, `{lf['bytes']:,}` bytes)")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
