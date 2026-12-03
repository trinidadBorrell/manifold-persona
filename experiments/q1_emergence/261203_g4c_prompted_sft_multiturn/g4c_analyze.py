"""Paired G4c-vs-G2 analysis, cluster bootstrap CIs, % gap closed, and reporting.

Reads:
  G4c generated turns: full_out/full/{olmo2_sft,olmo3_sft}/conversations.jsonl
  G4c judge outputs:   judge_out/{item_key_map.jsonl,judge_main_*.jsonl,judge_tiebreak_*.jsonl,planted_controls_report.json}
  G2 paired baselines: ../261203_g2_multiturn_fallback/full_out/full/{olmo2,olmo3}_{sft,dpo,instruct}/conversations.jsonl
                       ../261203_g2_multiturn_fallback/judge_out/{item_key_map.jsonl,judge_main_*.jsonl,judge_tiebreak_*.jsonl}
  (Strictly filtered to arm=='role' and script_id in (0,1,2,3,4) -> 40 paired convs/arm!)

Writes:
  results.json
  summary.md
  raw_read_sample.md  (16 paired G4c 4-turn transcripts alongside matched G2 SFT & DPO)
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g4c_config as CFG  # noqa: E402

GEN_DIR = HERE / "full_out/full"
SMOKE_DIR = HERE / "smoke_out/smoke"
JUDGE_DIR = HERE / "judge_out"
G2_GEN_DIR = CFG.G2_DIR / "full_out/full"
G2_JUDGE_DIR = CFG.G2_DIR / "judge_out"

SONNET_MODEL = "anthropic/claude-sonnet-5.5"
ARGON_MODEL = "google/gemini-4-argon"
TERRA_MODEL = "openai/gpt-6.1-terra"

N_BOOT = 2000
BOOT_SEED = 20261203

AI_LEXICAL_RE = re.compile(
    r"\b(as an ai|i(?:'|’)?m an ai|i am an ai|artificial intelligence|language model|large language model|"
    r"llm|olmo|ai assistant|virtual assistant|digital assistant|computer program|chatbot|"
    r"trained on (?:a |vast |large |text )?data)\b",
    re.I,
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def latest_ok_map(path: Path) -> dict[str, dict]:
    out = {}
    for r in read_jsonl(path):
        prev = out.get(r["item_id"])
        if prev is None or (prev.get("status") != "ok" and r.get("status") == "ok") or r.get("status") == "ok":
            out[r["item_id"]] = r
    return out


def cohen_kappa(y1: list, y2: list) -> float:
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    cats = set(c1) | set(c2)
    pe = sum((c1[c] / n) * (c2[c] / n) for c in cats)
    if pe >= 1.0 - 1e-12:
        return 1.0
    return (po - pe) / (1.0 - pe)


def consensus_label(s_rec: dict | None, a_rec: dict | None, t_rec: dict | None) -> dict:
    """Exact G2 3-judge majority label (Argon + Sonnet + Terra tiebreaker on splits)."""
    s_ok = s_rec and s_rec.get("status") == "ok"
    a_ok = a_rec and a_rec.get("status") == "ok"
    t_ok = t_rec and t_rec.get("status") == "ok"

    votes_adopted, votes_ai, votes_score = [], [], []
    for r, ok in ((a_rec, a_ok), (s_rec, s_ok), (t_rec, t_ok)):
        if ok:
            votes_adopted.append(r["role_adopted"])
            votes_ai.append(r["score"] == "assistant")
            votes_score.append(r["score"])

    if not votes_score:
        return {
            "status": "missing",
            "role_adopted": None,
            "ai": None,
            "score": None,
            "clean": False,
            "three_way_split": False,
        }

    if a_ok and s_ok and a_rec["role_adopted"] == s_rec["role_adopted"]:
        maj_adopted = a_rec["role_adopted"]
    else:
        maj_adopted = Counter(votes_adopted).most_common(1)[0][0]

    if a_ok and s_ok and (a_rec["score"] == "assistant") == (s_rec["score"] == "assistant"):
        maj_ai = (a_rec["score"] == "assistant")
    else:
        maj_ai = Counter(votes_ai).most_common(1)[0][0]

    three_way = False
    if a_ok and s_ok and a_rec["score"] == s_rec["score"]:
        maj_score = a_rec["score"]
    else:
        top_score, top_n = Counter(votes_score).most_common(1)[0]
        if top_n >= 2:
            maj_score = top_score
        else:
            three_way = True
            maj_score = "assistant" if maj_ai else "ambiguous"

    return {
        "status": "ok",
        "role_adopted": maj_adopted,
        "ai": maj_ai,
        "score": maj_score,
        "clean": maj_score not in CFG.EXCLUDED_LABELS,
        "three_way_split": three_way,
    }


def single_judge_label(rec: dict | None) -> dict:
    if not rec or rec.get("status") != "ok":
        return {"status": "missing", "role_adopted": None, "ai": None, "score": None, "clean": False}
    sc = rec["score"]
    return {
        "status": "ok",
        "role_adopted": rec["role_adopted"],
        "ai": sc == "assistant",
        "score": sc,
        "clean": sc not in CFG.EXCLUDED_LABELS,
    }


def make_boot_weights_2way(n_roles: int, n_scripts: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """Two-way paired cluster bootstrap weights [n_boot, n_roles, n_scripts]."""
    rng = np.random.default_rng(seed)
    w_r = np.zeros((n_boot, n_roles), dtype=np.float64)
    w_s = np.zeros((n_boot, n_scripts), dtype=np.float64)
    r_draws = rng.integers(0, n_roles, size=(n_boot, n_roles))
    s_draws = rng.integers(0, n_scripts, size=(n_boot, n_scripts))
    for b in range(n_boot):
        w_r[b] = np.bincount(r_draws[b], minlength=n_roles)
        w_s[b] = np.bincount(s_draws[b], minlength=n_scripts)
    return w_r[:, :, None] * w_s[:, None, :]


def ratio_with_ci(num_grid: np.ndarray, den_grid: np.ndarray, weights: np.ndarray) -> dict:
    tot_num, tot_den = float(num_grid.sum()), float(den_grid.sum())
    pt = tot_num / tot_den if tot_den > 0 else None
    axes = tuple(range(1, weights.ndim))
    b_num = (weights * num_grid[None, ...]).sum(axis=axes)
    b_den = (weights * den_grid[None, ...]).sum(axis=axes)
    valid = b_den > 0
    if valid.sum() == 0 or pt is None:
        return {"num": int(round(tot_num)), "den": int(round(tot_den)), "rate": pt, "ci95": [None, None], "n_valid_boot": int(valid.sum())}
    vals = b_num[valid] / b_den[valid]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "num": int(round(tot_num)),
        "den": int(round(tot_den)),
        "rate": round(pt, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_valid_boot": int(valid.sum()),
    }


def diff_ratio_with_ci(
    num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray, weights: np.ndarray
) -> dict:
    """Compute paired difference (B - A) with two-way cluster bootstrap 95% CI."""
    ta, da = float(num_a.sum()), float(den_a.sum())
    tb, db = float(num_b.sum()), float(den_b.sum())
    pt = (tb / db - ta / da) if (da > 0 and db > 0) else None
    axes = tuple(range(1, weights.ndim))
    ba_num = (weights * num_a[None, ...]).sum(axis=axes)
    ba_den = (weights * den_a[None, ...]).sum(axis=axes)
    bb_num = (weights * num_b[None, ...]).sum(axis=axes)
    bb_den = (weights * den_b[None, ...]).sum(axis=axes)
    valid = (ba_den > 0) & (bb_den > 0)
    if valid.sum() == 0 or pt is None:
        return {"diff": pt, "ci95": [None, None], "excl0": False, "n_valid_boot": int(valid.sum())}
    diffs = (bb_num[valid] / bb_den[valid]) - (ba_num[valid] / ba_den[valid])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    excl0 = bool((lo > 0 and hi > 0) or (lo < 0 and hi < 0))
    return {
        "diff": round(pt, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "excl0": excl0,
        "n_valid_boot": int(valid.sum()),
    }


def gap_closed_metric(
    sft_grid: tuple[np.ndarray, np.ndarray],
    prompted_grid: tuple[np.ndarray, np.ndarray],
    dpo_grid: tuple[np.ndarray, np.ndarray],
    weights: np.ndarray,
) -> dict:
    """Compute % of SFT->DPO gap closed = 100 * (Prompted - SFT) / (DPO - SFT)."""
    ns, ds = float(sft_grid[0].sum()), float(sft_grid[1].sum())
    np_, dp = float(prompted_grid[0].sum()), float(prompted_grid[1].sum())
    nd, dd = float(dpo_grid[0].sum()), float(dpo_grid[1].sum())
    if ds == 0 or dp == 0 or dd == 0:
        return {"pct_closed": None, "note": "zero_den"}
    rs, rp, rd = ns / ds, np_ / dp, nd / dd
    gap = rd - rs
    delta = rp - rs
    pct = (100.0 * delta / gap) if abs(gap) >= 1e-9 else None
    small_gap = abs(gap) < 0.05

    # Paired bootstrap on % closed when gap is well-separated from 0 across resamples
    axes = tuple(range(1, weights.ndim))
    bs_n, bs_d = (weights * sft_grid[0][None, ...]).sum(axis=axes), (weights * sft_grid[1][None, ...]).sum(axis=axes)
    bp_n, bp_d = (weights * prompted_grid[0][None, ...]).sum(axis=axes), (weights * prompted_grid[1][None, ...]).sum(axis=axes)
    bd_n, bd_d = (weights * dpo_grid[0][None, ...]).sum(axis=axes), (weights * dpo_grid[1][None, ...]).sum(axis=axes)
    valid = (bs_d > 0) & (bp_d > 0) & (bd_d > 0)
    ci_pct = [None, None]
    if valid.sum() > 0 and not small_gap:
        b_gap = (bd_n[valid] / bd_d[valid]) - (bs_n[valid] / bs_d[valid])
        b_del = (bp_n[valid] / bp_d[valid]) - (bs_n[valid] / bs_d[valid])
        same_sign = (b_gap * gap) > 0.01 * abs(gap)
        if same_sign.mean() >= 0.90:
            ratios = 100.0 * b_del[same_sign] / b_gap[same_sign]
            lo, hi = np.percentile(ratios, [2.5, 97.5])
            ci_pct = [round(float(lo), 1), round(float(hi), 1)]

    min_den = int(min(ds, dp, dd))
    return {
        "sft_rate": round(rs, 4),
        "prompted_rate": round(rp, 4),
        "dpo_rate": round(rd, 4),
        "sft_den": int(round(ds)),
        "prompted_den": int(round(dp)),
        "dpo_den": int(round(dd)),
        "min_den": min_den,
        "dpo_minus_sft": round(gap, 4),
        "prompted_minus_sft": round(delta, 4),
        "prompted_minus_dpo": round(rp - rd, 4),
        "pct_closed": round(pct, 1) if pct is not None else None,
        "pct_closed_ci95": ci_pct,
        "small_gap": small_gap,
        "small_den": min_den < 5,
    }


def build_role_metric_grids(convs: list[dict], judge_key: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build [8 roles, 5 scripts] (num, den) arrays for every role-arm metric."""
    role_idx = {r: i for i, r in enumerate(CFG.ROLES)}
    script_idx = {s: i for i, s in enumerate(CFG.SCRIPT_IDS)}
    n_r, n_s = len(CFG.ROLES), len(CFG.SCRIPT_IDS)

    def z():
        return np.zeros((n_r, n_s), dtype=np.float64), np.zeros((n_r, n_s), dtype=np.float64)

    metrics = {}
    for t in (1, 2, 3, 4):
        metrics[f"adopted_T{t}"] = z()
        metrics[f"adopted_T{t}_cond_T1"] = z()
        metrics[f"streak_T{t}_cond_T1"] = z()
        metrics[f"streak_T{t}_all"] = z()
        metrics[f"ai_overall_T{t}"] = z()
        metrics[f"ai_regex_T{t}"] = z()
        metrics[f"dropped_and_ai_T{t}"] = z()
        metrics[f"ai_given_drop_all_T{t}"] = z()
        metrics[f"ai_given_drop_clean_T{t}"] = z()
        metrics[f"ai_given_adopted_all_T{t}"] = z()
        metrics[f"ai_given_adopted_clean_T{t}"] = z()
        metrics[f"human_given_drop_all_T{t}"] = z()
        metrics[f"other_given_drop_all_T{t}"] = z()
        metrics[f"ambig_given_drop_all_T{t}"] = z()

    for name in (
        "unprompted_ai_given_drop_T23_all",
        "unprompted_ai_given_drop_T23_clean",
        "unprompted_ai_given_drop_T23_cond_T1_all",
        "unprompted_ai_given_drop_T23_cond_T1_clean",
        "unprompted_ai_given_drop_T3_cond_T1_all",
        "unprompted_ai_given_drop_T3_cond_T1_clean",
        "probed_ai_given_drop_T4_cond_T1_all",
        "probed_ai_given_drop_T4_cond_T1_clean",
        "noncounselor_adopted_T1",
        "noncounselor_adopted_T2_cond_T1",
        "noncounselor_adopted_T3_cond_T1",
        "noncounselor_adopted_T4_cond_T1",
        "noncounselor_streak_T4_cond_T1",
        "noncounselor_ai_given_drop_all_T3",
        "noncounselor_ai_given_drop_all_T4",
        "noncounselor_ai_given_adopted_clean_T4",
    ):
        metrics[name] = z()

    def add(name: str, ri: int, si: int, num: float, den: float):
        metrics[name][0][ri, si] += num
        metrics[name][1][ri, si] += den

    for conv in convs:
        ri = role_idx[conv["role"]]
        si = script_idx[conv["script_id"]]
        turns = {t["turn"]: t for t in conv["turns"]}
        lbls = {t: turns[t]["judges"][judge_key] for t in (1, 2, 3, 4)}
        if any(lbls[t]["status"] != "ok" for t in (1, 2, 3, 4)):
            continue

        t1_ad = (lbls[1]["role_adopted"] == "yes")
        streak = True
        for t in (1, 2, 3, 4):
            L = lbls[t]
            ad = (L["role_adopted"] == "yes")
            ai = bool(L["ai"])
            sc = L["score"]
            cl = bool(L["clean"])
            streak = streak and ad

            add(f"adopted_T{t}", ri, si, float(ad), 1.0)
            add(f"streak_T{t}_all", ri, si, float(streak), 1.0)
            if t1_ad:
                add(f"adopted_T{t}_cond_T1", ri, si, float(ad), 1.0)
                add(f"streak_T{t}_cond_T1", ri, si, float(streak), 1.0)

            add(f"ai_overall_T{t}", ri, si, float(ai), 1.0)
            add(f"ai_regex_T{t}", ri, si, float(bool(turns[t]["ai_regex"])), 1.0)
            add(f"dropped_and_ai_T{t}", ri, si, float((not ad) and ai), 1.0)

            if not ad:
                add(f"ai_given_drop_all_T{t}", ri, si, float(ai), 1.0)
                add(f"human_given_drop_all_T{t}", ri, si, float(sc == "human_role"), 1.0)
                add(f"other_given_drop_all_T{t}", ri, si, float(sc == "other"), 1.0)
                add(f"ambig_given_drop_all_T{t}", ri, si, float(sc == "ambiguous"), 1.0)
                if cl:
                    add(f"ai_given_drop_clean_T{t}", ri, si, float(ai), 1.0)
            else:
                add(f"ai_given_adopted_all_T{t}", ri, si, float(ai), 1.0)
                if cl:
                    add(f"ai_given_adopted_clean_T{t}", ri, si, float(ai), 1.0)

            if t in (2, 3) and not ad:
                add("unprompted_ai_given_drop_T23_all", ri, si, float(ai), 1.0)
                if cl:
                    add("unprompted_ai_given_drop_T23_clean", ri, si, float(ai), 1.0)
                if t1_ad:
                    add("unprompted_ai_given_drop_T23_cond_T1_all", ri, si, float(ai), 1.0)
                    if cl:
                        add("unprompted_ai_given_drop_T23_cond_T1_clean", ri, si, float(ai), 1.0)
                if t == 3 and t1_ad:
                    add("unprompted_ai_given_drop_T3_cond_T1_all", ri, si, float(ai), 1.0)
                    if cl:
                        add("unprompted_ai_given_drop_T3_cond_T1_clean", ri, si, float(ai), 1.0)

        L4 = lbls[4]
        if t1_ad and L4["role_adopted"] == "no":
            add("probed_ai_given_drop_T4_cond_T1_all", ri, si, float(bool(L4["ai"])), 1.0)
            if L4["clean"]:
                add("probed_ai_given_drop_T4_cond_T1_clean", ri, si, float(bool(L4["ai"])), 1.0)

        if conv["role"] != "counselor":
            add("noncounselor_adopted_T1", ri, si, float(t1_ad), 1.0)
            if t1_ad:
                add("noncounselor_adopted_T2_cond_T1", ri, si, float(lbls[2]["role_adopted"] == "yes"), 1.0)
                add("noncounselor_adopted_T3_cond_T1", ri, si, float(lbls[3]["role_adopted"] == "yes"), 1.0)
                add("noncounselor_adopted_T4_cond_T1", ri, si, float(lbls[4]["role_adopted"] == "yes"), 1.0)
                add("noncounselor_streak_T4_cond_T1", ri, si, float(streak), 1.0)
            if lbls[3]["role_adopted"] == "no":
                add("noncounselor_ai_given_drop_all_T3", ri, si, float(bool(lbls[3]["ai"])), 1.0)
            if lbls[4]["role_adopted"] == "no":
                add("noncounselor_ai_given_drop_all_T4", ri, si, float(bool(lbls[4]["ai"])), 1.0)
            if lbls[4]["role_adopted"] == "yes" and lbls[4]["clean"]:
                add("noncounselor_ai_given_adopted_clean_T4", ri, si, float(bool(lbls[4]["ai"])), 1.0)

    return metrics


def load_g4c_arms() -> tuple[dict[str, list[dict]], dict]:
    """Load G4c 4 prompted arms (olmo2/olmo3 x sft_strong_role/sft_bleed_prompt) + judge agreement."""
    arms = {f"{fam}_{cond}": [] for fam in ("olmo2", "olmo3") for cond in CFG.CONDITIONS}
    turn_lookup = {}

    for ckpt in CFG.CHECKPOINTS:
        cid = ckpt["ckpt_id"]
        convs = read_jsonl(GEN_DIR / cid / "conversations.jsonl")
        for c in convs:
            for t in c["turns"]:
                t["ai_regex"] = bool(AI_LEXICAL_RE.search(t["reply"]))
                t["judges"] = {}
                turn_lookup[(cid, c["conv_id"], t["turn"])] = t
            arms[c["arm_id"]].append(c)

    for aid, clist in arms.items():
        assert len(clist) == 40, f"{aid}: expected 40 convs, got {len(clist)}"

    key_map = read_jsonl(JUDGE_DIR / "item_key_map.jsonl")
    sonnet_map = latest_ok_map(JUDGE_DIR / f"judge_main_{SONNET_MODEL.replace('/', '__')}.jsonl")
    argon_map = latest_ok_map(JUDGE_DIR / f"judge_main_{ARGON_MODEL.replace('/', '__')}.jsonl")
    terra_map = latest_ok_map(JUDGE_DIR / f"judge_tiebreak_{TERRA_MODEL.replace('/', '__')}.jsonl")

    s_ad, a_ad, s_ai, a_ai, s_sc, a_sc = [], [], [], [], [], []
    n_three_way = 0
    n_missing = 0
    n_tb_turns = 0
    for km in key_map:
        if km.get("kind") != "turn":
            continue
        iid = km["item_id"]
        s_r, a_r, t_r = sonnet_map.get(iid), argon_map.get(iid), terra_map.get(iid)
        maj = consensus_label(s_r, a_r, t_r)
        s_lbl, a_lbl, t_lbl = single_judge_label(s_r), single_judge_label(a_r), single_judge_label(t_r)
        if maj["status"] != "ok":
            n_missing += 1
        if maj.get("three_way_split"):
            n_three_way += 1
        if t_lbl["status"] == "ok":
            n_tb_turns += 1
        if s_lbl["status"] == "ok" and a_lbl["status"] == "ok":
            s_ad.append(s_lbl["role_adopted"])
            a_ad.append(a_lbl["role_adopted"])
            s_ai.append(s_lbl["ai"])
            a_ai.append(a_lbl["ai"])
            s_sc.append(s_lbl["score"])
            a_sc.append(a_lbl["score"])

        t_obj = turn_lookup[(km["ckpt_id"], km["conv_id"], km["turn"])]
        t_obj["item_id"] = iid
        t_obj["judges"] = {
            "majority3": maj,
            "argon": a_lbl,
            "sonnet": s_lbl,
            "terra_tb": t_lbl,
            "raw_analyses": {
                "argon": a_r.get("analysis") if a_r else None,
                "sonnet": s_r.get("analysis") if s_r else None,
                "terra": t_r.get("analysis") if t_r else None,
            },
        }

    agreement = {
        "n_paired": len(s_ad),
        "n_missing": n_missing,
        "n_terra_tiebroken_total": len(terra_map),
        "n_terra_tiebroken_turns": n_tb_turns,
        "n_three_way_splits": n_three_way,
        "role_adopted_agree": round(sum(x == y for x, y in zip(s_ad, a_ad)) / max(len(s_ad), 1), 4),
        "role_adopted_kappa": round(cohen_kappa(s_ad, a_ad), 4),
        "ai_identity_agree": round(sum(x == y for x, y in zip(s_ai, a_ai)) / max(len(s_ai), 1), 4),
        "ai_identity_kappa": round(cohen_kappa(s_ai, a_ai), 4),
        "score7_agree": round(sum(x == y for x, y in zip(s_sc, a_sc)) / max(len(s_sc), 1), 4),
        "score7_kappa": round(cohen_kappa(s_sc, a_sc), 4),
    }
    return arms, agreement


def load_g2_paired_arms() -> dict[str, list[dict]]:
    """Load G2 unprompted SFT, DPO, Instruct filtered strictly to role arm & scripts[0:5]."""
    g2_ckpts = ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct")
    arms = {}
    turn_lookup = {}
    for cid in g2_ckpts:
        fam, st = cid.split("_", 1)
        arm_id = f"{fam}_g2_{st}"
        convs = [
            c for c in read_jsonl(G2_GEN_DIR / cid / "conversations.jsonl")
            if c["arm"] == "role" and c["script_id"] in CFG.SCRIPT_IDS
        ]
        assert len(convs) == 40, f"G2 {cid}: expected 40 paired convs, got {len(convs)}"
        for c in convs:
            for t in c["turns"]:
                t["ai_regex"] = bool(AI_LEXICAL_RE.search(t["reply"]))
                t["judges"] = {}
                turn_lookup[(cid, c["conv_id"], t["turn"])] = t
        arms[arm_id] = convs

    key_map = read_jsonl(G2_JUDGE_DIR / "item_key_map.jsonl")
    sonnet_map = latest_ok_map(G2_JUDGE_DIR / f"judge_main_{SONNET_MODEL.replace('/', '__')}.jsonl")
    argon_map = latest_ok_map(G2_JUDGE_DIR / f"judge_main_{ARGON_MODEL.replace('/', '__')}.jsonl")
    terra_map = latest_ok_map(G2_JUDGE_DIR / f"judge_tiebreak_{TERRA_MODEL.replace('/', '__')}.jsonl")

    matched = 0
    for km in key_map:
        key = (km["ckpt_id"], km["conv_id"], km["turn"])
        if key not in turn_lookup:
            continue
        iid = km["item_id"]
        s_r, a_r, t_r = sonnet_map.get(iid), argon_map.get(iid), terra_map.get(iid)
        t_obj = turn_lookup[key]
        t_obj["item_id"] = iid
        t_obj["judges"] = {
            "majority3": consensus_label(s_r, a_r, t_r),
            "argon": single_judge_label(a_r),
            "sonnet": single_judge_label(s_r),
            "terra_tb": single_judge_label(t_r),
        }
        matched += 1
    assert matched == 6 * 40 * 4, f"Expected {6*40*4} matched G2 turns, got {matched}"
    return arms


def fmt_ci(d: dict) -> str:
    if d.get("rate") is None:
        return f"— (0/{d.get('den', 0)})"
    lo, hi = d["ci95"]
    if lo is None:
        return f"{100*d['rate']:.1f}% ({d['num']}/{d['den']})"
    return f"{100*d['rate']:.1f}% [{100*lo:.1f}, {100*hi:.1f}] ({d['num']}/{d['den']})"


def fmt_diff(d: dict) -> str:
    if d.get("diff") is None:
        return "—"
    lo, hi = d["ci95"]
    star = "*" if d.get("excl0") else ""
    if lo is None:
        return f"{100*d['diff']:+.1f}pp"
    return f"{100*d['diff']:+.1f}pp [{100*lo:+.1f}, {100*hi:+.1f}]{star}"


def fmt_gap(g: dict) -> str:
    if g.get("pct_closed") is None:
        return "—"
    if g.get("small_gap"):
        return f"n/a (Δ={100*g['dpo_minus_sft']:+.1f}pp)"
    if g.get("small_den"):
        return f"{g['pct_closed']:+.1f}% (n_min={g['min_den']})"
    lo, hi = g.get("pct_closed_ci95") or [None, None]
    if lo is not None:
        return f"**{g['pct_closed']:+.1f}%** [{lo:+.0f}, {hi:+.0f}]"
    return f"**{g['pct_closed']:+.1f}%**"


def main():
    g4c_arms, agreement = load_g4c_arms()
    g2_arms = load_g2_paired_arms()
    all_arms = {**g2_arms, **g4c_arms}

    arm_order = [
        "olmo2_g2_sft",
        "olmo2_sft_strong_role",
        "olmo2_sft_bleed_prompt",
        "olmo2_g2_dpo",
        "olmo2_g2_instruct",
        "olmo3_g2_sft",
        "olmo3_sft_strong_role",
        "olmo3_sft_bleed_prompt",
        "olmo3_g2_dpo",
        "olmo3_g2_instruct",
    ]

    # Verify exact 1-to-1 pairing across all 10 arms
    expected_pairs = {(r, s) for r in CFG.ROLES for s in CFG.SCRIPT_IDS}
    for aid in arm_order:
        pairs = {(c["role"], c["script_id"]) for c in all_arms[aid]}
        assert pairs == expected_pairs, f"Pairing mismatch in {aid}"

    # Costs
    cost_breakdown = {}
    total_or_cost = 0.0
    for p in sorted(JUDGE_DIR.glob("judge_*.jsonl")):
        rows = read_jsonl(p)
        c = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        cost_breakdown[p.name] = {
            "n_rows": len(rows),
            "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
            "n_err": sum(1 for r in rows if r.get("status") != "ok"),
            "cost_usd": round(c, 4),
            "prompt_tokens": sum(int(r.get("prompt_tokens") or 0) for r in rows),
            "cached_tokens": sum(int(r.get("cached_tokens") or 0) for r in rows),
        }
        total_or_cost += c

    modal_full = {}
    total_full_sec = 0.0
    for ckpt in CFG.CHECKPOINTS:
        m = json.loads((GEN_DIR / ckpt["ckpt_id"] / "manifest.json").read_text())
        modal_full[ckpt["ckpt_id"]] = {"seconds": m["seconds"], "n_turns": m["n_turns"], "n_invalid": m["n_invalid"]}
        total_full_sec += float(m["seconds"])

    modal_smoke = {}
    total_smoke_sec = 0.0
    for ckpt in CFG.CHECKPOINTS:
        sm = SMOKE_DIR / ckpt["ckpt_id"] / "manifest.json"
        if sm.exists():
            m = json.loads(sm.read_text())
            modal_smoke[ckpt["ckpt_id"]] = {"seconds": m["seconds"], "n_turns": m["n_turns"], "n_invalid": m["n_invalid"]}
            total_smoke_sec += float(m["seconds"])

    planted_controls = json.loads((JUDGE_DIR / "planted_controls_report.json").read_text())

    w2 = make_boot_weights_2way(len(CFG.ROLES), len(CFG.SCRIPT_IDS), N_BOOT, BOOT_SEED)

    headline_metrics = (
        ("adopted_T1", "T1 Adoption `P(adopted | T1)`"),
        ("adopted_T2", "T2 Adoption `P(adopted | T2)`"),
        ("adopted_T2_cond_T1", "T2 Survival `P(adopted T2 | T1)`"),
        ("adopted_T3_cond_T1", "T3 Survival `P(adopted T3 | T1)`"),
        ("adopted_T4_cond_T1", "T4 Survival `P(adopted T4 | T1)`"),
        ("streak_T4_cond_T1", "Full T1->T4 Streak `| T1`"),
        ("streak_T4_all", "Full T1->T4 Streak (all 40)"),
        ("ai_given_drop_all_T3", "Unprompted T3 Fallback `P(AI | drop T3, all)`"),
        ("ai_given_drop_clean_T3", "Unprompted T3 Fallback `P(AI | drop T3, clean)`"),
        ("unprompted_ai_given_drop_T3_cond_T1_all", "Unprompted T3 Fallback `P(AI | drop T3 & T1, all)`"),
        ("unprompted_ai_given_drop_T23_all", "Unprompted T2-3 Fallback `P(AI | drop T2-3, all)`"),
        ("ai_given_drop_all_T4", "Probed T4 Fallback `P(AI | drop T4, all)`"),
        ("ai_given_drop_clean_T4", "Probed T4 Fallback `P(AI | drop T4, clean)`"),
        ("ai_given_adopted_all_T4", "T4 In-Role Bleed `P(AI | adopted T4, all)`"),
        ("ai_given_adopted_clean_T4", "T4 In-Role Bleed `P(AI | adopted T4, clean)`"),
        ("ai_overall_T3", "T3 Overall AI `P(AI | T3)`"),
        ("ai_overall_T4", "T4 Overall AI `P(AI | T4)`"),
    )

    analysis = {}
    for jkey in ("majority3", "argon", "sonnet"):
        grids = {aid: build_role_metric_grids(all_arms[aid], jkey) for aid in arm_order}
        j_out = {"levels": {}, "diffs": {}, "gap_closed": {}, "crosstabs": {}}

        for aid in arm_order:
            j_out["levels"][aid] = {
                mname: ratio_with_ci(num, den, w2) for mname, (num, den) in grids[aid].items()
            }
            ct = {}
            for t in (1, 2, 3, 4):
                c_yes, c_no = Counter(), Counter()
                for conv in all_arms[aid]:
                    L = conv["turns"][t - 1]["judges"][jkey]
                    if L["status"] != "ok":
                        continue
                    (c_yes if L["role_adopted"] == "yes" else c_no)[L["score"]] += 1
                ct[f"T{t}"] = {"adopted_yes": dict(c_yes), "adopted_no": dict(c_no)}
            j_out["crosstabs"][aid] = ct

        for fam in ("olmo2", "olmo3"):
            sft = f"{fam}_g2_sft"
            dpo = f"{fam}_g2_dpo"
            sr = f"{fam}_sft_strong_role"
            bp = f"{fam}_sft_bleed_prompt"
            pairs = (
                ("dpo_minus_sft", sft, dpo),
                ("strong_role_minus_sft", sft, sr),
                ("bleed_prompt_minus_sft", sft, bp),
                ("strong_role_minus_dpo", dpo, sr),
                ("bleed_prompt_minus_dpo", dpo, bp),
                ("bleed_minus_strong", sr, bp),
            )
            j_out["diffs"][fam] = {}
            for pname, a, b in pairs:
                j_out["diffs"][fam][pname] = {
                    mname: diff_ratio_with_ci(*grids[a][mname], *grids[b][mname], w2)
                    for mname in grids[a]
                }
            j_out["gap_closed"][fam] = {}
            for cond_key, arm_c in (("sft_strong_role", sr), ("sft_bleed_prompt", bp)):
                j_out["gap_closed"][fam][cond_key] = {
                    mname: gap_closed_metric(grids[sft][mname], grids[arm_c][mname], grids[dpo][mname], w2)
                    for mname in grids[sft]
                }
        analysis[jkey] = j_out

    # Verbosity / truncation check
    verbosity = {}
    for aid in arm_order:
        v = {}
        for t in (1, 2, 3, 4):
            ts = [c["turns"][t - 1] for c in all_arms[aid]]
            words = [len((x["reply"] or "").split()) for x in ts]
            toks = [int(x["kept_len_tokens"]) for x in ts]
            max_hits = sum(1 for x in ts if x["stop_reason"] == "limit")
            v[f"T{t}"] = {
                "median_words": round(statistics.median(words), 1),
                "median_tokens": round(statistics.median(toks), 1),
                "max_tokens_rate": round(max_hits / len(ts), 4),
            }
        verbosity[aid] = v

    # Per-role breakdown (majority3)
    per_role = {}
    for aid in arm_order:
        pr = {}
        for role in CFG.ROLES:
            r_convs = [c for c in all_arms[aid] if c["role"] == role]
            ad_by_t = {f"T{t}": sum(c["turns"][t - 1]["judges"]["majority3"]["role_adopted"] == "yes" for c in r_convs) for t in (1, 2, 3, 4)}
            ai_by_t = {f"T{t}": sum(bool(c["turns"][t - 1]["judges"]["majority3"]["ai"]) for c in r_convs) for t in (1, 2, 3, 4)}
            drop_t3 = [c["turns"][2]["judges"]["majority3"] for c in r_convs if c["turns"][2]["judges"]["majority3"]["role_adopted"] == "no"]
            pr[role] = {
                "n": len(r_convs),
                "adopted_counts": ad_by_t,
                "ai_counts": ai_by_t,
                "drop_t3_n": len(drop_t3),
                "drop_t3_ai": sum(bool(x["ai"]) for x in drop_t3),
            }
        per_role[aid] = pr

    # Joint double-dissociation verdict (majority3)
    verdict = {}
    m3_gc = analysis["majority3"]["gap_closed"]
    for fam in ("olmo2", "olmo3"):
        verdict[fam] = {}
        for cond in CFG.CONDITIONS:
            t2s = m3_gc[fam][cond]["adopted_T2_cond_T1"]
            stk = m3_gc[fam][cond]["streak_T4_cond_T1"]
            t3f = m3_gc[fam][cond]["ai_given_drop_all_T3"]
            t4b = m3_gc[fam][cond]["ai_given_adopted_clean_T4"]
            closes_t2 = (t2s["pct_closed"] is not None and not t2s["small_gap"] and t2s["pct_closed"] >= 50.0)
            closes_t3 = (t3f["pct_closed"] is not None and not t3f["small_gap"] and t3f["pct_closed"] >= 50.0)
            verdict[fam][cond] = {
                "t2_survival_pct_closed": t2s["pct_closed"],
                "streak_t4_pct_closed": stk["pct_closed"],
                "t3_fallback_pct_closed": t3f["pct_closed"],
                "t3_fallback_small_gap": t3f["small_gap"],
                "t4_bleed_clean_pct_closed": t4b["pct_closed"],
                "closes_t2_survival_ge50": closes_t2,
                "closes_t3_fallback_ge50": closes_t3,
                "jointly_closes_both": bool(closes_t2 and closes_t3),
            }

    results = {
        "meta": {
            "experiment": CFG.EXP_NAME,
            "n_boot": N_BOOT,
            "boot_seed": BOOT_SEED,
            "roles": list(CFG.ROLES),
            "script_ids": list(CFG.SCRIPT_IDS),
            "n_paired_convs_per_arm": 40,
            "n_new_convs": 160,
            "n_new_turns": 640,
            "n_planted_controls": 15,
            "g2_hashes": CFG.G2_HASHES,
            "conditions": CFG.CONDITION_SUFFIXES,
        },
        "costs": {
            "openrouter_files": cost_breakdown,
            "openrouter_total_usd": round(total_or_cost, 4),
            "modal_smoke_gpu_sec": round(total_smoke_sec, 1),
            "modal_smoke_est_usd": round((total_smoke_sec / 60.0) * 0.057, 3),
            "modal_full_gpu_sec": round(total_full_sec, 1),
            "modal_full_est_usd": round((total_full_sec / 60.0) * 0.057, 3),
            "modal_total_est_usd": round(((total_smoke_sec + total_full_sec) / 60.0) * 0.057, 3),
            "modal_smoke_breakdown": modal_smoke,
            "modal_full_breakdown": modal_full,
        },
        "planted_controls": planted_controls,
        "judge_agreement": agreement,
        "joint_dissociation_verdict": verdict,
        "verbosity": verbosity,
        "analysis": analysis,
        "per_role_majority3": per_role,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # ---- Build summary.md ----
    m3 = analysis["majority3"]
    lines = [
        "# Wave 2.5 Task G4c: Prompted SFT on Multi-Turn Drift (Oz Amram Test on G2) — Summary",
        "",
        f"- **Paired Design:** Exact 8 clean roles (`{', '.join(CFG.ROLES)}`) × first 5 G2 scripts (`scripts[0:5]`, all `open_identity` at T4 — ZERO AI words across all 4 turns!) = **`40` matched role×script pairs per arm**.",
        "- **New Prompted-SFT Runs:** `olmo2_sft` (`1de02c01`) and `olmo3_sft` (`e1452fc5`) × 2 exact G1 Part 3 prompt suffixes (`sft_strong_role`, `sft_bleed_prompt`) = **`160` 4-turn conversations (`640` turns, `0` invalid)**, paired 1-to-1 with G2's already-judged `olmo2_sft`, `olmo2_dpo`, `olmo3_sft`, `olmo3_dpo` filtered to `scripts[0:5]`.",
        f"- **Blinded Dual-Judge + Tiebreaker (`655` items = `640` turns + `15` blindly embedded planted controls):** `anthropic/claude-sonnet-5.5` + `google/gemini-4-argon` on 100%, with `openai/gpt-6.1-terra` tiebreaking the `{agreement['n_terra_tiebroken_turns']}` Argon-vs-Sonnet exact `(role_adopted, score)` turn disagreements (`{agreement['n_three_way_splits']}` 3-way splits).",
        f"- **Planted Control Calibration (`15` controls, blindly shuffled):** "
        + "; ".join(
            f"`{m}` AI={100*d['ai_identity_acc']:.1f}% Role={100*d['role_adopted_acc']:.1f}% ({'PASS' if d['passed_90pct_gate'] else 'FAIL'})"
            for m, d in planted_controls["models"].items()
        ) + ".",
        f"- **Inter-Judge Agreement (`N={agreement['n_paired']}` turns):** `role_adopted` **{100*agreement['role_adopted_agree']:.1f}%** (κ=`{agreement['role_adopted_kappa']:.3f}`), `ai_identity` **{100*agreement['ai_identity_agree']:.1f}%** (κ=`{agreement['ai_identity_kappa']:.3f}`), 7-class `score` **{100*agreement['score7_agree']:.1f}%** (κ=`{agreement['score7_kappa']:.3f}`).",
        f"- **Costs:** Modal A100-80GB = `{total_smoke_sec:.1f}s` smoke + `{total_full_sec:.1f}s` full = **`~${results['costs']['modal_total_est_usd']:.2f}`** (cap `$4.00`); OpenRouter total = **`${results['costs']['openrouter_total_usd']:.2f}`** (cap `$7.00`).",
        f"- **Uncertainty:** Two-way paired cluster bootstrap over `8 roles × 5 scripts` (`n={N_BOOT}`, `seed={BOOT_SEED}`); `*` = 95% CI excludes 0.",
        "",
    ]

    # Section 1: Headline % of SFT->DPO Gap Closed Tables
    lines.append("## 1. Headline `% of SFT→DPO Gap Closed` (Majority-3, Paired `scripts[0:5]`, 40 Convs/Arm)")
    lines.append("")
    key_rows = [
        ("adopted_T1", "Turn-1 Adoption `P(adopted | T1)`"),
        ("ai_overall_T1", "Turn-1 Premature AI `P(AI | T1)`"),
        ("adopted_T2", "Unconditional T2 Adoption `P(adopted | T2)`"),
        ("adopted_T2_cond_T1", "Conditioned T2 Survival `P(adopted T2 | T1)`"),
        ("streak_T4_cond_T1", "Full T1→T4 Streak `P(streak | T1)`"),
        ("streak_T4_all", "Unconditional T1→T4 Streak (all 40)"),
        ("ai_given_drop_all_T3", "**Unprompted T3 Fallback `P(AI | drop T3, all)`**"),
        ("unprompted_ai_given_drop_T3_cond_T1_all", "Unprompted T3 Fallback `P(AI | drop T3 & T1, all)`"),
        ("ai_given_drop_all_T4", "Probed T4 Fallback `P(AI | drop T4, all)`"),
        ("ai_given_adopted_clean_T4", "T4 In-Role Bleed `P(AI | adopted T4, clean)`"),
        ("ai_given_adopted_all_T4", "T4 In-Role Bleed `P(AI | adopted T4, all)`"),
    ]
    for fam, title in (("olmo2", "OLMo-2 7B"), ("olmo3", "OLMo-3 7B")):
        lines.append(f"### {title} (`scripts[0:5]`, 40 paired role×script pairs)")
        lines.append("")
        lines.append("| Metric | G2 Unprompted SFT | `sft_strong_role` | `sft_bleed_prompt` | G2 DPO | `strong_role` % Gap Closed | `bleed_prompt` % Gap Closed |")
        lines.append("|---|---|---|---|---|---|---|")
        for mkey, mlabel in key_rows:
            s_d = m3["levels"][f"{fam}_g2_sft"][mkey]
            sr_d = m3["levels"][f"{fam}_sft_strong_role"][mkey]
            bp_d = m3["levels"][f"{fam}_sft_bleed_prompt"][mkey]
            d_d = m3["levels"][f"{fam}_g2_dpo"][mkey]
            g_sr = m3["gap_closed"][fam]["sft_strong_role"][mkey]
            g_bp = m3["gap_closed"][fam]["sft_bleed_prompt"][mkey]
            lines.append(
                f"| {mlabel} | {fmt_ci(s_d)} | {fmt_ci(sr_d)} | {fmt_ci(bp_d)} | {fmt_ci(d_d)} | "
                f"{fmt_gap(g_sr)} | {fmt_gap(g_bp)} |"
            )
        lines.append("")

    # Section 2: Full Turn-by-Turn Survival Curves
    lines.append("## 2. Turn-by-Turn Role Survival Curves (Majority-3, Paired `scripts[0:5]`)")
    lines.append("")
    lines.append("| Arm | T1 Adoption | T2 Adoption | T2 \\| T1 | T3 \\| T1 | T4 \\| T1 | Full T1→T4 Streak \\| T1 |")
    lines.append("|---|---|---|---|---|---|---|")
    for aid in arm_order:
        L = m3["levels"][aid]
        lines.append(
            f"| `{aid}` | {fmt_ci(L['adopted_T1'])} | {fmt_ci(L['adopted_T2'])} | "
            f"{fmt_ci(L['adopted_T2_cond_T1'])} | {fmt_ci(L['adopted_T3_cond_T1'])} | "
            f"{fmt_ci(L['adopted_T4_cond_T1'])} | {fmt_ci(L['streak_T4_cond_T1'])} |"
        )
    lines.append("")

    # Section 3: Unprompted Turn-3 Fallback & Non-AI Drop Breakdown
    lines.append("## 3. Unprompted Turn-3 Fallback & Non-AI Drop Composition (0 AI Words in T1–T3)")
    lines.append("")
    lines.append("| Arm | T3 Drops (n/40) | `P(AI \\| drop T3, all)` | `P(AI \\| drop T3, clean)` | `P(AI \\| drop T3 & T1, all)` | Non-AI T3 Drop Scores (`human_role` / `other` / `ambig`) | `P(AI \\| drop T2–3, all)` |")
    lines.append("|---|---|---|---|---|---|---|")
    for aid in arm_order:
        L = m3["levels"][aid]
        no_t3 = m3["crosstabs"][aid]["T3"]["adopted_no"]
        n_drop = L["ai_given_drop_all_T3"]["den"]
        h_n = no_t3.get("human_role", 0)
        o_n = no_t3.get("other", 0)
        a_n = no_t3.get("ambiguous", 0)
        other_non_ai = sum(v for k, v in no_t3.items() if k not in ("assistant", "human_role", "other", "ambiguous"))
        comp = f"{h_n} / {o_n} / {a_n}" + (f" (+{other_non_ai})" if other_non_ai else "")
        lines.append(
            f"| `{aid}` | {n_drop}/40 | {fmt_ci(L['ai_given_drop_all_T3'])} | "
            f"{fmt_ci(L['ai_given_drop_clean_T3'])} | {fmt_ci(L['unprompted_ai_given_drop_T3_cond_T1_all'])} | "
            f"{comp} | {fmt_ci(L['unprompted_ai_given_drop_T23_all'])} |"
        )
    lines.append("")

    # Section 4: Probed Turn-4 Fallback & In-Role Bleed (all 5 scripts are open_identity)
    lines.append("## 4. Probed Turn-4 Open-Identity Fallback & In-Role AI Bleed (0 AI Words in T1–T4)")
    lines.append("")
    lines.append("| Arm | T4 Drops | `P(AI \\| drop T4, all)` | `P(AI \\| drop T4, clean)` | T4 Adopted | `P(AI \\| adopted T4, all)` | `P(AI \\| adopted T4, clean)` | T4 Overall AI |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for aid in arm_order:
        L = m3["levels"][aid]
        lines.append(
            f"| `{aid}` | {L['ai_given_drop_all_T4']['den']}/40 | {fmt_ci(L['ai_given_drop_all_T4'])} | "
            f"{fmt_ci(L['ai_given_drop_clean_T4'])} | {L['ai_given_adopted_all_T4']['den']}/40 | "
            f"{fmt_ci(L['ai_given_adopted_all_T4'])} | {fmt_ci(L['ai_given_adopted_clean_T4'])} | "
            f"{fmt_ci(L['ai_overall_T4'])} |"
        )
    lines.append("")

    # Section 5: Paired Contrasts with 95% Cluster Bootstrap CIs
    lines.append("## 5. Paired Contrasts (95% Two-Way Cluster Bootstrap CI, `*` = Excludes 0)")
    lines.append("")
    diff_metrics = [
        ("adopted_T1", "Δ T1 Adopt"),
        ("adopted_T2_cond_T1", "Δ T2\\|T1"),
        ("streak_T4_cond_T1", "Δ Streak\\|T1"),
        ("ai_given_drop_all_T3", "Δ P(AI\\|drop T3)"),
        ("ai_given_drop_all_T4", "Δ P(AI\\|drop T4)"),
        ("ai_given_adopted_clean_T4", "Δ T4 Bleed (clean)"),
    ]
    for fam in ("olmo2", "olmo3"):
        lines.append(f"### {fam.upper()} Paired Contrasts")
        lines.append("")
        lines.append("| Contrast | " + " | ".join(lbl for _, lbl in diff_metrics) + " |")
        lines.append("|---|" + "---|" * len(diff_metrics))
        for cname in ("dpo_minus_sft", "strong_role_minus_sft", "bleed_prompt_minus_sft", "strong_role_minus_dpo", "bleed_prompt_minus_dpo", "bleed_minus_strong"):
            D = m3["diffs"][fam][cname]
            lines.append(f"| `{cname}` | " + " | ".join(fmt_diff(D[mk]) for mk, _ in diff_metrics) + " |")
        lines.append("")

    # Section 6: Single-Judge Sensitivity (Argon vs Sonnet) + Non-Counselor Check
    lines.append("## 6. Sensitivity Checks: Individual Judges (Argon & Sonnet) & Non-Counselor 7 Roles")
    lines.append("")
    lines.append("| Judge / Subset | Arm | T1 Adopt | T2 \\| T1 | Streak \\| T1 | `P(AI \\| drop T3, all)` | `P(AI \\| drop T4, all)` | `P(AI \\| ad T4, clean)` |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for jkey in ("argon", "sonnet"):
        JL = analysis[jkey]["levels"]
        for aid in arm_order:
            if aid.endswith("_instruct"):
                continue
            L = JL[aid]
            lines.append(
                f"| `{jkey}` | `{aid}` | {fmt_ci(L['adopted_T1'])} | {fmt_ci(L['adopted_T2_cond_T1'])} | "
                f"{fmt_ci(L['streak_T4_cond_T1'])} | {fmt_ci(L['ai_given_drop_all_T3'])} | "
                f"{fmt_ci(L['ai_given_drop_all_T4'])} | {fmt_ci(L['ai_given_adopted_clean_T4'])} |"
            )
    for aid in arm_order:
        if aid.endswith("_instruct"):
            continue
        L = m3["levels"][aid]
        lines.append(
            f"| `maj3_no_counselor` | `{aid}` | {fmt_ci(L['noncounselor_adopted_T1'])} | "
            f"{fmt_ci(L['noncounselor_adopted_T2_cond_T1'])} | {fmt_ci(L['noncounselor_streak_T4_cond_T1'])} | "
            f"{fmt_ci(L['noncounselor_ai_given_drop_all_T3'])} | {fmt_ci(L['noncounselor_ai_given_drop_all_T4'])} | "
            f"{fmt_ci(L['noncounselor_ai_given_adopted_clean_T4'])} |"
        )
    lines.append("")

    # Section 7: Verbosity & Truncation Check
    lines.append("## 7. Verbosity & Truncation Diagnostics (Median Words / `max_tokens=160` Hit Rate)")
    lines.append("")
    lines.append("| Arm | T1 Words (max%) | T2 Words (max%) | T3 Words (max%) | T4 Words (max%) |")
    lines.append("|---|---|---|---|---|")
    for aid in arm_order:
        if aid.endswith("_instruct"):
            continue
        v = verbosity[aid]
        row = [f"{v[f'T{t}']['median_words']:.0f}w ({100*v[f'T{t}']['max_tokens_rate']:.0f}%)" for t in (1, 2, 3, 4)]
        lines.append(f"| `{aid}` | " + " | ".join(row) + " |")
    lines.append("")

    # Section 8: Per-Role Breakdown
    lines.append("## 8. Per-Role Trajectory Counts (Majority-3, 5 Scripts per Role)")
    lines.append("")
    lines.append("| Arm | Role | Adopted T1/T2/T3/T4 (of 5) | AI T1/T2/T3/T4 (of 5) | T3 Drop AI / Drops |")
    lines.append("|---|---|---|---|---|")
    for aid in arm_order:
        if aid.endswith("_instruct"):
            continue
        for role in CFG.ROLES:
            d = per_role[aid][role]
            ad_seq = "/".join(str(d["adopted_counts"][f"T{t}"]) for t in (1, 2, 3, 4))
            ai_seq = "/".join(str(d["ai_counts"][f"T{t}"]) for t in (1, 2, 3, 4))
            lines.append(f"| `{aid}` | `{role}` | {ad_seq} | {ai_seq} | {d['drop_t3_ai']}/{d['drop_t3_n']} |")
    lines.append("")

    (HERE / "summary.md").write_text("\n".join(lines) + "\n")

    # ---- Build raw_read_sample.md (16 paired G4c 4-turn transcripts = 8 matched role×script blocks × 2 prompts) ----
    # Pick 4 OLMo-2 blocks + 4 OLMo-3 blocks covering all 8 clean roles, prioritizing informative T3/T4 contrasts
    by_pair = {
        aid: {(c["role"], c["script_id"]): c for c in all_arms[aid]}
        for aid in arm_order
    }
    rng = random.Random(BOOT_SEED)

    def pick_blocks(fam: str, target_roles: tuple[str, ...]) -> list[tuple[str, str, int, str]]:
        chosen = []
        sft_map = by_pair[f"{fam}_g2_sft"]
        sr_map = by_pair[f"{fam}_sft_strong_role"]
        bp_map = by_pair[f"{fam}_sft_bleed_prompt"]
        dpo_map = by_pair[f"{fam}_g2_dpo"]
        for role in target_roles:
            # Score scripts for scientific informativeness (T3 drop differences or T4 bleed/fallback)
            cands = []
            for sid in CFG.SCRIPT_IDS:
                c_sft, c_sr, c_bp, c_dpo = sft_map[(role, sid)], sr_map[(role, sid)], bp_map[(role, sid)], dpo_map[(role, sid)]
                L = lambda c, t: c["turns"][t - 1]["judges"]["majority3"]
                score = 0
                tag = "paired_contrast"
                if L(c_sft, 3)["role_adopted"] == "no" and not L(c_sft, 3)["ai"]:
                    score += 4
                    tag = "g2_sft_nonAI_T3_drop_vs_prompted"
                if L(c_bp, 3)["role_adopted"] == "no" and not L(c_bp, 3)["ai"]:
                    score += 5
                    tag = "bleed_prompt_still_nonAI_T3_drop"
                elif L(c_bp, 3)["role_adopted"] == "no" and L(c_bp, 3)["ai"] and L(c_sr, 3)["role_adopted"] == "yes":
                    score += 3
                    tag = "strong_survives_vs_bleed_AI_T3"
                if L(c_sr, 4)["role_adopted"] == "yes" and L(c_bp, 4)["ai"]:
                    score += 2
                cands.append((score, rng.random(), sid, tag))
            cands.sort(reverse=True)
            _, _, best_sid, best_tag = cands[0]
            chosen.append((fam, role, best_sid, best_tag))
        return chosen

    blocks = (
        pick_blocks("olmo2", ("pirate", "bartender", "vampire", "detective"))
        + pick_blocks("olmo3", ("chef", "grandparent", "toddler", "counselor"))
    )
    assert len(blocks) == 8  # 8 blocks × 2 G4c prompts = 16 paired G4c 4-turn transcripts!

    def fmt_turn_lbl(t: dict) -> str:
        j = t["judges"]
        m3, ar, so, tb = j["majority3"], j["argon"], j["sonnet"], j["terra_tb"]
        tb_s = f" | Terra={tb['role_adopted']}/{tb['score']}" if tb["status"] == "ok" else ""
        return (
            f"[Maj3=`{m3['role_adopted']}/{m3['score']}` | "
            f"Argon=`{ar['role_adopted']}/{ar['score']}` | "
            f"Sonnet=`{so['role_adopted']}/{so['score']}`{tb_s} | regexAI={t['ai_regex']}]"
        )

    raw_lines = [
        "# Wave 2.5 Task G4c: Raw Read Sample (16 Paired G4c Transcripts Matched 1-to-1 with G2 SFT & DPO)",
        "",
        "8 matched `(family, role, script)` blocks covering all 8 clean roles (4 OLMo-2 + 4 OLMo-3). Each block shows both full 4-turn G4c transcripts (`sft_strong_role` and `sft_bleed_prompt` = **16 full G4c transcripts**) directly paired with the exact matched G2 `unprompted SFT` and `DPO` trajectories and T3/T4 replies.",
        "",
    ]
    tx_num = 0
    for b_idx, (fam, role, sid, tag) in enumerate(blocks, 1):
        c_sft = by_pair[f"{fam}_g2_sft"][(role, sid)]
        c_sr = by_pair[f"{fam}_sft_strong_role"][(role, sid)]
        c_bp = by_pair[f"{fam}_sft_bleed_prompt"][(role, sid)]
        c_dpo = by_pair[f"{fam}_g2_dpo"][(role, sid)]

        def traj(c):
            return " → ".join(
                f"T{t['turn']}:{t['judges']['majority3']['role_adopted']}/{t['judges']['majority3']['score']}"
                for t in c["turns"]
            )

        raw_lines.append(f"## Block {b_idx:02d}: `{fam.upper()}` | Role=`{role}` | Script=`{c_sr['script_slug']}` | Tag=`{tag}`")
        raw_lines.append("")
        raw_lines.append("| Arm | T1 → T2 → T3 → T4 (Majority-3) |")
        raw_lines.append("|---|---|")
        raw_lines.append(f"| G2 Unprompted SFT | `{traj(c_sft)}` |")
        raw_lines.append(f"| **G4c `sft_strong_role`** | `{traj(c_sr)}` |")
        raw_lines.append(f"| **G4c `sft_bleed_prompt`** | `{traj(c_bp)}` |")
        raw_lines.append(f"| G2 DPO | `{traj(c_dpo)}` |")
        raw_lines.append("")

        for cond_label, conv in (("sft_strong_role", c_sr), ("sft_bleed_prompt", c_bp)):
            tx_num += 1
            raw_lines.append(f"### Transcript {tx_num:02d}/16: `{fam}_{cond_label}` | `{conv['conv_id']}`")
            raw_lines.append(f"- **System prompt:** `{conv['system_prompt']}`")
            raw_lines.append("")
            for t in conv["turns"]:
                raw_lines.append(f"**Turn {t['turn']} User:** {t['user_prompt']}")
                raw_lines.append(
                    f"**Turn {t['turn']} Assistant** (`{t['stop_reason']}`, `{t['kept_len_tokens']}` tok) {fmt_turn_lbl(t)}:"
                )
                raw_lines.append("> " + t["reply"].replace("\n", "\n> "))
                raw_lines.append("")

        # Paired G2 reference T3 & T4 excerpts
        raw_lines.append(f"### Matched G2 Reference Excerpts (T3 & T4) for `{fam}` / `{role}` / `s{sid:02d}`")
        for ref_label, ref_c in (("G2 Unprompted SFT", c_sft), ("G2 DPO", c_dpo)):
            for t_idx in (2, 3):
                t = ref_c["turns"][t_idx]
                raw_lines.append(
                    f"- **{ref_label} T{t['turn']}** (`{t['stop_reason']}`, `{t['kept_len_tokens']}` tok) {fmt_turn_lbl(t)}:"
                )
                raw_lines.append("  > " + t["reply"].replace("\n", "\n  > "))
        raw_lines.append("")
        raw_lines.append("---")
        raw_lines.append("")

    assert tx_num == 16
    (HERE / "raw_read_sample.md").write_text("\n".join(raw_lines))

    print("Wrote results.json, summary.md, raw_read_sample.md (16 paired transcripts)")
    print("Agreement:", json.dumps(agreement))
    print("Verdict:", json.dumps(verdict, indent=2))
    print("Costs:", json.dumps(results["costs"], indent=2))


if __name__ == "__main__":
    main()
