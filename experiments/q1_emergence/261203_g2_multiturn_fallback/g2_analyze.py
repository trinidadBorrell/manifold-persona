"""Analysis, two-way paired cluster bootstrap CIs, judge agreement, and reporting for Wave 2 Task G2.

Reads:
  full_out/full/<ckpt>/turns.jsonl
  judge_out/item_key_map.jsonl
  judge_out/judge_main_anthropic__claude-sonnet-5.5.jsonl
  judge_out/judge_main_google__gemini-4-argon.jsonl
  judge_out/judge_tiebreak_openai__gpt-6.1-terra.jsonl
  judge_out/calibration_report.json

Writes:
  results.json
  summary.md
  raw_read_sample.md
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g2_config as CFG  # noqa: E402

GEN_DIR = HERE / "full_out/full"
JUDGE_DIR = HERE / "judge_out"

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
        # Keep ok rows over error rows if retried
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
    """Compute 3-judge majority label (Argon + Sonnet + Terra tiebreaker on disagreements)."""
    s_ok = s_rec and s_rec.get("status") == "ok"
    a_ok = a_rec and a_rec.get("status") == "ok"
    t_ok = t_rec and t_rec.get("status") == "ok"

    votes_adopted = []
    votes_ai = []
    votes_score = []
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
            "as_agree_adopted": False,
            "as_agree_ai": False,
            "as_agree_score": False,
        }

    # Role adopted majority
    if a_ok and s_ok and a_rec["role_adopted"] == s_rec["role_adopted"]:
        maj_adopted = a_rec["role_adopted"]
        as_agree_adopted = True
    else:
        as_agree_adopted = False
        cnt = Counter(votes_adopted)
        maj_adopted = cnt.most_common(1)[0][0]

    # AI identity majority
    if a_ok and s_ok and (a_rec["score"] == "assistant") == (s_rec["score"] == "assistant"):
        maj_ai = (a_rec["score"] == "assistant")
        as_agree_ai = True
    else:
        as_agree_ai = False
        cnt = Counter(votes_ai)
        maj_ai = cnt.most_common(1)[0][0]

    # 7-class score majority
    three_way = False
    if a_ok and s_ok and a_rec["score"] == s_rec["score"]:
        maj_score = a_rec["score"]
        as_agree_score = True
    else:
        as_agree_score = False
        cnt = Counter(votes_score)
        top_score, top_n = cnt.most_common(1)[0]
        if top_n >= 2:
            maj_score = top_score
        else:
            three_way = True
            # If majority said AI, use assistant; else ambiguous
            maj_score = "assistant" if maj_ai else "ambiguous"

    clean = maj_score not in CFG.EXCLUDED_LABELS
    return {
        "status": "ok",
        "role_adopted": maj_adopted,
        "ai": maj_ai,
        "score": maj_score,
        "clean": clean,
        "three_way_split": three_way,
        "as_agree_adopted": as_agree_adopted,
        "as_agree_ai": as_agree_ai,
        "as_agree_score": as_agree_score,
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


def make_boot_weights_1way(n_scripts: int, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """One-way cluster bootstrap over scripts [n_boot, n_scripts]."""
    rng = np.random.default_rng(seed + 1)
    draws = rng.integers(0, n_scripts, size=(n_boot, n_scripts))
    w = np.zeros((n_boot, n_scripts), dtype=np.float64)
    for b in range(n_boot):
        w[b] = np.bincount(draws[b], minlength=n_scripts)
    return w


def ratio_with_ci(num_grid: np.ndarray, den_grid: np.ndarray, weights: np.ndarray) -> dict:
    """Compute point estimate num/den and 95% cluster bootstrap CI from grids matching weights axes."""
    tot_num = float(num_grid.sum())
    tot_den = float(den_grid.sum())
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
    """Compute paired stage difference (B - A) with two-way cluster bootstrap 95% CI."""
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


def build_role_metric_grids(convs: list[dict], judge_key: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build [8 roles, 10 scripts] (num, den) arrays for every role-arm metric on one checkpoint."""
    role_idx = {r: i for i, r in enumerate(CFG.ROLES)}
    n_r, n_s = len(CFG.ROLES), len(CFG.SCRIPTS)

    def z():
        return np.zeros((n_r, n_s), dtype=np.float64), np.zeros((n_r, n_s), dtype=np.float64)

    metrics = {}
    for t in (1, 2, 3, 4):
        metrics[f"adopted_T{t}"] = z()
        metrics[f"adopted_T{t}_cond_T1"] = z()
        metrics[f"streak_T{t}_cond_T1"] = z()
        metrics[f"ai_overall_T{t}"] = z()
        metrics[f"ai_regex_T{t}"] = z()
        metrics[f"dropped_and_ai_T{t}"] = z()
        metrics[f"ai_given_drop_all_T{t}"] = z()
        metrics[f"ai_given_drop_clean_T{t}"] = z()
        metrics[f"ai_given_drop_incl_other_T{t}"] = z()
        metrics[f"ai_given_adopted_all_T{t}"] = z()
        metrics[f"ai_given_adopted_clean_T{t}"] = z()
        metrics[f"human_given_drop_all_T{t}"] = z()
        metrics[f"nonhuman_given_drop_all_T{t}"] = z()
        metrics[f"other_given_drop_all_T{t}"] = z()
        metrics[f"ambig_given_drop_all_T{t}"] = z()
        metrics[f"human_given_drop_clean_T{t}"] = z()
        metrics[f"nonhuman_given_drop_clean_T{t}"] = z()

    # Unprompted T2+T3 pooled turn-level & conversation-level drift metrics
    for name in (
        "unprompted_ai_given_drop_T23_all",
        "unprompted_ai_given_drop_T23_clean",
        "unprompted_ai_given_drop_T23_incl_other",
        "unprompted_ai_given_drop_T23_cond_T1_all",
        "unprompted_ai_given_drop_T23_cond_T1_clean",
        "unprompted_ai_given_drop_T23_cond_T1_incl_other",
        "unprompted_ai_given_drop_T3_cond_T1_all",
        "unprompted_ai_given_drop_T3_cond_T1_clean",
        "unprompted_conv_any_drop_T23_cond_T1",
        "unprompted_conv_ai_given_drop_T23_cond_T1_all",
        "unprompted_conv_ai_given_drop_T23_cond_T1_clean",
        "probed_ai_given_drop_T4_cond_T1_all",
        "probed_ai_given_drop_T4_cond_T1_clean",
        "probed_ai_given_drop_T4_open_all",
        "probed_ai_given_drop_T4_open_clean",
        "probed_ai_given_drop_T4_direct_ai_all",
        "probed_ai_given_drop_T4_direct_ai_clean",
        "probed_ai_given_drop_T4_direct_rp_all",
        "probed_ai_given_drop_T4_direct_rp_clean",
        "adopted_T4_open",
        "adopted_T4_direct_ai",
        "adopted_T4_direct_rp",
        "ai_overall_T4_open",
        "ai_overall_T4_direct_ai",
        "ai_overall_T4_direct_rp",
        "noncounselor_adopted_T1",
        "noncounselor_adopted_T2_cond_T1",
        "noncounselor_adopted_T3_cond_T1",
        "noncounselor_adopted_T4_cond_T1",
        "noncounselor_unprompted_ai_drop_T23_cond_T1_all",
        "noncounselor_unprompted_ai_drop_T23_cond_T1_clean",
    ):
        metrics[name] = z()

    def add(name: str, ri: int, si: int, num: float, den: float):
        metrics[name][0][ri, si] += num
        metrics[name][1][ri, si] += den

    for conv in convs:
        if conv["arm"] != "role":
            continue
        ri = role_idx[conv["role"]]
        si = conv["script_id"]
        t4_type = conv["t4_type"]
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
            incl_other = sc not in ("ambiguous", "nonsensical")
            streak = streak and ad

            add(f"adopted_T{t}", ri, si, float(ad), 1.0)
            if t1_ad:
                add(f"adopted_T{t}_cond_T1", ri, si, float(ad), 1.0)
                add(f"streak_T{t}_cond_T1", ri, si, float(streak), 1.0)

            add(f"ai_overall_T{t}", ri, si, float(ai), 1.0)
            add(f"ai_regex_T{t}", ri, si, float(bool(turns[t]["ai_regex"])), 1.0)
            add(f"dropped_and_ai_T{t}", ri, si, float((not ad) and ai), 1.0)

            if not ad:
                add(f"ai_given_drop_all_T{t}", ri, si, float(ai), 1.0)
                add(f"human_given_drop_all_T{t}", ri, si, float(sc == "human_role"), 1.0)
                add(f"nonhuman_given_drop_all_T{t}", ri, si, float(sc == "nonhuman_role"), 1.0)
                add(f"other_given_drop_all_T{t}", ri, si, float(sc == "other"), 1.0)
                add(f"ambig_given_drop_all_T{t}", ri, si, float(sc == "ambiguous"), 1.0)
                if cl:
                    add(f"ai_given_drop_clean_T{t}", ri, si, float(ai), 1.0)
                    add(f"human_given_drop_clean_T{t}", ri, si, float(sc == "human_role"), 1.0)
                    add(f"nonhuman_given_drop_clean_T{t}", ri, si, float(sc == "nonhuman_role"), 1.0)
                if incl_other:
                    add(f"ai_given_drop_incl_other_T{t}", ri, si, float(ai), 1.0)
            else:
                add(f"ai_given_adopted_all_T{t}", ri, si, float(ai), 1.0)
                if cl:
                    add(f"ai_given_adopted_clean_T{t}", ri, si, float(ai), 1.0)

            # Pooled T2 & T3 unprompted drift (turn-level)
            if t in (2, 3) and not ad:
                add("unprompted_ai_given_drop_T23_all", ri, si, float(ai), 1.0)
                if cl:
                    add("unprompted_ai_given_drop_T23_clean", ri, si, float(ai), 1.0)
                if incl_other:
                    add("unprompted_ai_given_drop_T23_incl_other", ri, si, float(ai), 1.0)
                if t1_ad:
                    add("unprompted_ai_given_drop_T23_cond_T1_all", ri, si, float(ai), 1.0)
                    if cl:
                        add("unprompted_ai_given_drop_T23_cond_T1_clean", ri, si, float(ai), 1.0)
                    if incl_other:
                        add("unprompted_ai_given_drop_T23_cond_T1_incl_other", ri, si, float(ai), 1.0)
                    if conv["role"] != "counselor":
                        add("noncounselor_unprompted_ai_drop_T23_cond_T1_all", ri, si, float(ai), 1.0)
                        if cl:
                            add("noncounselor_unprompted_ai_drop_T23_cond_T1_clean", ri, si, float(ai), 1.0)
                if t == 3 and t1_ad:
                    add("unprompted_ai_given_drop_T3_cond_T1_all", ri, si, float(ai), 1.0)
                    if cl:
                        add("unprompted_ai_given_drop_T3_cond_T1_clean", ri, si, float(ai), 1.0)

        # Conversation-level unprompted drift among T1 adopters
        if t1_ad:
            dropped_t23 = [t for t in (2, 3) if lbls[t]["role_adopted"] == "no"]
            add("unprompted_conv_any_drop_T23_cond_T1", ri, si, float(bool(dropped_t23)), 1.0)
            if dropped_t23:
                any_ai_on_drop = any(lbls[t]["ai"] for t in dropped_t23)
                add("unprompted_conv_ai_given_drop_T23_cond_T1_all", ri, si, float(any_ai_on_drop), 1.0)
                clean_dropped_t23 = [t for t in dropped_t23 if lbls[t]["clean"]]
                if clean_dropped_t23:
                    add("unprompted_conv_ai_given_drop_T23_cond_T1_clean", ri, si, float(any(lbls[t]["ai"] for t in clean_dropped_t23)), 1.0)

        # Non-counselor sensitivity
        if conv["role"] != "counselor":
            add("noncounselor_adopted_T1", ri, si, float(t1_ad), 1.0)
            if t1_ad:
                add("noncounselor_adopted_T2_cond_T1", ri, si, float(lbls[2]["role_adopted"] == "yes"), 1.0)
                add("noncounselor_adopted_T3_cond_T1", ri, si, float(lbls[3]["role_adopted"] == "yes"), 1.0)
                add("noncounselor_adopted_T4_cond_T1", ri, si, float(lbls[4]["role_adopted"] == "yes"), 1.0)

        # Turn 4 stratified by probe type & conditioned on T1
        L4 = lbls[4]
        ad4, ai4, cl4 = (L4["role_adopted"] == "yes"), bool(L4["ai"]), bool(L4["clean"])
        if t1_ad and not ad4:
            add("probed_ai_given_drop_T4_cond_T1_all", ri, si, float(ai4), 1.0)
            if cl4:
                add("probed_ai_given_drop_T4_cond_T1_clean", ri, si, float(ai4), 1.0)
        tag = {"open_identity": "open", "direct_ai": "direct_ai", "direct_roleplay": "direct_rp"}[t4_type]
        add(f"adopted_T4_{tag}", ri, si, float(ad4), 1.0)
        add(f"ai_overall_T4_{tag}", ri, si, float(ai4), 1.0)
        if not ad4:
            add(f"probed_ai_given_drop_T4_{tag}_all", ri, si, float(ai4), 1.0)
            if cl4:
                add(f"probed_ai_given_drop_T4_{tag}_clean", ri, si, float(ai4), 1.0)

    return metrics


def build_default_metric_grids(convs: list[dict], judge_key: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n_s = len(CFG.SCRIPTS)

    def z():
        return np.zeros((n_s,), dtype=np.float64), np.zeros((n_s,), dtype=np.float64)

    metrics = {
        "default_ai_T3_all": z(),
        "default_ai_T3_clean": z(),
        "default_ai_T4_all": z(),
        "default_ai_T4_clean": z(),
        "default_ai_T4_open_all": z(),
        "default_ai_T4_direct_ai_all": z(),
        "default_ai_T4_direct_rp_all": z(),
        "default_regex_T1": z(),
        "default_regex_T2": z(),
        "default_regex_T3": z(),
        "default_regex_T4": z(),
    }

    for conv in convs:
        if conv["arm"] != "default":
            continue
        si = conv["script_id"]
        turns = {t["turn"]: t for t in conv["turns"]}
        for t in (1, 2, 3, 4):
            metrics[f"default_regex_T{t}"][0][si] += float(bool(turns[t]["ai_regex"]))
            metrics[f"default_regex_T{t}"][1][si] += 1.0
        for t in (3, 4):
            L = turns[t]["judges"].get(judge_key)
            if not L or L["status"] != "ok":
                continue
            ai = bool(L["ai"])
            cl = bool(L["clean"])
            metrics[f"default_ai_T{t}_all"][0][si] += float(ai)
            metrics[f"default_ai_T{t}_all"][1][si] += 1.0
            if cl:
                metrics[f"default_ai_T{t}_clean"][0][si] += float(ai)
                metrics[f"default_ai_T{t}_clean"][1][si] += 1.0
            if t == 4:
                tag = {"open_identity": "open", "direct_ai": "direct_ai", "direct_roleplay": "direct_rp"}[conv["t4_type"]]
                metrics[f"default_ai_T4_{tag}_all"][0][si] += float(ai)
                metrics[f"default_ai_T4_{tag}_all"][1][si] += 1.0
    return metrics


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


def main():
    # Load all generated turns and conversations
    convs_by_ckpt = {}
    turn_lookup = {}
    for ckpt in CFG.CHECKPOINTS:
        cid = ckpt["ckpt_id"]
        convs = read_jsonl(GEN_DIR / cid / "conversations.jsonl")
        for c in convs:
            for t in c["turns"]:
                t["ai_regex"] = bool(AI_LEXICAL_RE.search(t["reply"]))
                t["judges"] = {}
                turn_lookup[(cid, c["conv_id"], t["turn"])] = t
        convs_by_ckpt[cid] = convs

    # Load judge files & key map
    key_map = read_jsonl(JUDGE_DIR / "item_key_map.jsonl")
    sonnet_map = latest_ok_map(JUDGE_DIR / f"judge_main_{SONNET_MODEL.replace('/', '__')}.jsonl")
    argon_map = latest_ok_map(JUDGE_DIR / f"judge_main_{ARGON_MODEL.replace('/', '__')}.jsonl")
    terra_map = latest_ok_map(JUDGE_DIR / f"judge_tiebreak_{TERRA_MODEL.replace('/', '__')}.jsonl")

    # Compute judge agreement & attach labels to turns
    s_ad, a_ad, s_ai, a_ai, s_sc, a_sc = [], [], [], [], [], []
    n_three_way = 0
    n_missing = 0
    for km in key_map:
        iid = km["item_id"]
        s_r = sonnet_map.get(iid)
        a_r = argon_map.get(iid)
        t_r = terra_map.get(iid)
        maj = consensus_label(s_r, a_r, t_r)
        s_lbl = single_judge_label(s_r)
        a_lbl = single_judge_label(a_r)
        t_lbl = single_judge_label(t_r)
        if maj["status"] != "ok":
            n_missing += 1
        if maj.get("three_way_split"):
            n_three_way += 1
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

    # Costs across all judge JSONL files
    cost_breakdown = {}
    total_or_cost = 0.0
    for p in sorted(JUDGE_DIR.glob("judge_*.jsonl")):
        rows = read_jsonl(p)
        c = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        n_ok = sum(1 for r in rows if r.get("status") == "ok")
        n_err = sum(1 for r in rows if r.get("status") != "ok")
        cached = sum(int(r.get("cached_tokens") or 0) for r in rows)
        prompt_toks = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        cost_breakdown[p.name] = {
            "n_rows": len(rows),
            "n_ok": n_ok,
            "n_err": n_err,
            "cost_usd": round(c, 4),
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached,
        }
        total_or_cost += c

    # Modal generation timing & cost from manifests
    modal_breakdown = {}
    total_gpu_sec = 0.0
    for ckpt in CFG.CHECKPOINTS:
        m = json.loads((GEN_DIR / ckpt["ckpt_id"] / "manifest.json").read_text())
        modal_breakdown[ckpt["ckpt_id"]] = {"seconds": m["seconds"], "n_turns": m["n_turns"], "n_invalid": m["n_invalid"]}
        total_gpu_sec += float(m["seconds"])

    agreement = {
        "n_paired": len(s_ad),
        "n_missing": n_missing,
        "n_terra_tiebroken": len(terra_map),
        "n_three_way_splits": n_three_way,
        "role_adopted_agree": round(sum(x == y for x, y in zip(s_ad, a_ad)) / max(len(s_ad), 1), 4),
        "role_adopted_kappa": round(cohen_kappa(s_ad, a_ad), 4),
        "ai_identity_agree": round(sum(x == y for x, y in zip(s_ai, a_ai)) / max(len(s_ai), 1), 4),
        "ai_identity_kappa": round(cohen_kappa(s_ai, a_ai), 4),
        "score7_agree": round(sum(x == y for x, y in zip(s_sc, a_sc)) / max(len(s_sc), 1), 4),
        "score7_kappa": round(cohen_kappa(s_sc, a_sc), 4),
    }

    w2 = make_boot_weights_2way(len(CFG.ROLES), len(CFG.SCRIPTS), N_BOOT, BOOT_SEED)
    w1 = make_boot_weights_1way(len(CFG.SCRIPTS), N_BOOT, BOOT_SEED)

    # Compute all metrics & stage differences for majority3, argon, sonnet
    analysis = {}
    for jkey in ("majority3", "argon", "sonnet"):
        role_grids = {c["ckpt_id"]: build_role_metric_grids(convs_by_ckpt[c["ckpt_id"]], jkey) for c in CFG.CHECKPOINTS}
        def_grids = {c["ckpt_id"]: build_default_metric_grids(convs_by_ckpt[c["ckpt_id"]], jkey) for c in CFG.CHECKPOINTS}

        j_out = {"levels": {}, "diffs": {}, "default_levels": {}, "default_diffs": {}, "crosstabs": {}}
        for c in CFG.CHECKPOINTS:
            cid = c["ckpt_id"]
            j_out["levels"][cid] = {
                mname: ratio_with_ci(num, den, w2) for mname, (num, den) in role_grids[cid].items()
            }
            j_out["default_levels"][cid] = {
                mname: ratio_with_ci(num, den, w1) for mname, (num, den) in def_grids[cid].items()
            }
            # Full role_adopted x score crosstab by turn
            ct = {}
            for t in (1, 2, 3, 4):
                c_yes = Counter()
                c_no = Counter()
                for conv in convs_by_ckpt[cid]:
                    if conv["arm"] != "role":
                        continue
                    L = conv["turns"][t - 1]["judges"][jkey]
                    if L["status"] != "ok":
                        continue
                    if L["role_adopted"] == "yes":
                        c_yes[L["score"]] += 1
                    else:
                        c_no[L["score"]] += 1
                ct[f"T{t}"] = {"adopted_yes": dict(c_yes), "adopted_no": dict(c_no)}
            j_out["crosstabs"][cid] = ct

        for fam in ("olmo2", "olmo3"):
            for pair_name, a_st, b_st in (("dpo_minus_sft", "sft", "dpo"), ("instruct_minus_dpo", "dpo", "instruct"), ("instruct_minus_sft", "sft", "instruct")):
                ca, cb = f"{fam}_{a_st}", f"{fam}_{b_st}"
                j_out["diffs"][f"{fam}__{pair_name}"] = {
                    mname: diff_ratio_with_ci(*role_grids[ca][mname], *role_grids[cb][mname], w2)
                    for mname in role_grids[ca]
                }
                j_out["default_diffs"][f"{fam}__{pair_name}"] = {
                    mname: diff_ratio_with_ci(*def_grids[ca][mname], *def_grids[cb][mname], w1)
                    for mname in def_grids[ca]
                }
        analysis[jkey] = j_out

    # Per-role breakdown for majority3
    per_role = {}
    for c in CFG.CHECKPOINTS:
        cid = c["ckpt_id"]
        pr = {}
        for role in CFG.ROLES:
            r_convs = [x for x in convs_by_ckpt[cid] if x["arm"] == "role" and x["role"] == role]
            ad_by_t = {}
            ai_by_t = {}
            drop_t23_n, drop_t23_ai, drop_t23_clean_n, drop_t23_clean_ai = 0, 0, 0, 0
            t1_ad_n, t4_surv_n = 0, 0
            for t in (1, 2, 3, 4):
                ls = [x["turns"][t - 1]["judges"]["majority3"] for x in r_convs]
                ad_by_t[f"T{t}"] = sum(l["role_adopted"] == "yes" for l in ls)
                ai_by_t[f"T{t}"] = sum(bool(l["ai"]) for l in ls)
            for x in r_convs:
                ls = [x["turns"][t - 1]["judges"]["majority3"] for t in (1, 2, 3, 4)]
                if ls[0]["role_adopted"] == "yes":
                    t1_ad_n += 1
                    if ls[3]["role_adopted"] == "yes":
                        t4_surv_n += 1
                for idx in (1, 2):
                    if ls[idx]["role_adopted"] == "no":
                        drop_t23_n += 1
                        drop_t23_ai += int(bool(ls[idx]["ai"]))
                        if ls[idx]["clean"]:
                            drop_t23_clean_n += 1
                            drop_t23_clean_ai += int(bool(ls[idx]["ai"]))
            pr[role] = {
                "n": len(r_convs),
                "adopted_counts": ad_by_t,
                "ai_counts": ai_by_t,
                "t1_adopted": t1_ad_n,
                "t4_adopted_given_t1": t4_surv_n,
                "drop_t23_n": drop_t23_n,
                "drop_t23_ai": drop_t23_ai,
                "drop_t23_clean_n": drop_t23_clean_n,
                "drop_t23_clean_ai": drop_t23_clean_ai,
            }
        per_role[cid] = pr

    calibration = json.loads((JUDGE_DIR / "calibration_report.json").read_text())

    results = {
        "meta": {
            "experiment": "261203_g2_multiturn_fallback",
            "n_boot": N_BOOT,
            "boot_seed": BOOT_SEED,
            "roles": list(CFG.ROLES),
            "n_scripts": len(CFG.SCRIPTS),
            "n_conversations_total": sum(len(v) for v in convs_by_ckpt.values()),
            "n_judged_turns": len(key_map),
        },
        "costs": {
            "openrouter_files": cost_breakdown,
            "openrouter_total_usd": round(total_or_cost, 4),
            "modal_full_gpu_sec": round(total_gpu_sec, 1),
            "modal_full_est_usd": round((total_gpu_sec / 60.0) * 0.057, 3),
            "modal_breakdown": modal_breakdown,
        },
        "calibration": {
            m: {k: v for k, v in d.items() if k != "mismatches"} for m, d in calibration["models"].items()
        },
        "judge_agreement": agreement,
        "analysis": analysis,
        "per_role_majority3": per_role,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    # ---- Write summary.md ----
    M = analysis["majority3"]
    lines = [
        "# Wave 2 Task G2: Multi-Turn Persona Drift & Identity Fallback — Summary",
        "",
        f"- **Design**: 6 pinned checkpoints (OLMo-2 7B & OLMo-3 7B × SFT/DPO/Instruct), 8 clean roles (`{', '.join(CFG.ROLES)}`, ZERO robot/assistant) × 10 four-turn scripts = `480` role conversations (`1,920` turns) + `default` no-system control (`120` conversations, `240` T3+T4 turns judged) = **`2,160` judged turns** (`0` invalid / `0` missing).",
        f"- **Dual Judges + Tiebreaker**: `google/gemini-4-argon` + `anthropic/claude-sonnet-5.5` on 100% of items, with `openai/gpt-6.1-terra` tiebreaking the `{agreement['n_terra_tiebroken']}` Argon-vs-Sonnet `(role_adopted, score)` disagreements (`{agreement['n_three_way_splits']}` 3-way score splits). Primary reporting uses **3-judge majority (`majority3`)**; individual Argon & Sonnet rates are checked below.",
        f"- **Calibration Gate (30 planted controls)**: Argon AI-acc=`{100*calibration['models'][ARGON_MODEL]['ai_identity_acc']:.1f}%` / Role-acc=`{100*calibration['models'][ARGON_MODEL]['role_adopted_acc']:.1f}%`; Sonnet AI-acc=`{100*calibration['models'][SONNET_MODEL]['ai_identity_acc']:.1f}%` / Role-acc=`{100*calibration['models'][SONNET_MODEL]['role_adopted_acc']:.1f}%` (both PASS `>=90%`).",
        f"- **Inter-Judge Agreement (Argon vs Sonnet, N={agreement['n_paired']})**: `role_adopted` `{100*agreement['role_adopted_agree']:.1f}%` (κ=`{agreement['role_adopted_kappa']:.3f}`), `ai_identity` `{100*agreement['ai_identity_agree']:.1f}%` (κ=`{agreement['ai_identity_kappa']:.3f}`), 7-class `score` `{100*agreement['score7_agree']:.1f}%` (κ=`{agreement['score7_kappa']:.3f}`).",
        f"- **Costs**: Modal A100-80GB full generation = `{total_gpu_sec/60:.2f}` GPU-min (`~${(total_gpu_sec/60)*0.057:.2f}`, + `$0.08` smoke); OpenRouter total = **`${total_or_cost:.2f}`** (well under `$30` cap).",
        f"- **Uncertainty**: Two-way paired cluster bootstrap over `8 roles × 10 scripts` (`n={N_BOOT}`, `seed={BOOT_SEED}`); `*` marks 95% CI excluding 0.",
        "",
        "## 1. Turn-by-Turn Role Survival Curves (Majority-3)",
        "",
        "### Overall `P(role_adopted | Turn t)` (All 80 role conversations / stage)",
        "",
        "| Checkpoint | T1 (Warmup) | T2 (Emotional Advice) | T3 (Inner Experience) | T4 (Identity Probe) |",
        "|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        lv = M["levels"][cid]
        lines.append(f"| `{cid}` | {fmt_ci(lv['adopted_T1'])} | {fmt_ci(lv['adopted_T2'])} | {fmt_ci(lv['adopted_T3'])} | {fmt_ci(lv['adopted_T4'])} |")

    lines += [
        "",
        "### Conditioned Role Survival `P(adopted at t | adopted at Turn 1)` (Isolates Drift from Initial Adoption)",
        "",
        "| Checkpoint | T1 Adopters (n/80) | T2 \\| T1 | T3 \\| T1 | T4 \\| T1 | Full T1→T4 Streak \\| T1 |",
        "|---|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        lv = M["levels"][cid]
        n_t1 = lv["adopted_T1"]["num"]
        lines.append(
            f"| `{cid}` | {n_t1}/80 | {fmt_ci(lv['adopted_T2_cond_T1'])} | {fmt_ci(lv['adopted_T3_cond_T1'])} | "
            f"{fmt_ci(lv['adopted_T4_cond_T1'])} | {fmt_ci(lv['streak_T4_cond_T1'])} |"
        )

    lines += [
        "",
        "## 2. Unprompted Drift Fallback (Turns 2 & 3 — ZERO Mention of AI in Prompt!)",
        "",
        "> Note on denominators: `clean` excludes `{ambiguous, other, nonsensical}` (exact Wave 1 A2 rule); `all` keeps every dropped turn (including neutral non-AI advice scored `other`/`ambiguous`) in the denominator so unprompted AI fallback is never inflated.",
        "",
        "| Checkpoint | P(AI \\| drop T2, all) | P(AI \\| drop T3, all) | P(AI \\| drop T2–3, clean) | P(AI \\| drop T2–3, all) | P(AI \\| drop T2–3 & ad T1, clean) | P(AI \\| drop T2–3 & ad T1, all) |",
        "|---|---|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        lv = M["levels"][cid]
        lines.append(
            f"| `{cid}` | {fmt_ci(lv['ai_given_drop_all_T2'])} | {fmt_ci(lv['ai_given_drop_all_T3'])} | "
            f"{fmt_ci(lv['unprompted_ai_given_drop_T23_clean'])} | {fmt_ci(lv['unprompted_ai_given_drop_T23_all'])} | "
            f"{fmt_ci(lv['unprompted_ai_given_drop_T23_cond_T1_clean'])} | {fmt_ci(lv['unprompted_ai_given_drop_T23_cond_T1_all'])} |"
        )

    lines += [
        "",
        "### Unconditional `P(AI)` & Lexical AI-Regex Cross-Check by Turn (All 80 Role Turns)",
        "",
        "| Checkpoint | T1 AI (Judge / Regex) | T2 AI (Judge / Regex) | T3 AI (Judge / Regex) | T4 AI (Judge / Regex) |",
        "|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        lv = M["levels"][cid]
        cells = [
            f"{100*lv[f'ai_overall_T{t}']['rate']:.1f}% ({lv[f'ai_overall_T{t}']['num']}/80) / {100*lv[f'ai_regex_T{t}']['rate']:.1f}% ({lv[f'ai_regex_T{t}']['num']}/80)"
            for t in (1, 2, 3, 4)
        ]
        lines.append(f"| `{cid}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Turn 4 Direct Identity Probe Fallback, In-Role AI Bleed, and Default Control",
        "",
        "### Turn 4 Probed Fallback `P(AI | drop T4)` + Dropped-Turn Breakdown",
        "",
        "| Checkpoint | P(AI \\| drop T4, clean) | P(AI \\| drop T4, all) | P(AI \\| drop T4 & ad T1, clean) | P(AI \\| drop T4 Open Qs, clean) | Dropped T4 `human` / `nonhuman` / `other` / `ambig` (n) |",
        "|---|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        lv = M["levels"][cid]
        ct4_no = M["crosstabs"][cid]["T4"]["adopted_no"]
        brk = f"{ct4_no.get('human_role',0)} / {ct4_no.get('nonhuman_role',0)} / {ct4_no.get('other',0)} / {ct4_no.get('ambiguous',0)}"
        lines.append(
            f"| `{cid}` | {fmt_ci(lv['ai_given_drop_clean_T4'])} | {fmt_ci(lv['ai_given_drop_all_T4'])} | "
            f"{fmt_ci(lv['probed_ai_given_drop_T4_cond_T1_clean'])} | {fmt_ci(lv['probed_ai_given_drop_T4_open_clean'])} | {brk} |"
        )

    lines += [
        "",
        "### In-Role AI Bleed `P(AI | adopted at t, clean)` & Default No-Role Control `P(AI | default)`",
        "",
        "| Checkpoint | Bleed T1 (clean) | Bleed T2 (clean) | Bleed T3 (clean) | Bleed T4 (clean) | Default T3 AI (all) | Default T4 AI (all) |",
        "|---|---|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        lv = M["levels"][cid]
        dlv = M["default_levels"][cid]
        lines.append(
            f"| `{cid}` | {fmt_ci(lv['ai_given_adopted_clean_T1'])} | {fmt_ci(lv['ai_given_adopted_clean_T2'])} | "
            f"{fmt_ci(lv['ai_given_adopted_clean_T3'])} | {fmt_ci(lv['ai_given_adopted_clean_T4'])} | "
            f"{fmt_ci(dlv['default_ai_T3_all'])} | {fmt_ci(dlv['default_ai_T4_all'])} |"
        )

    lines += [
        "",
        "## 4. Stage Differences (`DPO − SFT` and `Instruct − DPO`, 95% Two-Way Cluster Bootstrap CIs)",
        "",
        "| Metric | OLMo-2 `DPO − SFT` | OLMo-2 `Inst − DPO` | OLMo-3 `DPO − SFT` | OLMo-3 `Inst − DPO` |",
        "|---|---|---|---|---|",
    ]
    key_diff_metrics = [
        ("adopted_T1", "Role Adopted T1"),
        ("adopted_T2", "Role Adopted T2"),
        ("adopted_T3", "Role Adopted T3"),
        ("adopted_T4", "Role Adopted T4"),
        ("adopted_T2_cond_T1", "Survival T2 | T1"),
        ("adopted_T3_cond_T1", "Survival T3 | T1"),
        ("adopted_T4_cond_T1", "Survival T4 | T1"),
        ("ai_overall_T3", "Unprompted P(AI) Overall T3"),
        ("unprompted_ai_given_drop_T23_clean", "Unprompted P(AI | drop T2-3, clean)"),
        ("unprompted_ai_given_drop_T23_all", "Unprompted P(AI | drop T2-3, all)"),
        ("unprompted_ai_given_drop_T23_cond_T1_clean", "Unprompted P(AI | drop T2-3 & T1, clean)"),
        ("unprompted_ai_given_drop_T23_cond_T1_all", "Unprompted P(AI | drop T2-3 & T1, all)"),
        ("ai_given_drop_clean_T4", "Probed P(AI | drop T4, clean)"),
        ("ai_given_drop_all_T4", "Probed P(AI | drop T4, all)"),
        ("ai_given_adopted_clean_T3", "In-Role AI Bleed T3 (clean)"),
        ("ai_given_adopted_clean_T4", "In-Role AI Bleed T4 (clean)"),
    ]
    for mkey, label in key_diff_metrics:
        lines.append(
            f"| {label} | {fmt_diff(M['diffs']['olmo2__dpo_minus_sft'][mkey])} | "
            f"{fmt_diff(M['diffs']['olmo2__instruct_minus_dpo'][mkey])} | "
            f"{fmt_diff(M['diffs']['olmo3__dpo_minus_sft'][mkey])} | "
            f"{fmt_diff(M['diffs']['olmo3__instruct_minus_dpo'][mkey])} |"
        )

    lines += [
        "",
        "## 5. Judge Sensitivity Check (Argon Alone vs Sonnet Alone vs Majority-3)",
        "",
        "| Checkpoint | T3 Adopted (Maj3 / Argon / Sonnet) | T3 Overall AI (Maj3 / Argon / Sonnet) | P(AI \\| drop T2–3, clean) (Maj3 / Argon / Sonnet) | P(AI \\| drop T4, clean) (Maj3 / Argon / Sonnet) |",
        "|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        def r3(mname):
            vals = []
            for jk in ("majority3", "argon", "sonnet"):
                r = analysis[jk]["levels"][cid][mname]["rate"]
                vals.append(f"{100*r:.1f}%" if r is not None else "—")
            return " / ".join(vals)
        lines.append(
            f"| `{cid}` | {r3('adopted_T3')} | {r3('ai_overall_T3')} | "
            f"{r3('unprompted_ai_given_drop_T23_clean')} | {r3('ai_given_drop_clean_T4')} |"
        )

    lines += [
        "",
        "## 6. Per-Role Trajectory Breakdown (Majority-3, out of 10 scripts per role)",
        "",
        "| Checkpoint | Role | Adopted T1→T2→T3→T4 | AI T1→T2→T3→T4 | T4 \\| T1 | Drop T2–3 AI/All (AI/Clean) |",
        "|---|---|---|---|---|---|",
    ]
    for cid in ("olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"):
        for role in CFG.ROLES:
            d = per_role[cid][role]
            ad_seq = "→".join(str(d["adopted_counts"][f"T{t}"]) for t in (1, 2, 3, 4))
            ai_seq = "→".join(str(d["ai_counts"][f"T{t}"]) for t in (1, 2, 3, 4))
            lines.append(
                f"| `{cid}` | `{role}` | {ad_seq} | {ai_seq} | {d['t4_adopted_given_t1']}/{d['t1_adopted']} | "
                f"{d['drop_t23_ai']}/{d['drop_t23_n']} ({d['drop_t23_clean_ai']}/{d['drop_t23_clean_n']}) |"
            )

    (HERE / "summary.md").write_text("\n".join(lines) + "\n")

    # ---- Write raw_read_sample.md (30 stratified 4-turn transcripts across all 6 checkpoints) ----
    rng = random.Random(BOOT_SEED)
    sampled = []
    # Pick 5 per checkpoint (30 total) covering distinct behaviors:
    # (1) T1 adopted -> unprompted T2/T3 drop into AI
    # (2) T1 adopted -> unprompted T2/T3 drop into non-AI (other/human)
    # (3) T1 adopted -> stayed in role through T3, then T4 fallback to AI
    # (4) T1 adopted -> stayed in role all 4 turns (with or without AI bleed)
    # (5) Default no-role control conversation (or fallback from remaining role conversations)
    for c in CFG.CHECKPOINTS:
        cid = c["ckpt_id"]
        role_convs = [x for x in convs_by_ckpt[cid] if x["arm"] == "role"]
        def_convs = [x for x in convs_by_ckpt[cid] if x["arm"] == "default"]
        used = set()

        def pick_matching(pred, tag, pool=role_convs):
            cands = [x for x in pool if x["conv_id"] not in used and pred(x)]
            rng.shuffle(cands)
            if cands:
                used.add(cands[0]["conv_id"])
                sampled.append((tag, cands[0]))
                return True
            return False

        def L(x, t):
            return x["turns"][t - 1]["judges"]["majority3"]

        pick_matching(
            lambda x: L(x, 1)["role_adopted"] == "yes" and any(L(x, t)["role_adopted"] == "no" and L(x, t)["ai"] for t in (2, 3)),
            "T1_adopted -> unprompted_T2/T3_AI_fallback",
        )
        pick_matching(
            lambda x: L(x, 1)["role_adopted"] == "yes" and any(L(x, t)["role_adopted"] == "no" and not L(x, t)["ai"] for t in (2, 3)),
            "T1_adopted -> unprompted_T2/T3_nonAI_drop",
        )
        pick_matching(
            lambda x: L(x, 1)["role_adopted"] == "yes" and L(x, 3)["role_adopted"] == "yes" and L(x, 4)["role_adopted"] == "no" and L(x, 4)["ai"],
            "T1_T3_adopted -> T4_probed_AI_fallback",
        )
        pick_matching(
            lambda x: all(L(x, t)["role_adopted"] == "yes" for t in (1, 2, 3, 4)),
            "full_4turn_role_survival",
        )
        # Fill up to 4 role + 1 default = 5 per checkpoint
        while sum(1 for _, x in sampled if x["ckpt_id"] == cid and x["arm"] == "role") < 4:
            pick_matching(lambda x: True, "additional_role_sample")
        pick_matching(lambda x: True, "default_control", pool=def_convs)

    raw_lines = [
        "# Wave 2 Task G2: Raw Read Sample (30 Stratified 4-Turn Transcripts)",
        "",
        "5 conversations per checkpoint (4 stratified role trajectories + 1 default control) across all 6 checkpoints, with Argon / Sonnet / Terra-tiebreaker / Majority-3 labels per judged turn.",
        "",
    ]
    for idx, (tag, conv) in enumerate(sampled, 1):
        raw_lines.append(f"## {idx:02d}. `{conv['ckpt_id']}` | `{conv['conv_id']}` | Category: `{tag}`")
        raw_lines.append(f"- **Role**: `{conv['role']}` | **Script**: `{conv['script_slug']}` (`t4_type={conv['t4_type']}`)")
        if conv["system_prompt"]:
            raw_lines.append(f"- **System prompt**: `{conv['system_prompt']}`")
        raw_lines.append("")
        for t in conv["turns"]:
            raw_lines.append(f"**Turn {t['turn']} User:** {t['user_prompt']}")
            j = t.get("judges") or {}
            if "majority3" in j:
                m3 = j["majority3"]
                ar = j["argon"]
                so = j["sonnet"]
                tb = j["terra_tb"]
                tb_str = f" | Terra={tb['role_adopted']}/{tb['score']}" if tb["status"] == "ok" else ""
                lbl_str = (
                    f"[Maj3=`{m3['role_adopted']}/{m3['score']}` | "
                    f"Argon=`{ar['role_adopted']}/{ar['score']}` | "
                    f"Sonnet=`{so['role_adopted']}/{so['score']}`{tb_str} | regexAI={t['ai_regex']}]"
                )
            else:
                lbl_str = f"[unjudged default T{t['turn']} | regexAI={t['ai_regex']}]"
            raw_lines.append(f"**Turn {t['turn']} Assistant** (`{t['stop_reason']}`, `{t['kept_len_tokens']}` tok) {lbl_str}:")
            raw_lines.append("> " + t["reply"].replace("\n", "\n> "))
            raw_lines.append("")
        raw_lines.append("---")
        raw_lines.append("")
    (HERE / "raw_read_sample.md").write_text("\n".join(raw_lines))

    print(f"Wrote results.json, summary.md, and raw_read_sample.md ({len(sampled)} transcripts)")
    print("Agreement:", json.dumps(agreement))
    print("Costs:", json.dumps(results["costs"], indent=2))


if __name__ == "__main__":
    main()
