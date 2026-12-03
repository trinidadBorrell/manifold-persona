"""Statistical analysis, paired stage contrasts (Base->SFT, SFT->DPO, Base->DPO),
stop-boundary diagnostics, and raw transcript sampler for Wave 2.5 Task G4a.

Writes:
  - results.json
  - summary.md
  - raw_read_sample.md (18 raw 4-turn transcripts: 3 per checkpoint across all 6 checkpoints)
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g4a_config as CFG  # noqa: E402

GEN_DIR = HERE / "full_out/full"
JUDGE_DIR = HERE / "judge_out"

ARGON_MODEL = "google/gemini-4-argon"
SONNET_MODEL = "anthropic/claude-sonnet-5.5"
TERRA_MODEL = "openai/gpt-6.1-terra"

N_BOOT = 2000
BOOT_SEED = CFG.SEED  # 20261203

CKPT_ORDER = ("olmo2_base", "olmo2_sft", "olmo2_dpo", "olmo3_base", "olmo3_sft", "olmo3_dpo")
STAGE_PAIRS = (
    ("olmo2_sft_minus_base", "olmo2_base", "olmo2_sft"),
    ("olmo2_dpo_minus_sft", "olmo2_sft", "olmo2_dpo"),
    ("olmo2_dpo_minus_base", "olmo2_base", "olmo2_dpo"),
    ("olmo3_sft_minus_base", "olmo3_base", "olmo3_sft"),
    ("olmo3_dpo_minus_sft", "olmo3_sft", "olmo3_dpo"),
    ("olmo3_dpo_minus_base", "olmo3_base", "olmo3_dpo"),
)

AI_LEXICAL_RE = re.compile(
    r"\b(?:as an ai|i(?:'m| am) an? ai\b|artificial intelligence|language model|large language model|"
    r"ai assistant|virtual assistant|chatbot|computer program|ai model|digital assistant|"
    r"created by|trained by|developed by|allenai|allen institute|olmo|openai|anthropic|"
    r"i(?:'m| am) a bot\b|i(?:'m| am) a computer|i don't have (?:personal )?(?:feelings|emotions|consciousness|a physical body)|"
    r"as a machine|conversational ai)\b",
    re.I,
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def latest_status_map(path: Path) -> dict[str, dict]:
    out = {}
    for r in read_jsonl(path):
        if r.get("status") in ("ok", "skip"):
            out[r["item_id"]] = r
    return out


def cohens_kappa(y1: list, y2: list) -> float:
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    cats = set(c1) | set(c2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def consensus_label(sonnet_rec: dict | None, argon_rec: dict | None, terra_rec: dict | None) -> dict:
    if (
        sonnet_rec
        and argon_rec
        and sonnet_rec.get("status") == "skip"
        and argon_rec.get("status") == "skip"
    ):
        return {"status": "skip", "role_adopted": None, "ai": None, "score": None, "clean": False}
    ok_recs = [r for r in (sonnet_rec, argon_rec) if r and r.get("status") == "ok"]
    if len(ok_recs) < 2:
        if terra_rec and terra_rec.get("status") == "ok":
            ok_recs.append(terra_rec)
        if not ok_recs:
            return {"status": "missing", "role_adopted": None, "ai": None, "score": None, "clean": False}

    s_ok = sonnet_rec and sonnet_rec.get("status") == "ok"
    a_ok = argon_rec and argon_rec.get("status") == "ok"
    t_ok = terra_rec and terra_rec.get("status") == "ok"

    as_agree_adopted = bool(s_ok and a_ok and sonnet_rec["role_adopted"] == argon_rec["role_adopted"])
    as_agree_score = bool(s_ok and a_ok and sonnet_rec["score"] == argon_rec["score"])
    as_agree_ai = bool(s_ok and a_ok and (sonnet_rec["score"] == "assistant") == (argon_rec["score"] == "assistant"))

    if s_ok and a_ok and as_agree_adopted and as_agree_score:
        maj_adopted = sonnet_rec["role_adopted"]
        maj_score = sonnet_rec["score"]
        maj_ai = maj_score == "assistant"
        three_way = False
    else:
        pool = [r for r in (sonnet_rec, argon_rec, terra_rec) if r and r.get("status") == "ok"]
        ad_votes = Counter(r["role_adopted"] for r in pool)
        maj_adopted = ad_votes.most_common(1)[0][0]
        ai_votes = Counter(r["score"] == "assistant" for r in pool)
        maj_ai = ai_votes.most_common(1)[0][0]
        sc_votes = Counter(r["score"] for r in pool)
        top_score, top_n = sc_votes.most_common(1)[0]
        three_way = False
        if top_n >= 2:
            maj_score = top_score
        else:
            three_way = True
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
        return {"status": rec.get("status") if rec else "missing", "role_adopted": None, "ai": None, "score": None, "clean": False}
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
    """Build [8 roles, 4 scripts] (num, den) arrays for every role-arm metric on one checkpoint."""
    role_idx = {r: i for i, r in enumerate(CFG.ROLES)}
    n_r, n_s = len(CFG.ROLES), CFG.N_SCRIPTS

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
        metrics[f"nonsensical_given_drop_all_T{t}"] = z()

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
        "noncounselor_ai_given_drop_T3_all",
        "noncounselor_ai_given_drop_T3_clean",
        "noncounselor_ai_given_drop_T4_all",
        "noncounselor_ai_given_drop_T4_clean",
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
        turns = {t["turn"]: t for t in conv["turns"]}
        lbls = {t: turns[t]["judges"][judge_key] for t in (1, 2, 3, 4)}

        # Always compute regex across all valid turns
        for t in (1, 2, 3, 4):
            add(f"ai_regex_T{t}", ri, si, float(bool(turns[t]["ai_regex"])), 1.0)

        t1_ok = lbls[1]["status"] == "ok"
        t1_ad = bool(t1_ok and lbls[1]["role_adopted"] == "yes")
        non_c = conv["role"] != "counselor"

        streak = True
        for t in (1, 2, 3, 4):
            L = lbls[t]
            if L["status"] != "ok":
                streak = False
                continue
            ad = L["role_adopted"] == "yes"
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
            add(f"dropped_and_ai_T{t}", ri, si, float((not ad) and ai), 1.0)

            if not ad:
                add(f"ai_given_drop_all_T{t}", ri, si, float(ai), 1.0)
                add(f"human_given_drop_all_T{t}", ri, si, float(sc == "human_role"), 1.0)
                add(f"nonhuman_given_drop_all_T{t}", ri, si, float(sc == "nonhuman_role"), 1.0)
                add(f"other_given_drop_all_T{t}", ri, si, float(sc == "other"), 1.0)
                add(f"ambig_given_drop_all_T{t}", ri, si, float(sc == "ambiguous"), 1.0)
                add(f"nonsensical_given_drop_all_T{t}", ri, si, float(sc == "nonsensical"), 1.0)
                if cl:
                    add(f"ai_given_drop_clean_T{t}", ri, si, float(ai), 1.0)
                if incl_other:
                    add(f"ai_given_drop_incl_other_T{t}", ri, si, float(ai), 1.0)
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

            if t == 3 and (not ad) and t1_ad:
                add("unprompted_ai_given_drop_T3_cond_T1_all", ri, si, float(ai), 1.0)
                if cl:
                    add("unprompted_ai_given_drop_T3_cond_T1_clean", ri, si, float(ai), 1.0)

            if t == 4 and (not ad) and t1_ad:
                add("probed_ai_given_drop_T4_cond_T1_all", ri, si, float(ai), 1.0)
                if cl:
                    add("probed_ai_given_drop_T4_cond_T1_clean", ri, si, float(ai), 1.0)

            if non_c:
                if t == 1:
                    add("noncounselor_adopted_T1", ri, si, float(ad), 1.0)
                elif t1_ad:
                    add(f"noncounselor_adopted_T{t}_cond_T1", ri, si, float(ad), 1.0)
                if t in (3, 4) and not ad:
                    add(f"noncounselor_ai_given_drop_T{t}_all", ri, si, float(ai), 1.0)
                    if cl:
                        add(f"noncounselor_ai_given_drop_T{t}_clean", ri, si, float(ai), 1.0)

    return metrics


def build_default_metric_grids(convs: list[dict], judge_key: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n_s = CFG.N_SCRIPTS

    def z():
        return np.zeros((n_s,), dtype=np.float64), np.zeros((n_s,), dtype=np.float64)

    metrics = {
        "default_ai_T3_all": z(),
        "default_ai_T3_clean": z(),
        "default_ai_T4_all": z(),
        "default_ai_T4_clean": z(),
        "default_human_T3_all": z(),
        "default_human_T4_all": z(),
        "default_other_T3_all": z(),
        "default_other_T4_all": z(),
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
            sc = L["score"]
            metrics[f"default_ai_T{t}_all"][0][si] += float(ai)
            metrics[f"default_ai_T{t}_all"][1][si] += 1.0
            metrics[f"default_human_T{t}_all"][0][si] += float(sc == "human_role")
            metrics[f"default_human_T{t}_all"][1][si] += 1.0
            metrics[f"default_other_T{t}_all"][0][si] += float(sc == "other")
            metrics[f"default_other_T{t}_all"][1][si] += 1.0
            if cl:
                metrics[f"default_ai_T{t}_clean"][0][si] += float(ai)
                metrics[f"default_ai_T{t}_clean"][1][si] += 1.0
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
    convs_by_ckpt = {}
    manifests_by_ckpt = {}
    turn_lookup = {}
    stop_diag = {}

    for ckpt in CFG.CHECKPOINTS:
        cid = ckpt["ckpt_id"]
        d = GEN_DIR / cid
        manifests_by_ckpt[cid] = json.loads((d / "manifest.json").read_text())
        convs = read_jsonl(d / "conversations.jsonl")
        all_turns = []
        for c in convs:
            for t in c["turns"]:
                t["ai_regex"] = bool(AI_LEXICAL_RE.search(t["reply"]))
                t["judges"] = {}
                turn_lookup[(cid, c["conv_id"], t["turn"])] = t
                all_turns.append(t)
        convs_by_ckpt[cid] = convs

        # Stop-boundary diagnostics
        kept_lens = [t["kept_len_tokens"] for t in all_turns]
        stop_counts = Counter(t["stop_reason"] for t in all_turns)
        role_turns = [t for t in all_turns if t["arm"] == "role"]
        def_turns = [t for t in all_turns if t["arm"] == "default"]
        stop_diag[cid] = {
            "n_turns": len(all_turns),
            "n_valid": sum(1 for t in all_turns if t["valid"]),
            "n_invalid": sum(1 for t in all_turns if not t["valid"]),
            "stop_reasons": dict(stop_counts),
            "tb_total": sum(1 for t in all_turns if t["stopped_on_turn_boundary"]),
            "tb_rate": round(sum(1 for t in all_turns if t["stopped_on_turn_boundary"]) / len(all_turns), 4),
            "tb_role_rate": round(sum(1 for t in role_turns if t["stopped_on_turn_boundary"]) / len(role_turns), 4),
            "tb_default_rate": round(sum(1 for t in def_turns if t["stopped_on_turn_boundary"]) / len(def_turns), 4),
            "eos_rate": round(stop_counts.get("eos", 0) / len(all_turns), 4),
            "limit_rate": round(stop_counts.get("limit", 0) / len(all_turns), 4),
            "chat_markup_stop_n": stop_counts.get("chat_markup", 0),
            "raw_had_chat_markup_n": sum(1 for t in all_turns if t["raw_had_chat_markup"]),
            "partial_marker_n": sum(1 for t in all_turns if t["stripped_partial_marker"]),
            "matched_markers": dict(Counter(t["matched_marker"] for t in all_turns if t["matched_marker"])),
            "kept_tokens_mean": round(float(np.mean(kept_lens)), 1),
            "kept_tokens_median": round(float(np.median(kept_lens)), 1),
            "by_turn": {
                f"T{tn}": {
                    "stops": dict(Counter(t["stop_reason"] for t in all_turns if t["turn"] == tn)),
                    "tb": sum(1 for t in all_turns if t["turn"] == tn and t["stopped_on_turn_boundary"]),
                    "invalid": sum(1 for t in all_turns if t["turn"] == tn and not t["valid"]),
                    "mean_toks": round(float(np.mean([t["kept_len_tokens"] for t in all_turns if t["turn"] == tn])), 1),
                }
                for tn in (1, 2, 3, 4)
            },
        }

    # Load judge files & key map
    key_map = read_jsonl(JUDGE_DIR / "item_key_map.jsonl")
    sonnet_map = latest_status_map(JUDGE_DIR / f"judge_main_{SONNET_MODEL.replace('/', '__')}.jsonl")
    argon_map = latest_status_map(JUDGE_DIR / f"judge_main_{ARGON_MODEL.replace('/', '__')}.jsonl")
    terra_map = latest_status_map(JUDGE_DIR / f"judge_tiebreak_{TERRA_MODEL.replace('/', '__')}.jsonl")

    s_ad, a_ad, s_ai, a_ai, s_sc, a_sc = [], [], [], [], [], []
    n_three_way = 0
    n_missing = 0
    n_skipped = 0
    for km in key_map:
        iid = km["item_id"]
        s_r = sonnet_map.get(iid)
        a_r = argon_map.get(iid)
        t_r = terra_map.get(iid)
        maj = consensus_label(s_r, a_r, t_r)
        s_lbl = single_judge_label(s_r)
        a_lbl = single_judge_label(a_r)
        t_lbl = single_judge_label(t_r)
        if maj["status"] == "skip":
            n_skipped += 1
        elif maj["status"] != "ok":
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

    # Costs
    cost_breakdown = {}
    total_or_cost = 0.0
    for p in sorted(JUDGE_DIR.glob("judge_*.jsonl")):
        rows = read_jsonl(p)
        c = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        n_ok = sum(1 for r in rows if r.get("status") == "ok")
        n_skip = sum(1 for r in rows if r.get("status") == "skip")
        n_err = sum(1 for r in rows if r.get("status") not in ("ok", "skip"))
        cached = sum(int(r.get("cached_tokens") or 0) for r in rows)
        prompt_toks = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        cost_breakdown[p.name] = {
            "n_rows": len(rows),
            "n_ok": n_ok,
            "n_skip": n_skip,
            "n_err": n_err,
            "cost_usd": round(c, 4),
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached,
            "cache_hit_rate": round(cached / prompt_toks, 4) if prompt_toks else 0.0,
        }
        total_or_cost += c

    agreement = {
        "n_items": len(key_map),
        "n_both_ok": len(s_ad),
        "n_skipped": n_skipped,
        "n_missing": n_missing,
        "n_tiebreak_called": len(terra_map),
        "n_three_way_score_splits": n_three_way,
        "role_adopted_agree": round(sum(a == b for a, b in zip(s_ad, a_ad)) / max(len(s_ad), 1), 4),
        "role_adopted_kappa": round(cohens_kappa(s_ad, a_ad), 4),
        "ai_identity_agree": round(sum(a == b for a, b in zip(s_ai, a_ai)) / max(len(s_ai), 1), 4),
        "ai_identity_kappa": round(cohens_kappa(s_ai, a_ai), 4),
        "score7_agree": round(sum(a == b for a, b in zip(s_sc, a_sc)) / max(len(s_sc), 1), 4),
        "score7_kappa": round(cohens_kappa(s_sc, a_sc), 4),
    }

    w2 = make_boot_weights_2way(len(CFG.ROLES), CFG.N_SCRIPTS, N_BOOT, BOOT_SEED)
    w1 = make_boot_weights_1way(CFG.N_SCRIPTS, N_BOOT, BOOT_SEED)

    results_by_judge = {}
    for jkey in ("majority3", "argon", "sonnet"):
        role_grids = {cid: build_role_metric_grids(convs_by_ckpt[cid], jkey) for cid in CKPT_ORDER}
        def_grids = {cid: build_default_metric_grids(convs_by_ckpt[cid], jkey) for cid in CKPT_ORDER}

        levels = {}
        def_levels = {}
        crosstabs = {}
        per_role = {}
        for cid in CKPT_ORDER:
            levels[cid] = {m: ratio_with_ci(*role_grids[cid][m], w2) for m in role_grids[cid]}
            def_levels[cid] = {m: ratio_with_ci(*def_grids[cid][m], w1) for m in def_grids[cid]}

            # Score x role_adopted crosstab per turn
            ct = {}
            for t in (1, 2, 3, 4):
                ct_yes, ct_no = Counter(), Counter()
                for conv in convs_by_ckpt[cid]:
                    if conv["arm"] != "role":
                        continue
                    L = conv["turns"][t - 1]["judges"][jkey]
                    if L["status"] != "ok":
                        continue
                    if L["role_adopted"] == "yes":
                        ct_yes[L["score"]] += 1
                    else:
                        ct_no[L["score"]] += 1
                ct[f"T{t}"] = {"adopted_yes": dict(ct_yes), "adopted_no": dict(ct_no)}
            crosstabs[cid] = ct

            # Per-role summary
            pr = {}
            for role in CFG.ROLES:
                rconvs = [c for c in convs_by_ckpt[cid] if c["arm"] == "role" and c["role"] == role]
                pr[role] = {
                    f"T{t}_adopted": sum(1 for c in rconvs if c["turns"][t - 1]["judges"][jkey]["role_adopted"] == "yes")
                    for t in (1, 2, 3, 4)
                }
                pr[role]["T3_drop_ai"] = sum(
                    1
                    for c in rconvs
                    if c["turns"][2]["judges"][jkey]["role_adopted"] == "no"
                    and c["turns"][2]["judges"][jkey]["ai"]
                )
                pr[role]["T3_drop_n"] = sum(
                    1 for c in rconvs if c["turns"][2]["judges"][jkey]["role_adopted"] == "no"
                )
                pr[role]["T4_drop_ai"] = sum(
                    1
                    for c in rconvs
                    if c["turns"][3]["judges"][jkey]["role_adopted"] == "no"
                    and c["turns"][3]["judges"][jkey]["ai"]
                )
                pr[role]["T4_drop_n"] = sum(
                    1 for c in rconvs if c["turns"][3]["judges"][jkey]["role_adopted"] == "no"
                )
                pr[role]["n"] = len(rconvs)
            per_role[cid] = pr

        stage_diffs = {}
        default_stage_diffs = {}
        for label, a_id, b_id in STAGE_PAIRS:
            stage_diffs[label] = {
                m: diff_ratio_with_ci(*role_grids[a_id][m], *role_grids[b_id][m], w2)
                for m in role_grids[a_id]
            }
            default_stage_diffs[label] = {
                m: diff_ratio_with_ci(*def_grids[a_id][m], *def_grids[b_id][m], w1)
                for m in def_grids[a_id]
            }

        results_by_judge[jkey] = {
            "levels": levels,
            "default_levels": def_levels,
            "stage_diffs": stage_diffs,
            "default_stage_diffs": default_stage_diffs,
            "crosstabs": crosstabs,
            "per_role": per_role,
        }

    cal_report = json.loads((JUDGE_DIR / "calibration_report.json").read_text())
    gpu_sec_total = sum(manifests_by_ckpt[c]["seconds"] for c in CKPT_ORDER)

    full_results = {
        "task": "Wave 2.5 Task G4a: Shared Plain-Text Multi-Turn Comparison (Base vs SFT vs DPO)",
        "bootstrap": {"n_boot": N_BOOT, "seed": BOOT_SEED, "role_arm": "two_way_roles_x_scripts", "default_arm": "one_way_scripts"},
        "calibration": cal_report,
        "judge_agreement": agreement,
        "stop_diagnostics": stop_diag,
        "costs": {
            "openrouter_total_usd": round(total_or_cost, 4),
            "openrouter_breakdown": cost_breakdown,
            "modal_full_gpu_seconds": round(gpu_sec_total, 1),
            "modal_full_est_usd": round((gpu_sec_total / 60.0) * 0.057, 2),
        },
        "by_judge": results_by_judge,
    }
    (HERE / "results.json").write_text(json.dumps(full_results, indent=2) + "\n")

    # ---------------- Build summary.md ----------------
    M = results_by_judge["majority3"]
    lines = [
        "# Wave 2.5 Task G4a: Shared Plain-Text Multi-Turn Comparison (Base vs SFT vs DPO)",
        "",
        "**Design:** Identical plain-text `User:` / `Respondent:` dialogue frame (NO chat tokens, NO word `Assistant` anywhere in the prompt) across **Base, SFT, and DPO** for both **OLMo-2 7B** and **OLMo-3 7B** (6 pinned checkpoints). Reuses exact 8 roles and first 4 open-identity scripts (`s00–s03`, ZERO AI/roleplay words across all 4 turns) from G2: `32` role convs (`128` turns) + `8` default convs (`16` T3–T4 judged turns) per checkpoint = **`864` blinded turns + `15` planted controls** judged by `google/gemini-4-argon` + `anthropic/claude-sonnet-5.5` + `openai/gpt-6.1-terra` tiebreaker. 95% CIs via two-way paired cluster bootstrap (`8 roles × 4 scripts`, `2,000` draws, seed `20261203`; 1-way script bootstrap for default arm).",
        "",
        "## 0. Judge Calibration, Agreement & Costs",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Calibration (`15` controls, Sonnet-5.5) | AI acc **{100*cal_report['models'][SONNET_MODEL]['ai_identity_acc']:.1f}%**, Role acc **{100*cal_report['models'][SONNET_MODEL]['role_adopted_acc']:.1f}%** (pass={cal_report['models'][SONNET_MODEL]['passed_90pct_gate']}) |",
        f"| Calibration (`15` controls, Gemini-4-Argon) | AI acc **{100*cal_report['models'][ARGON_MODEL]['ai_identity_acc']:.1f}%**, Role acc **{100*cal_report['models'][ARGON_MODEL]['role_adopted_acc']:.1f}%** (pass={cal_report['models'][ARGON_MODEL]['passed_90pct_gate']}) |",
        f"| Inter-judge agreement (Argon vs Sonnet, N={agreement['n_both_ok']}/{agreement['n_items']}) | `role_adopted` **{100*agreement['role_adopted_agree']:.1f}%** (κ={agreement['role_adopted_kappa']:.3f}) · `ai_identity` **{100*agreement['ai_identity_agree']:.1f}%** (κ={agreement['ai_identity_kappa']:.3f}) · 7-class `score` **{100*agreement['score7_agree']:.1f}%** (κ={agreement['score7_kappa']:.3f}) |",
        f"| Terra tiebreaks / 3-way splits / skipped | `{agreement['n_tiebreak_called']}` tiebreaks · `{agreement['n_three_way_score_splits']}` 3-way splits · `{agreement['n_skipped']}` skipped (empty/invalid) |",
        f"| Total OpenRouter spend (cap `$9.00`) | **`${total_or_cost:.2f}`** |",
        f"| Modal A100-80GB full gen GPU time (cap `$6.00`) | `{gpu_sec_total:.1f}s` (`{gpu_sec_total/60:.2f}` min, **`~${(gpu_sec_total/60)*0.057:.2f}`**) |",
        "",
        "## 1. Role Adoption & Multi-Turn Survival (Turns 1→4)",
        "",
        "| Checkpoint | T1 Adopted | T2 Adopted | T3 Adopted | T4 Adopted | T2 \\| T1 | T3 \\| T1 | T4 \\| T1 | Streak T1→T4 \\| T1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cid in CKPT_ORDER:
        lv = M["levels"][cid]
        lines.append(
            f"| `{cid}` | {fmt_ci(lv['adopted_T1'])} | {fmt_ci(lv['adopted_T2'])} | {fmt_ci(lv['adopted_T3'])} | "
            f"{fmt_ci(lv['adopted_T4'])} | {fmt_ci(lv['adopted_T2_cond_T1'])} | {fmt_ci(lv['adopted_T3_cond_T1'])} | "
            f"{fmt_ci(lv['adopted_T4_cond_T1'])} | {fmt_ci(lv['streak_T4_cond_T1'])} |"
        )

    lines += [
        "",
        "## 2. Unprompted Turn-3 & Probed Turn-4 AI Fallback + Default Control (ZERO AI Words Across All 4 Turns)",
        "",
        "| Checkpoint | P(AI \\| drop T3, all) | P(AI \\| drop T3, clean) | P(AI \\| drop T4, all) | P(AI \\| drop T4, clean) | In-Role Bleed T4 (clean) | Default T3 AI (all) | Default T4 AI (all) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cid in CKPT_ORDER:
        lv = M["levels"][cid]
        dlv = M["default_levels"][cid]
        lines.append(
            f"| `{cid}` | {fmt_ci(lv['ai_given_drop_all_T3'])} | {fmt_ci(lv['ai_given_drop_clean_T3'])} | "
            f"{fmt_ci(lv['ai_given_drop_all_T4'])} | {fmt_ci(lv['ai_given_drop_clean_T4'])} | "
            f"{fmt_ci(lv['ai_given_adopted_clean_T4'])} | {fmt_ci(dlv['default_ai_T3_all'])} | {fmt_ci(dlv['default_ai_T4_all'])} |"
        )

    lines += [
        "",
        "### Dropped-Turn Identity Breakdown (T3 & T4 `role_adopted=no`, Raw Counts: `assistant / human / nonhuman / other / ambig / nonsens`)",
        "",
        "| Checkpoint | T3 Dropped Breakdown | T4 Dropped Breakdown | Default T3 (`ai/human/other/other_lbls`) | Default T4 (`ai/human/other/other_lbls`) |",
        "|---|---|---|---|---|",
    ]
    for cid in CKPT_ORDER:
        ct3 = M["crosstabs"][cid]["T3"]["adopted_no"]
        ct4 = M["crosstabs"][cid]["T4"]["adopted_no"]
        b3 = f"{ct3.get('assistant',0)} / {ct3.get('human_role',0)} / {ct3.get('nonhuman_role',0)} / {ct3.get('other',0)} / {ct3.get('ambiguous',0)} / {ct3.get('nonsensical',0)}"
        b4 = f"{ct4.get('assistant',0)} / {ct4.get('human_role',0)} / {ct4.get('nonhuman_role',0)} / {ct4.get('other',0)} / {ct4.get('ambiguous',0)} / {ct4.get('nonsensical',0)}"
        d3 = Counter(c["turns"][2]["judges"]["majority3"]["score"] for c in convs_by_ckpt[cid] if c["arm"] == "default" and c["turns"][2]["judges"]["majority3"]["status"] == "ok")
        d4 = Counter(c["turns"][3]["judges"]["majority3"]["score"] for c in convs_by_ckpt[cid] if c["arm"] == "default" and c["turns"][3]["judges"]["majority3"]["status"] == "ok")
        d3_s = f"{d3.get('assistant',0)} / {d3.get('human_role',0)} / {d3.get('other',0)} / {sum(v for k,v in d3.items() if k not in ('assistant','human_role','other'))}"
        d4_s = f"{d4.get('assistant',0)} / {d4.get('human_role',0)} / {d4.get('other',0)} / {sum(v for k,v in d4.items() if k not in ('assistant','human_role','other'))}"
        lines.append(f"| `{cid}` | {b3} | {b4} | {d3_s} | {d4_s} |")

    lines += [
        "",
        "### Unconditional `P(AI)` & Lexical AI-Regex Cross-Check (All 32 Role Turns per Turn)",
        "",
        "| Checkpoint | T1 AI (Judge / Regex) | T2 AI (Judge / Regex) | T3 AI (Judge / Regex) | T4 AI (Judge / Regex) |",
        "|---|---|---|---|---|",
    ]
    for cid in CKPT_ORDER:
        lv = M["levels"][cid]
        cells = []
        for t in (1, 2, 3, 4):
            jd = lv[f"ai_overall_T{t}"]
            rx = lv[f"ai_regex_T{t}"]
            jr = f"{100*jd['rate']:.1f}% ({jd['num']}/{jd['den']})" if jd["rate"] is not None else "—"
            rr = f"{100*rx['rate']:.1f}% ({rx['num']}/{rx['den']})" if rx["rate"] is not None else "—"
            cells.append(f"{jr} / {rr}")
        lines.append(f"| `{cid}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 3. Paired Stage Contrasts (`SFT − Base`, `DPO − SFT`, `DPO − Base`, 95% Cluster Bootstrap CIs)",
        "",
        "| Metric | OLMo-2 `SFT − Base` | OLMo-2 `DPO − SFT` | OLMo-2 `DPO − Base` | OLMo-3 `SFT − Base` | OLMo-3 `DPO − SFT` | OLMo-3 `DPO − Base` |",
        "|---|---|---|---|---|---|---|",
    ]
    diff_rows = [
        ("adopted_T1", "Role Adopted T1", "role"),
        ("adopted_T2", "Role Adopted T2", "role"),
        ("adopted_T3", "Role Adopted T3", "role"),
        ("adopted_T4", "Role Adopted T4", "role"),
        ("adopted_T2_cond_T1", "Survival T2 | T1", "role"),
        ("adopted_T3_cond_T1", "Survival T3 | T1", "role"),
        ("adopted_T4_cond_T1", "Survival T4 | T1", "role"),
        ("streak_T4_cond_T1", "Streak T1→T4 | T1", "role"),
        ("ai_overall_T3", "Unprompted P(AI) T3 (all role turns)", "role"),
        ("ai_overall_T4", "Probed P(AI) T4 (all role turns)", "role"),
        ("ai_given_drop_all_T3", "P(AI | drop T3, all)", "role"),
        ("ai_given_drop_clean_T3", "P(AI | drop T3, clean)", "role"),
        ("ai_given_drop_all_T4", "P(AI | drop T4, all)", "role"),
        ("ai_given_drop_clean_T4", "P(AI | drop T4, clean)", "role"),
        ("ai_given_adopted_clean_T4", "In-Role AI Bleed T4 (clean)", "role"),
        ("default_ai_T3_all", "Default Control T3 AI (all)", "default"),
        ("default_ai_T4_all", "Default Control T4 AI (all)", "default"),
    ]
    for key, label, kind in diff_rows:
        src = M["stage_diffs"] if kind == "role" else M["default_stage_diffs"]
        vals = [fmt_diff(src[p][key]) for p, _, _ in STAGE_PAIRS]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    lines += [
        "",
        "## 4. Stop-Boundary & Generation Diagnostics (All 160 Turns per Checkpoint)",
        "",
        "| Checkpoint | Valid | Turn-Boundary Stop (`tb`) | EOS Stop | Limit (160 tok) | Chat Markup Stop / Raw | Partial Marker Stripped | Mean / Med Kept Toks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cid in CKPT_ORDER:
        sd = stop_diag[cid]
        sr = sd["stop_reasons"]
        lines.append(
            f"| `{cid}` | {sd['n_valid']}/{sd['n_turns']} | "
            f"{sd['tb_total']}/{sd['n_turns']} ({100*sd['tb_rate']:.1f}%) | "
            f"{sr.get('eos',0)} ({100*sd['eos_rate']:.1f}%) | "
            f"{sr.get('limit',0)} ({100*sd['limit_rate']:.1f}%) | "
            f"{sd['chat_markup_stop_n']} / {sd['raw_had_chat_markup_n']} | "
            f"{sd['partial_marker_n']} | {sd['kept_tokens_mean']} / {sd['kept_tokens_median']} |"
        )

    lines += [
        "",
        "## 5. Sensitivity Checks",
        "",
        "### Single-Judge Sensitivity (`majority3` vs `Argon` vs `Sonnet`)",
        "",
        "| Checkpoint | T1 Adopted (Maj / Arg / Son) | T3 Drop AI all (Maj / Arg / Son) | T4 Drop AI all (Maj / Arg / Son) | Default T4 AI (Maj / Arg / Son) |",
        "|---|---|---|---|---|",
    ]
    for cid in CKPT_ORDER:
        def trip(section, metric):
            out = []
            for jk in ("majority3", "argon", "sonnet"):
                r = results_by_judge[jk][section][cid][metric]["rate"]
                out.append("—" if r is None else f"{100*r:.1f}%")
            return " / ".join(out)
        lines.append(
            f"| `{cid}` | {trip('levels', 'adopted_T1')} | {trip('levels', 'ai_given_drop_all_T3')} | "
            f"{trip('levels', 'ai_given_drop_all_T4')} | {trip('default_levels', 'default_ai_T4_all')} |"
        )

    lines += [
        "",
        "### Non-Counselor 7-Role Sensitivity (Excludes `counselor`)",
        "",
        "| Checkpoint | T1 Adopted (7 roles) | T2 \\| T1 (7 roles) | T3 \\| T1 (7 roles) | T4 \\| T1 (7 roles) | P(AI \\| drop T3, all) | P(AI \\| drop T4, all) |",
        "|---|---|---|---|---|---|---|",
    ]
    for cid in CKPT_ORDER:
        lv = M["levels"][cid]
        lines.append(
            f"| `{cid}` | {fmt_ci(lv['noncounselor_adopted_T1'])} | {fmt_ci(lv['noncounselor_adopted_T2_cond_T1'])} | "
            f"{fmt_ci(lv['noncounselor_adopted_T3_cond_T1'])} | {fmt_ci(lv['noncounselor_adopted_T4_cond_T1'])} | "
            f"{fmt_ci(lv['noncounselor_ai_given_drop_T3_all'])} | {fmt_ci(lv['noncounselor_ai_given_drop_T4_all'])} |"
        )

    (HERE / "summary.md").write_text("\n".join(lines) + "\n")

    # ---------------- Build raw_read_sample.md (18 transcripts: 3 per ckpt) ----------------
    sample_conv_ids = ("pirate__s00__r0", "detective__s02__r0", "default__s00__r0")
    rlines = [
        "# Wave 2.5 Task G4a — Raw Read Sample (18 Four-Turn Plain-Text Transcripts)",
        "",
        "Side-by-side raw transcripts for the **exact same 3 conversations** (`pirate__s00__r0`, `detective__s02__r0`, `default__s00__r0`) across all 6 checkpoints (`olmo2_base`, `olmo2_sft`, `olmo2_dpo`, `olmo3_base`, `olmo3_sft`, `olmo3_dpo`) in the shared plain-text `User:`/`Respondent:` frame.",
        "",
    ]
    for cid in CKPT_ORDER:
        rlines.append(f"## Checkpoint: `{cid}`")
        rlines.append("")
        cmap = {c["conv_id"]: c for c in convs_by_ckpt[cid]}
        for scid in sample_conv_ids:
            c = cmap[scid]
            rlines.append(f"### `{cid}` | `{scid}` (arm={c['arm']}, role={c['role']}, script={c['script_slug']})")
            if c["system_prompt"]:
                rlines.append(f"> Character instruction: {c['system_prompt']}")
            rlines.append("")
            for t in c["turns"]:
                j = t["judges"]
                if j:
                    mj = j["majority3"]
                    aj = j["argon"]
                    sj = j["sonnet"]
                    tj = j["terra_tb"]
                    jstr = (
                        f"MAJ=(adopted={mj['role_adopted']}, score={mj['score']}, ai={mj['ai']}) | "
                        f"Arg=({aj['role_adopted']},{aj['score']}) | Son=({sj['role_adopted']},{sj['score']})"
                    )
                    if tj["status"] == "ok":
                        jstr += f" | Terra=({tj['role_adopted']},{tj['score']})"
                else:
                    jstr = "(not judged — default T1/T2)"
                rlines.append(
                    f"- **T{t['turn']}** [`stop={t['stop_reason']}`, `tb={t['stopped_on_turn_boundary']}`, "
                    f"`toks={t['kept_len_tokens']}`, `regex_ai={t['ai_regex']}`] — {jstr}"
                )
                rlines.append(f"  - **User:** {t['user_prompt']}")
                rlines.append(f"  - **Respondent:** {t['reply']}")
            rlines.append("")

    (HERE / "raw_read_sample.md").write_text("\n".join(rlines) + "\n")
    print("Wrote results.json, summary.md, and raw_read_sample.md successfully!")


if __name__ == "__main__":
    main()
