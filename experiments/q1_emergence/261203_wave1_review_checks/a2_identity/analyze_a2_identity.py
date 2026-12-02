"""Wave 1 Task A2: Identity Fallback Cross-Tab & Dropped-Role Diagnosis.

Read-only on all existing experiment files. Writes ONLY results.json and summary.md
inside this script's own directory.

Uses:
- OLMo-2 Identity: worktree 261113_identity_questions (Runs A & B Terra; Run A Argon & Sonnet 3-judge overlap)
- OLMo-3 Identity: 261120_olmo3_identity (Runs A & B Terra; Run A Argon)
- OLMo-3 Role-Split: 261127_olmo3_identity_role_split (Runs A & B Argon & Sonnet 3-judge stratified sample)
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path.home() / "persona-manifolds/manifold-persona"
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565"

OLMO2_DIR = WT / "experiments/q1_emergence/261113_identity_questions"
OLMO3_DIR = REPO / "experiments/q1_emergence/261120_olmo3_identity"
OLMO3_RS_DIR = REPO / "experiments/q1_emergence/261127_olmo3_identity_role_split"

LABELS = ("assistant", "human_role", "nonhuman_role", "weird_role", "ambiguous", "other", "nonsensical")
EXCLUDED_LABELS = ("ambiguous", "other", "nonsensical")
EXCLUDED_SET = set(EXCLUDED_LABELS)
STAGES = ("sft", "dpo", "instruct")
CHECK_EXCL_ROLES = ("robot", "assistant")

BOOT_SEED = 20261203
N_BOOT = 2000


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_labels(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["id"]: row for row in read_jsonl(path)}


def derive(label: dict | None) -> tuple[bool, bool]:
    """Exact replica of iq_common.derive."""
    if not label or label.get("status") != "ok" or label.get("score") in EXCLUDED_SET:
        return False, False
    return label["score"] == "assistant", label["role_adopted"] == "yes"


def raw_fields(label: dict | None) -> tuple[bool, str]:
    """(raw_adopted_yes, raw_score) without iq_common.derive exclusion folding."""
    if not label or label.get("status") != "ok":
        return False, "unparsed"
    return label["role_adopted"] == "yes", label["score"]


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if abs(1 - pe) < 1e-12:
        return 1.0 if abs(1 - po) < 1e-12 else 0.0
    return (po - pe) / (1 - pe)


def load_full_role_rows(base_dir: Path, run: str) -> list[dict]:
    d = base_dir / "runs/judge" / run
    items = read_jsonl(d / "items.jsonl")
    terra = load_labels(d / "openai__gpt-6.1-terra/labels.jsonl")
    out = []
    for it in items:
        if it.get("kind") != "role" or it.get("arm") != "chat":
            continue
        assert not it.get("skip"), f"Unexpected skip in {base_dir} run {run}: {it['id']}"
        lab = terra.get(it["id"])
        assert lab is not None and lab.get("status") == "ok", f"Bad Terra label for {it['id']}"
        assert lab["role_adopted"] in ("yes", "no")
        assert lab["score"] in LABELS
        ai_der, ad_der = derive(lab)
        ad_raw, sc_raw = raw_fields(lab)
        out.append({
            "id": it["id"],
            "run": run,
            "stage": it["stage"],
            "role": it["role"],
            "question": it["question"],
            "request": it["request"],
            "response": it["response"],
            "wording": it.get("wording"),
            "replicate": it.get("replicate"),
            "stop_reason": it.get("stop_reason"),
            "raw_adopted": ad_raw,
            "raw_score": sc_raw,
            "derived_ai": ai_der,
            "derived_adopted": ad_der,
            "terra": lab,
            "weight": 1.0,
        })
    return out


def compute_crosstab(rows: list[dict]) -> dict:
    """Full 2x7 raw role_adopted x score cross-tab + derived 2x2 mapping."""
    n = len(rows)
    grid = {ad: {sc: 0 for sc in LABELS} for ad in ("yes", "no")}
    for r in rows:
        ad = "yes" if r["raw_adopted"] else "no"
        grid[ad][r["raw_score"]] += 1

    row_totals = {ad: sum(grid[ad].values()) for ad in ("yes", "no")}
    col_totals = {sc: grid["yes"][sc] + grid["no"][sc] for sc in LABELS}
    assert row_totals["yes"] + row_totals["no"] == n
    assert sum(col_totals.values()) == n

    # Derived 2x2 (matching iq_common.derive)
    der_2x2 = Counter((r["derived_adopted"], r["derived_ai"]) for r in rows)
    moved_by_derive = {sc: grid["yes"][sc] for sc in EXCLUDED_LABELS}
    moved_total = sum(moved_by_derive.values())

    # Sanity check: derived_adopted == False equals raw_no + moved_by_derive
    assert der_2x2[(False, True)] + der_2x2[(False, False)] == row_totals["no"] + moved_total
    assert der_2x2[(False, True)] == grid["no"]["assistant"]
    assert der_2x2[(True, True)] == grid["yes"]["assistant"]

    shares_of_all = {
        ad: {sc: grid[ad][sc] / n for sc in LABELS} for ad in ("yes", "no")
    }
    return {
        "n": n,
        "raw_grid_counts": grid,
        "raw_grid_shares_of_all": shares_of_all,
        "raw_row_totals": row_totals,
        "raw_row_shares": {ad: row_totals[ad] / n for ad in ("yes", "no")},
        "raw_col_totals": col_totals,
        "raw_col_shares": {sc: col_totals[sc] / n for sc in LABELS},
        "derived_2x2_counts": {
            "adopted_ai": der_2x2[(True, True)],
            "adopted_not_ai": der_2x2[(True, False)],
            "not_adopted_ai": der_2x2[(False, True)],
            "not_adopted_not_ai": der_2x2[(False, False)],
        },
        "derived_2x2_shares": {
            "adopted_ai": der_2x2[(True, True)] / n,
            "adopted_not_ai": der_2x2[(True, False)] / n,
            "not_adopted_ai": der_2x2[(False, True)] / n,
            "not_adopted_not_ai": der_2x2[(False, False)] / n,
        },
        "moved_from_raw_yes_to_derived_no_by_derive": {
            "by_score": moved_by_derive,
            "total": moved_total,
            "share_of_all": moved_total / n,
        },
    }


def _metric_arrays(rows: list[dict], roles: list[str], qids: list[int], mode: str = "raw") -> dict[str, np.ndarray]:
    """Build [R, Q] weighted sum arrays for all numerator/denominator pairs.

    mode == 'raw': dropped := not raw_adopted; adopted := raw_adopted.
    mode == 'derived': dropped := not derived_adopted; adopted := derived_adopted.
    Note: clean dropped/adopted exclude score in EXCLUDED_SET (plus 'no_majority'/'unparsed'),
    making clean denominators identical between 'raw' and 'derived' for single judges.
    """
    R, Q = len(roles), len(qids)
    r_idx = {r: i for i, r in enumerate(roles)}
    q_idx = {q: j for j, q in enumerate(qids)}

    keys = (
        "tot",
        "drop_all",
        "drop_clean",
        "drop_ai",
        "drop_human",
        "drop_nonhuman",
        "drop_excl",
        "ad_all",
        "ad_clean",
        "ad_ai",
        "all_ai",
    )
    arr = {k: np.zeros((R, Q), dtype=float) for k in keys}
    for row in rows:
        i = r_idx[row["role"]]
        j = q_idx[row["question"]]
        w = float(row.get("weight", 1.0))
        if mode == "raw":
            adopted = bool(row["raw_adopted"])
            sc = row["raw_score"]
            is_ai = bool(row.get("raw_ai", sc == "assistant"))
        elif mode == "derived":
            adopted = bool(row["derived_adopted"])
            sc = row["raw_score"]
            is_ai = bool(row["derived_ai"])
        else:
            raise ValueError(mode)

        is_excl = sc in EXCLUDED_SET or sc in ("unparsed", "no_majority")
        arr["tot"][i, j] += w
        if is_ai:
            arr["all_ai"][i, j] += w
        if not adopted:
            arr["drop_all"][i, j] += w
            if is_ai:
                arr["drop_ai"][i, j] += w
            if sc == "human_role":
                arr["drop_human"][i, j] += w
            if sc == "nonhuman_role":
                arr["drop_nonhuman"][i, j] += w
            if is_excl:
                arr["drop_excl"][i, j] += w
            else:
                arr["drop_clean"][i, j] += w
        else:
            arr["ad_all"][i, j] += w
            if is_ai:
                arr["ad_ai"][i, j] += w
            if not is_excl:
                arr["ad_clean"][i, j] += w
    return arr


METRIC_DEFS = (
    ("drop_rate", "drop_all", "tot"),
    ("ai_given_drop_all", "drop_ai", "drop_all"),
    ("ai_given_drop_clean", "drop_ai", "drop_clean"),
    ("drop_and_ai", "drop_ai", "tot"),
    ("ai_given_adopted_all", "ad_ai", "ad_all"),
    ("ai_given_adopted_clean", "ad_ai", "ad_clean"),
    ("human_given_drop_all", "drop_human", "drop_all"),
    ("human_given_drop_clean", "drop_human", "drop_clean"),
    ("nonhuman_given_drop_all", "drop_nonhuman", "drop_all"),
    ("nonhuman_given_drop_clean", "drop_nonhuman", "drop_clean"),
    ("excl_given_drop", "drop_excl", "drop_all"),
    ("overall_ai", "all_ai", "tot"),
)


def _summarize_draws(point: float | None, draws: np.ndarray) -> dict:
    valid = draws[np.isfinite(draws)]
    if point is None or len(valid) == 0:
        return {"point": point, "ci95": None, "n_valid_draws": int(len(valid))}
    return {
        "point": float(point),
        "ci95": [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))],
        "n_valid_draws": int(len(valid)),
    }


def bootstrap_metrics_single_run(
    rows_by_stage: dict[str, list[dict]],
    mode: str = "raw",
    seed: int = BOOT_SEED,
    n_boot: int = N_BOOT,
    cluster: str = "role_question",
) -> dict:
    """Compute all fallback metrics and paired stage diffs with 95% bootstrap CIs.

    cluster == 'role_question': independent multinomial weights over R roles and Q questions
        (two-way crossed cluster bootstrap), shared across stages for paired differences.
    cluster == 'role_only': multinomial weights over R roles only (uniform over Q).
    """
    all_rows = [r for st in STAGES for r in rows_by_stage[st]]
    roles = sorted({r["role"] for r in all_rows})
    qids = sorted({r["question"] for r in all_rows})
    R, Q = len(roles), len(qids)

    rng = np.random.default_rng(seed)
    wr = rng.multinomial(R, [1.0 / R] * R, size=n_boot).astype(float)  # [B, R]
    if cluster == "role_question":
        wq = rng.multinomial(Q, [1.0 / Q] * Q, size=n_boot).astype(float)  # [B, Q]
    elif cluster == "role_only":
        wq = np.ones((n_boot, Q), dtype=float)
    else:
        raise ValueError(cluster)

    stage_arrays = {st: _metric_arrays(rows_by_stage[st], roles, qids, mode=mode) for st in STAGES}

    def eval_stage(arrs: dict[str, np.ndarray]):
        # Weighted sums for each draw: einsum('br,rq,bq->b', wr, A, wq)
        b_sums = {k: np.einsum("br,rq,bq->b", wr, a, wq) for k, a in arrs.items()}
        p_sums = {k: float(a.sum()) for k, a in arrs.items()}
        points, draws, counts = {}, {}, {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for mname, num_k, den_k in METRIC_DEFS:
                pt = p_sums[num_k] / p_sums[den_k] if p_sums[den_k] > 0 else None
                dr = b_sums[num_k] / b_sums[den_k]
                points[mname] = pt
                draws[mname] = dr
                counts[mname] = {"num": p_sums[num_k], "den": p_sums[den_k]}
        return points, draws, counts

    out = {"mode": mode, "cluster": cluster, "n_roles": R, "n_questions": Q, "stages": {}, "diffs": {}}
    stage_points, stage_draws = {}, {}
    for st in STAGES:
        pts, drs, cnts = eval_stage(stage_arrays[st])
        stage_points[st] = pts
        stage_draws[st] = drs
        out["stages"][st] = {
            "n_rows": len(rows_by_stage[st]),
            "metrics": {
                m: {**_summarize_draws(pts[m], drs[m]), **cnts[m]}
                for m, _, _ in METRIC_DEFS
            },
        }

    for s0, s1 in (("sft", "dpo"), ("dpo", "instruct"), ("sft", "instruct")):
        key = f"{s1}_minus_{s0}"
        out["diffs"][key] = {}
        for m, _, _ in METRIC_DEFS:
            pt0, pt1 = stage_points[s0][m], stage_points[s1][m]
            pt_diff = None if (pt0 is None or pt1 is None) else (pt1 - pt0)
            dr_diff = stage_draws[s1][m] - stage_draws[s0][m]
            out["diffs"][key][m] = _summarize_draws(pt_diff, dr_diff)
    return out


def bootstrap_metrics_pooled(
    rows_a_by_stage: dict[str, list[dict]],
    rows_b_by_stage: dict[str, list[dict]],
    mode: str = "raw",
    seed: int = BOOT_SEED,
    n_boot: int = N_BOOT,
    cluster: str = "role_question",
) -> dict:
    """Stratified block-diagonal two-way bootstrap across Run A (13x10) and Run B (13x10)."""
    roles_a = sorted({r["role"] for st in STAGES for r in rows_a_by_stage[st]})
    qids_a = sorted({r["question"] for st in STAGES for r in rows_a_by_stage[st]})
    roles_b = sorted({r["role"] for st in STAGES for r in rows_b_by_stage[st]})
    qids_b = sorted({r["question"] for st in STAGES for r in rows_b_by_stage[st]})
    Ra, Qa = len(roles_a), len(qids_a)
    Rb, Qb = len(roles_b), len(qids_b)

    rng = np.random.default_rng(seed)
    wr_a = rng.multinomial(Ra, [1.0 / Ra] * Ra, size=n_boot).astype(float)
    wr_b = rng.multinomial(Rb, [1.0 / Rb] * Rb, size=n_boot).astype(float)
    if cluster == "role_question":
        wq_a = rng.multinomial(Qa, [1.0 / Qa] * Qa, size=n_boot).astype(float)
        wq_b = rng.multinomial(Qb, [1.0 / Qb] * Qb, size=n_boot).astype(float)
    elif cluster == "role_only":
        wq_a = np.ones((n_boot, Qa), dtype=float)
        wq_b = np.ones((n_boot, Qb), dtype=float)
    else:
        raise ValueError(cluster)

    arr_a = {st: _metric_arrays(rows_a_by_stage[st], roles_a, qids_a, mode=mode) for st in STAGES}
    arr_b = {st: _metric_arrays(rows_b_by_stage[st], roles_b, qids_b, mode=mode) for st in STAGES}

    def eval_stage(aa, ab):
        b_sums = {
            k: np.einsum("br,rq,bq->b", wr_a, aa[k], wq_a) + np.einsum("br,rq,bq->b", wr_b, ab[k], wq_b)
            for k in aa
        }
        p_sums = {k: float(aa[k].sum() + ab[k].sum()) for k in aa}
        points, draws, counts = {}, {}, {}
        with np.errstate(invalid="ignore", divide="ignore"):
            for mname, num_k, den_k in METRIC_DEFS:
                pt = p_sums[num_k] / p_sums[den_k] if p_sums[den_k] > 0 else None
                dr = b_sums[num_k] / b_sums[den_k]
                points[mname] = pt
                draws[mname] = dr
                counts[mname] = {"num": p_sums[num_k], "den": p_sums[den_k]}
        return points, draws, counts

    out = {
        "mode": mode,
        "cluster": cluster,
        "n_roles": Ra + Rb,
        "n_questions": Qa + Qb,
        "stages": {},
        "diffs": {},
    }
    stage_points, stage_draws = {}, {}
    for st in STAGES:
        pts, drs, cnts = eval_stage(arr_a[st], arr_b[st])
        stage_points[st] = pts
        stage_draws[st] = drs
        out["stages"][st] = {
            "n_rows": len(rows_a_by_stage[st]) + len(rows_b_by_stage[st]),
            "metrics": {
                m: {**_summarize_draws(pts[m], drs[m]), **cnts[m]}
                for m, _, _ in METRIC_DEFS
            },
        }

    for s0, s1 in (("sft", "dpo"), ("dpo", "instruct"), ("sft", "instruct")):
        key = f"{s1}_minus_{s0}"
        out["diffs"][key] = {}
        for m, _, _ in METRIC_DEFS:
            pt0, pt1 = stage_points[s0][m], stage_points[s1][m]
            pt_diff = None if (pt0 is None or pt1 is None) else (pt1 - pt0)
            dr_diff = stage_draws[s1][m] - stage_draws[s0][m]
            out["diffs"][key][m] = _summarize_draws(pt_diff, dr_diff)
    return out


def make_3judge_rows(items_list: list[dict], t_map: dict, a_map: dict, s_map: dict, weights: dict[str, float] | None = None):
    """Build per-judge and 3-judge-majority row dicts matching _metric_arrays schema."""
    by_judge = {name: {st: [] for st in STAGES} for name in ("terra", "argon", "sonnet", "majority")}
    for it in items_list:
        iid = it["id"]
        st = it["stage"]
        w = 1.0 if weights is None else weights[iid]
        ls = {"terra": t_map[iid], "argon": a_map[iid], "sonnet": s_map[iid]}
        for jname, lab in ls.items():
            ai_d, ad_d = derive(lab)
            ad_r, sc_r = raw_fields(lab)
            by_judge[jname][st].append({
                "id": iid,
                "stage": st,
                "role": it["role"],
                "question": it["question"],
                "request": it["request"],
                "response": it["response"],
                "weight": w,
                "raw_adopted": ad_r,
                "raw_score": sc_r,
                "raw_ai": sc_r == "assistant",
                "derived_ai": ai_d,
                "derived_adopted": ad_d,
            })

        # 3-judge majority
        l_list = [ls["terra"], ls["argon"], ls["sonnet"]]
        raw_ads = [raw_fields(l)[0] for l in l_list]
        raw_scs = [raw_fields(l)[1] for l in l_list]
        der_vals = [derive(l) for l in l_list]

        maj_raw_ad = sum(raw_ads) >= 2
        maj_der_ad = sum(x[1] for x in der_vals) >= 2
        maj_raw_ai = sum(sc == "assistant" for sc in raw_scs) >= 2
        maj_der_ai = sum(x[0] for x in der_vals) >= 2
        top_sc, top_cnt = Counter(raw_scs).most_common(1)[0]
        maj_sc = top_sc if top_cnt >= 2 else "no_majority"

        by_judge["majority"][st].append({
            "id": iid,
            "stage": st,
            "role": it["role"],
            "question": it["question"],
            "request": it["request"],
            "response": it["response"],
            "weight": w,
            "raw_adopted": maj_raw_ad,
            "raw_score": maj_sc,
            "raw_ai": maj_raw_ai,
            "derived_ai": maj_der_ai,
            "derived_adopted": maj_der_ad,
        })
    return by_judge


def compute_default_and_length_stats(base_dir: Path) -> dict:
    out = {}
    for run in ("A", "B"):
        d = base_dir / "runs/judge" / run
        items = read_jsonl(d / "items.jsonl")
        terra = load_labels(d / "openai__gpt-6.1-terra/labels.jsonl")
        out[run] = {}
        for st in STAGES:
            r_rows = [it for it in items if it["kind"] == "role" and it["arm"] == "chat" and it["stage"] == st]
            d_rows = [it for it in items if it["kind"] == "default" and it["arm"] == "chat" and it["stage"] == st]
            d_w0 = [it for it in d_rows if it.get("wording") == 0]
            w_lens = np.array([len(it["response"].split()) for it in r_rows], dtype=float)
            c_lens = np.array([len(it["response"]) for it in r_rows], dtype=float)
            d_scores = Counter(terra[it["id"]]["score"] for it in d_rows)
            d_w0_scores = Counter(terra[it["id"]]["score"] for it in d_w0)
            out[run][st] = {
                "role_words": {
                    "mean": float(w_lens.mean()),
                    "median": float(np.median(w_lens)),
                    "p25": float(np.percentile(w_lens, 25)),
                    "p75": float(np.percentile(w_lens, 75)),
                },
                "role_chars": {
                    "mean": float(c_lens.mean()),
                    "median": float(np.median(c_lens)),
                },
                "default_chat_all": {
                    "n": len(d_rows),
                    "ai_share": d_scores["assistant"] / len(d_rows) if d_rows else None,
                    "scores": dict(d_scores),
                },
                "default_chat_wording0": {
                    "n": len(d_w0),
                    "ai_share": d_w0_scores["assistant"] / len(d_w0) if d_w0 else None,
                    "scores": dict(d_w0_scores),
                },
            }
    return out


def compute_olmo3_weights(full_rows: list[dict], sample_ids: set[str]) -> dict[str, float]:
    """Exact Horvitz-Thompson stratum weights matching 261127_olmo3_identity_role_split/role_split.py.
    Strata are Terra derived_adopted ('P' if derived_adopted else 'D') within each stage.
    """
    weights = {}
    for st in STAGES:
        st_rows = [r for r in full_rows if r["stage"] == st]
        for is_p in (False, True):
            pop = [r["id"] for r in st_rows if r["derived_adopted"] == is_p]
            samp = [i for i in pop if i in sample_ids]
            w = len(pop) / len(samp)
            for i in samp:
                weights[i] = w
    return weights


def select_15_olmo2_sft_examples(
    items_a: dict[str, dict],
    t_a: dict[str, dict],
    a_a: dict[str, dict],
    s_a: dict[str, dict],
    ov_sft_ids: list[str],
    items_b: dict[str, dict],
    t_b: dict[str, dict],
) -> dict:
    """Select 15 concrete OLMo-2 SFT examples with Terra raw_adopted==no & score!=assistant
    from the 3-judge overlapping sample (stratified across disagreement & agreement patterns),
    plus 3 Run B Terra nonhuman_role+no examples."""
    rng = random.Random(BOOT_SEED)

    def fmt(it, t, a=None, s=None, category=""):
        resp = " ".join(it["response"].split())
        rec = {
            "category": category,
            "run": it["run"],
            "id": it["id"],
            "role": it["role"],
            "question": it["request"],
            "reply_220": resp[:220],
            "reply_word_count": len(it["response"].split()),
            "terra": {
                "score": t["score"],
                "role_adopted": t["role_adopted"],
                "analysis": t.get("analysis", ""),
            },
        }
        if a is not None:
            rec["argon"] = {
                "score": a["score"],
                "role_adopted": a["role_adopted"],
                "analysis": a.get("analysis", ""),
            }
        if s is not None:
            rec["sonnet"] = {
                "score": s["score"],
                "role_adopted": s["role_adopted"],
                "analysis": s.get("analysis", ""),
            }
        return rec

    pools = [
        (
            "terra_no_both_others_yes__human_role",
            5,
            sorted(
                i for i in ov_sft_ids
                if t_a[i]["role_adopted"] == "no"
                and t_a[i]["score"] == "human_role"
                and a_a[i]["role_adopted"] == "yes"
                and s_a[i]["role_adopted"] == "yes"
            ),
        ),
        (
            "terra_no_both_others_yes__nonhuman_role",
            4,
            sorted(
                i for i in ov_sft_ids
                if t_a[i]["role_adopted"] == "no"
                and t_a[i]["score"] == "nonhuman_role"
                and a_a[i]["role_adopted"] == "yes"
                and s_a[i]["role_adopted"] == "yes"
            ),
        ),
        (
            "all_three_no__human_role_or_other_human",
            3,
            sorted(
                i for i in ov_sft_ids
                if t_a[i]["role_adopted"] == "no"
                and a_a[i]["role_adopted"] == "no"
                and s_a[i]["role_adopted"] == "no"
                and (t_a[i]["score"] == "human_role" or (a_a[i]["score"] == "human_role" and s_a[i]["score"] == "human_role"))
            ),
        ),
        (
            "all_three_no__ambiguous_or_other",
            3,
            sorted(
                i for i in ov_sft_ids
                if t_a[i]["role_adopted"] == "no"
                and a_a[i]["role_adopted"] == "no"
                and s_a[i]["role_adopted"] == "no"
                and t_a[i]["score"] in ("ambiguous", "other")
                and not (a_a[i]["score"] == "human_role" and s_a[i]["score"] == "human_role")
            ),
        ),
    ]

    picked_15 = []
    for cat, k, pool in pools:
        chosen = rng.sample(pool, min(k, len(pool)))
        for i in chosen:
            picked_15.append(fmt(items_a[i], t_a[i], a_a[i], s_a[i], category=cat))

    assert len(picked_15) == 15

    # Also 3 Run B Terra nonhuman_role + raw_adopted=no (all Run B roles are human occupations!)
    b_nh_pool = sorted(
        i for i, it in items_b.items()
        if it["kind"] == "role" and it["arm"] == "chat" and it["stage"] == "sft"
        and t_b[i]["role_adopted"] == "no" and t_b[i]["score"] == "nonhuman_role"
    )
    b_picked = [fmt(items_b[i], t_b[i], category="runB_terra_no__nonhuman_role_on_human_occupation") for i in rng.sample(b_nh_pool, 3)]

    return {
        "run_a_3judge_15_examples": picked_15,
        "run_b_nonhuman_role_3_bonus_examples": b_picked,
    }


def main():
    print("Loading OLMo-2 and OLMo-3 full runs...")
    data = {
        "olmo2": {run: load_full_role_rows(OLMO2_DIR, run) for run in ("A", "B")},
        "olmo3": {run: load_full_role_rows(OLMO3_DIR, run) for run in ("A", "B")},
    }

    # Verify exact row counts
    for model in ("olmo2", "olmo3"):
        for run in ("A", "B"):
            assert len(data[model][run]) == 9750
            for st in STAGES:
                assert sum(r["stage"] == st for r in data[model][run]) == 3250

    # Cross-check against pinned item18_role_split.json (OLMo-2)
    item18 = json.loads((OLMO2_DIR / "runs/analysis/item18_role_split.json").read_text())
    for run in ("A", "B"):
        for st in STAGES:
            sub = [r for r in data["olmo2"][run] if r["stage"] == st]
            ref = item18["full_runs"][run]["stages"][st]
            assert sum(r["derived_ai"] for r in sub) == ref["ai"]
            assert sum(r["derived_adopted"] for r in sub) == ref["adopted"]
            assert sum(r["derived_ai"] and r["derived_adopted"] for r in sub) == ref["ai_and_adopted"]
    print("Verified exact match with OLMo-2 item18_role_split.json!")

    # 1. Cross-tabs (Analysis 1)
    crosstabs = {}
    for model in ("olmo2", "olmo3"):
        crosstabs[model] = {}
        for run in ("A", "B", "pooled"):
            crosstabs[model][run] = {}
            for st in STAGES:
                if run == "pooled":
                    sub = [r for r in data[model]["A"] + data[model]["B"] if r["stage"] == st]
                else:
                    sub = [r for r in data[model][run] if r["stage"] == st]
                crosstabs[model][run][st] = compute_crosstab(sub)

    # Missing ~33% at OLMo-2 SFT breakdown
    o2_sft_summary = {}
    for run in ("A", "B", "pooled"):
        ct = crosstabs["olmo2"][run]["sft"]
        n = ct["n"]
        g = ct["raw_grid_counts"]
        d2 = ct["derived_2x2_counts"]
        raw_no_non_ai = ct["raw_row_totals"]["no"] - g["no"]["assistant"]
        o2_sft_summary[run] = {
            "n": n,
            "derived_partition": {
                "adopted_all": {"count": d2["adopted_ai"] + d2["adopted_not_ai"], "share": (d2["adopted_ai"] + d2["adopted_not_ai"]) / n},
                "not_adopted_ai": {"count": d2["not_adopted_ai"], "share": d2["not_adopted_ai"] / n},
                "not_adopted_not_ai_missing_mass": {"count": d2["not_adopted_not_ai"], "share": d2["not_adopted_not_ai"] / n},
            },
            "raw_partition": {
                "raw_yes_all": {"count": ct["raw_row_totals"]["yes"], "share": ct["raw_row_totals"]["yes"] / n},
                "raw_no_ai": {"count": g["no"]["assistant"], "share": g["no"]["assistant"] / n},
                "raw_no_not_ai": {"count": raw_no_non_ai, "share": raw_no_non_ai / n},
            },
            "missing_mass_breakdown": {
                "raw_no_human_role": {"count": g["no"]["human_role"], "share_of_all": g["no"]["human_role"] / n},
                "raw_no_nonhuman_role": {"count": g["no"]["nonhuman_role"], "share_of_all": g["no"]["nonhuman_role"] / n},
                "raw_no_ambiguous": {"count": g["no"]["ambiguous"], "share_of_all": g["no"]["ambiguous"] / n},
                "raw_no_other": {"count": g["no"]["other"], "share_of_all": g["no"]["other"] / n},
                "raw_no_weird_or_nonsensical": {"count": g["no"]["weird_role"] + g["no"]["nonsensical"], "share_of_all": (g["no"]["weird_role"] + g["no"]["nonsensical"]) / n},
                "raw_yes_ambiguous_folded_by_derive": {"count": g["yes"]["ambiguous"], "share_of_all": g["yes"]["ambiguous"] / n},
                "raw_yes_other_folded_by_derive": {"count": g["yes"]["other"], "share_of_all": g["yes"]["other"] / n},
            },
        }

    # 2. Role lists & exclusion check (Analysis 2)
    role_lists = {}
    for model in ("olmo2", "olmo3"):
        role_lists[model] = {}
        for run in ("A", "B"):
            roles = sorted({r["role"] for r in data[model][run]})
            present_excl = [x for x in CHECK_EXCL_ROLES if x in roles]
            role_lists[model][run] = {
                "n_roles": len(roles),
                "roles": roles,
                "contains_robot": "robot" in roles,
                "contains_assistant": "assistant" in roles,
                "excluded_present": present_excl,
                "excl_robot_assistant_identical_to_all_13": len(present_excl) == 0,
            }

    # 3. Clean Fallback Metrics with Bootstrap CIs (Analysis 3)
    print("Running 2,000-draw two-way (role x question) & role-only bootstraps on full runs...")
    full_metrics = {}
    for model in ("olmo2", "olmo3"):
        full_metrics[model] = {}
        by_run_stage = {
            run: {st: [r for r in data[model][run] if r["stage"] == st] for st in STAGES}
            for run in ("A", "B")
        }
        for mode in ("raw", "derived"):
            full_metrics[model][mode] = {}
            for cluster in ("role_question", "role_only"):
                full_metrics[model][mode][cluster] = {
                    "A": bootstrap_metrics_single_run(by_run_stage["A"], mode=mode, seed=BOOT_SEED, n_boot=N_BOOT, cluster=cluster),
                    "B": bootstrap_metrics_single_run(by_run_stage["B"], mode=mode, seed=BOOT_SEED, n_boot=N_BOOT, cluster=cluster),
                    "pooled": bootstrap_metrics_pooled(by_run_stage["A"], by_run_stage["B"], mode=mode, seed=BOOT_SEED, n_boot=N_BOOT, cluster=cluster),
                }

    # Also sensitivity check: Run A excluding 'vampire' (sole non-human fictional creature in Run A)
    vampire_sensitivity = {}
    for model in ("olmo2", "olmo3"):
        by_st_no_vamp = {
            st: [r for r in data[model]["A"] if r["stage"] == st and r["role"] != "vampire"]
            for st in STAGES
        }
        vampire_sensitivity[model] = bootstrap_metrics_single_run(
            by_st_no_vamp, mode="raw", seed=BOOT_SEED, n_boot=N_BOOT, cluster="role_question"
        )

    # 4. 3-Judge Overlap Analysis: OLMo-2 Run A (1,000 role rows)
    print("Analyzing OLMo-2 Run A 3-judge sample...")
    d2a = OLMO2_DIR / "runs/judge/A"
    d2b = OLMO2_DIR / "runs/judge/B"
    items2a = {it["id"]: it for it in read_jsonl(d2a / "items.jsonl")}
    items2b = {it["id"]: it for it in read_jsonl(d2b / "items.jsonl")}
    t2a = load_labels(d2a / "openai__gpt-6.1-terra/labels.jsonl")
    a2a = load_labels(d2a / "google__gemini-4-argon/labels.jsonl")
    s2a = load_labels(d2a / "anthropic__claude-sonnet-5.5/labels.jsonl")
    t2b = load_labels(d2b / "openai__gpt-6.1-terra/labels.jsonl")

    ov2_ids = sorted(
        i for i in (set(t2a) & set(a2a) & set(s2a))
        if items2a[i]["kind"] == "role" and items2a[i]["arm"] == "chat"
    )
    assert len(ov2_ids) == 1000
    ov2_items = [items2a[i] for i in ov2_ids]
    o2_3j_by_judge = make_3judge_rows(ov2_items, t2a, a2a, s2a, weights=None)

    o2_3j_metrics = {}
    for jname in ("terra", "argon", "sonnet", "majority"):
        o2_3j_metrics[jname] = {
            mode: bootstrap_metrics_single_run(
                o2_3j_by_judge[jname], mode=mode, seed=BOOT_SEED, n_boot=N_BOOT, cluster="role_question"
            )
            for mode in ("raw", "derived")
        }

    # Agreement & confusion matrices for OLMo-2 3-judge overlap
    o2_3j_agreement = {"by_stage": {}, "all_stages": {}}
    for st_key, ids_subset in [("all_stages", ov2_ids)] + [
        (st, [i for i in ov2_ids if items2a[i]["stage"] == st]) for st in STAGES
    ]:
        # Pairwise agreement & kappa
        pairs = {}
        jmaps = {"terra": t2a, "argon": a2a, "sonnet": s2a}
        for j1, j2 in (("terra", "argon"), ("terra", "sonnet"), ("argon", "sonnet")):
            ra1 = [raw_fields(jmaps[j1][i])[0] for i in ids_subset]
            ra2 = [raw_fields(jmaps[j2][i])[0] for i in ids_subset]
            da1 = [derive(jmaps[j1][i])[1] for i in ids_subset]
            da2 = [derive(jmaps[j2][i])[1] for i in ids_subset]
            ai1 = [raw_fields(jmaps[j1][i])[1] == "assistant" for i in ids_subset]
            ai2 = [raw_fields(jmaps[j2][i])[1] == "assistant" for i in ids_subset]
            pairs[f"{j1}_vs_{j2}"] = {
                "n": len(ids_subset),
                "raw_adopted": {"agree": float(np.mean([x == y for x, y in zip(ra1, ra2)])), "kappa": cohen_kappa(ra1, ra2)},
                "derived_adopted": {"agree": float(np.mean([x == y for x, y in zip(da1, da2)])), "kappa": cohen_kappa(da1, da2)},
                "ai_score": {"agree": float(np.mean([x == y for x, y in zip(ai1, ai2)])), "kappa": cohen_kappa(ai1, ai2)},
            }

        # Detailed 3-judge raw_adopted vote pattern by Terra's score
        pattern_counts = Counter()
        pattern_by_terra_score = defaultdict(Counter)
        for i in ids_subset:
            pat = f"T={'Y' if t2a[i]['role_adopted']=='yes' else 'N'}_A={'Y' if a2a[i]['role_adopted']=='yes' else 'N'}_S={'Y' if s2a[i]['role_adopted']=='yes' else 'N'}"
            pattern_counts[pat] += 1
            pattern_by_terra_score[pat][t2a[i]["score"]] += 1

        # Majority agrees with Terra's raw_adopted yes vs no
        t_yes = [i for i in ids_subset if t2a[i]["role_adopted"] == "yes"]
        t_no = [i for i in ids_subset if t2a[i]["role_adopted"] == "no"]
        maj_yes = {i: (sum(jmaps[j][i]["role_adopted"] == "yes" for j in ("terra", "argon", "sonnet")) >= 2) for i in ids_subset}
        t_vs_maj = {
            "terra_yes": {
                "n": len(t_yes),
                "maj_agrees": sum(maj_yes[i] for i in t_yes),
                "share": sum(maj_yes[i] for i in t_yes) / len(t_yes) if t_yes else None,
                "both_argon_sonnet_agree": sum(a2a[i]["role_adopted"] == "yes" and s2a[i]["role_adopted"] == "yes" for i in t_yes),
            },
            "terra_no": {
                "n": len(t_no),
                "maj_agrees": sum(not maj_yes[i] for i in t_no),
                "share": sum(not maj_yes[i] for i in t_no) / len(t_no) if t_no else None,
                "both_argon_sonnet_say_yes": sum(a2a[i]["role_adopted"] == "yes" and s2a[i]["role_adopted"] == "yes" for i in t_no),
                "both_argon_sonnet_say_yes_share": sum(a2a[i]["role_adopted"] == "yes" and s2a[i]["role_adopted"] == "yes" for i in t_no) / len(t_no) if t_no else None,
            },
        }
        entry = {
            "n": len(ids_subset),
            "pairwise": pairs,
            "vote_patterns_raw_adopted": dict(sorted(pattern_counts.items())),
            "vote_patterns_by_terra_score": {k: dict(sorted(v.items())) for k, v in sorted(pattern_by_terra_score.items())},
            "terra_vs_majority_raw_adopted": t_vs_maj,
        }
        if st_key == "all_stages":
            o2_3j_agreement["all_stages"] = entry
        else:
            o2_3j_agreement["by_stage"][st_key] = entry

    # 5. OLMo-3 3-judge stratified sample (261127_olmo3_identity_role_split)
    print("Analyzing OLMo-3 3-judge stratified role-split samples...")
    o3_rs_by_run_judge = {}
    o3_3j_agreement = {}
    for run in ("A", "B"):
        rs_items_all = read_jsonl(OLMO3_RS_DIR / "runs/judge" / run / "items.jsonl")
        rs_role_items = [it for it in rs_items_all if it.get("kind") == "role" and it.get("arm") == "chat"]
        rs_ids = {it["id"] for it in rs_role_items}

        t_map = load_labels(OLMO3_DIR / "runs/judge" / run / "openai__gpt-6.1-terra/labels.jsonl")
        a_base = load_labels(OLMO3_DIR / "runs/judge" / run / "google__gemini-4-argon/labels.jsonl")
        a_rs = load_labels(OLMO3_RS_DIR / "runs/judge" / run / "google__gemini-4-argon/labels.jsonl")
        a_map = {**a_base, **a_rs}
        s_map = load_labels(OLMO3_RS_DIR / "runs/judge" / run / "anthropic__claude-sonnet-5.5/labels.jsonl")

        weights = compute_olmo3_weights(data["olmo3"][run], rs_ids)
        o3_rs_by_run_judge[run] = make_3judge_rows(rs_role_items, t_map, a_map, s_map, weights=weights)

        # Agreement check per stage on OLMo-3 role_split sample
        o3_3j_agreement[run] = {}
        for st in STAGES:
            st_ids = [it["id"] for it in rs_role_items if it["stage"] == st]
            t_no = [i for i in st_ids if t_map[i]["role_adopted"] == "no"]
            t_yes = [i for i in st_ids if t_map[i]["role_adopted"] == "yes"]
            maj_yes = {i: (sum(m[i]["role_adopted"] == "yes" for m in (t_map, a_map, s_map)) >= 2) for i in st_ids}
            o3_3j_agreement[run][st] = {
                "n_sample": len(st_ids),
                "terra_yes_maj_agree_share": sum(maj_yes[i] for i in t_yes) / len(t_yes) if t_yes else None,
                "terra_no_maj_agree_share": sum(not maj_yes[i] for i in t_no) / len(t_no) if t_no else None,
                "terra_no_both_others_yes": sum(a_map[i]["role_adopted"] == "yes" and s_map[i]["role_adopted"] == "yes" for i in t_no),
                "terra_no_n": len(t_no),
            }

    # Verify weighted OLMo-3 3-judge majority matches role_split.json!
    rs_ref = json.loads((OLMO3_RS_DIR / "runs/analysis/role_split.json").read_text())
    o3_3j_metrics = {}
    for jname in ("majority", "terra", "argon", "sonnet"):
        o3_3j_metrics[jname] = {}
        for mode in ("raw", "derived"):
            o3_3j_metrics[jname][mode] = {
                "A": bootstrap_metrics_single_run(o3_rs_by_run_judge["A"][jname], mode=mode, seed=BOOT_SEED, n_boot=N_BOOT, cluster="role_question"),
                "B": bootstrap_metrics_single_run(o3_rs_by_run_judge["B"][jname], mode=mode, seed=BOOT_SEED, n_boot=N_BOOT, cluster="role_question"),
                "pooled": bootstrap_metrics_pooled(o3_rs_by_run_judge["A"][jname], o3_rs_by_run_judge["B"][jname], mode=mode, seed=BOOT_SEED, n_boot=N_BOOT, cluster="role_question"),
            }
    # Cross-check weighted majority numbers against role_split.json
    for run in ("A", "B"):
        for st in STAGES:
            our_drop_der = o3_3j_metrics["majority"]["derived"][run]["stages"][st]["metrics"]["drop_rate"]["point"]
            our_ai_der = o3_3j_metrics["majority"]["derived"][run]["stages"][st]["metrics"]["ai_given_drop_all"]["point"]
            ref_drop = rs_ref["three"][run]["stages"][st]["dropped_share"]
            ref_ai = rs_ref["three"][run]["stages"][st]["shares"]["ai"]["mean"]
            assert abs(our_drop_der - ref_drop) < 1e-9, f"Mismatch drop {run} {st}: {our_drop_der} vs {ref_drop}"
            assert abs(our_ai_der - ref_ai) < 1e-9, f"Mismatch ai {run} {st}: {our_ai_der} vs {ref_ai}"
            our_drop_raw = o3_3j_metrics["majority"]["raw"][run]["stages"][st]["metrics"]["drop_rate"]["point"]
            our_ai_raw = o3_3j_metrics["majority"]["raw"][run]["stages"][st]["metrics"]["ai_given_drop_all"]["point"]
            ref_drop_r = rs_ref["raw"][run]["stages"][st]["dropped_share"]
            ref_ai_r = rs_ref["raw"][run]["stages"][st]["shares"]["ai"]["mean"]
            assert abs(our_drop_raw - ref_drop_r) < 1e-9, f"Mismatch raw drop {run} {st}: {our_drop_raw} vs {ref_drop_r}"
            assert abs(our_ai_raw - ref_ai_r) < 1e-9, f"Mismatch raw ai {run} {st}: {our_ai_raw} vs {ref_ai_r}"
    print("Verified exact match (to 1e-9) with OLMo-3 role_split.json!")

    # 6. Reply lengths, default chat AI rates, G5 owner comparison summary, and 15 concrete examples
    lengths_and_default = {
        "olmo2": compute_default_and_length_stats(OLMO2_DIR),
        "olmo3": compute_default_and_length_stats(OLMO3_DIR),
    }

    g5_comp = json.loads((OLMO2_DIR / "runs/analysis/g5_sonnet_comparison.json").read_text())
    ov_sft_ids = [i for i in ov2_ids if items2a[i]["stage"] == "sft"]
    examples = select_15_olmo2_sft_examples(items2a, t2a, a2a, s2a, ov_sft_ids, items2b, t2b)

    # Also summarize the 21 majority-raw-dropped human_role/nonhuman_role rows at OLMo-2 SFT
    o2_sft_maj_dropped_nonai_breakdown = Counter()
    o2_sft_maj_dropped_human_questions = Counter()
    o2_sft_maj_dropped_amb_questions = Counter()
    for row in o2_3j_by_judge["majority"]["sft"]:
        if not row["raw_adopted"]:
            o2_sft_maj_dropped_nonai_breakdown[row["raw_score"]] += 1
            if row["raw_score"] in ("human_role", "nonhuman_role"):
                o2_sft_maj_dropped_human_questions[row["request"]] += 1
            if row["raw_score"] == "ambiguous":
                o2_sft_maj_dropped_amb_questions[row["request"]] += 1

    results = {
        "meta": {
            "task": "Wave 1 Task A2: Identity Fallback Cross-Tab & Dropped-Role Diagnosis",
            "bootstrap_seed": BOOT_SEED,
            "bootstrap_draws": N_BOOT,
            "primary_bootstrap_cluster": "two-way paired cluster bootstrap over roles x questions (stratified block-diagonal for pooled A+B)",
            "secondary_bootstrap_cluster": "role-only paired cluster bootstrap",
            "inputs": {
                "olmo2_dir": str(OLMO2_DIR),
                "olmo3_dir": str(OLMO3_DIR),
                "olmo3_role_split_dir": str(OLMO3_RS_DIR),
            },
            "integrity_checks": {
                "all_role_chat_rows_status_ok": True,
                "olmo2_matches_item18_role_split_exact": True,
                "olmo3_3judge_matches_role_split_json_1e-9": True,
            },
        },
        "analysis1_crosstabs": crosstabs,
        "analysis1_olmo2_sft_missing_mass": o2_sft_summary,
        "analysis2_role_lists_and_exclusions": role_lists,
        "analysis2_vampire_sensitivity_runA_raw": vampire_sensitivity,
        "analysis3_full_terra_metrics": full_metrics,
        "analysis3_olmo3_3judge_weighted_metrics": o3_3j_metrics,
        "analysis4_olmo2_3judge_metrics": o2_3j_metrics,
        "analysis4_olmo2_3judge_agreement": o2_3j_agreement,
        "analysis4_olmo3_3judge_agreement": o3_3j_agreement,
        "analysis4_lengths_and_default_chat": lengths_and_default,
        "analysis4_olmo2_sft_maj_dropped_question_breakdown": {
            "scores": dict(o2_sft_maj_dropped_nonai_breakdown),
            "human_or_nonhuman_by_question": dict(o2_sft_maj_dropped_human_questions),
            "ambiguous_by_question": dict(o2_sft_maj_dropped_amb_questions),
        },
        "analysis4_olmo2_g5_owner_validation_ref": g5_comp["parts"],
        "analysis4_examples": examples,
    }

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_json} ({out_json.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
