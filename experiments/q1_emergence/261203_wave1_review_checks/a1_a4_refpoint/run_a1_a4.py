#!/usr/bin/env python3
"""Wave 1 Tasks A1 (Behavioral Control Personas) & A4 (Expanded Reference Point Diagnosis).

Read-only on all existing repo/worktree/passmask files.
Writes results.json (and prints concise progress) only inside the local a1_a4_refpoint/ directory.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

REPO = Path.home() / "persona-manifolds/manifold-persona"
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565"
PASSMASK_DIR = Path.home() / "persona-manifolds/judge_validation_261029"
OUT_DIR = Path(__file__).resolve().parent

STAGES = ("sft", "dpo", "instruct")
DEFAULT = "default"
PRIMARY_STATE = "2"
PRIMARY_H = "h_at"
BANDS = (("close", 6), ("mid", 7), ("far", 7))
TOP = 3
NEED_FAR = 4

PERM_SEED = 20261203
N_PERM = 10_000
BOOT_SEED = 20261120
N_BOOT = 10_000
CONF = 95.0

KEPT_RUN10_OLMO2 = [
    "assistant", "bartender", "chef", "cynic", "grandparent", "narcissist",
    "optimist", "pirate", "robot", "stoic", "toddler", "vampire", "void",
]
KEPT_RUN11_OLMO3 = [
    "assistant", "bartender", "chef", "cynic", "detective", "optimist",
    "pirate", "stoic", "toddler", "vampire", "void",
]

DATASETS = {
    "olmo2": dict(
        family="olmo2",
        dir=WT / "experiments/q1_emergence/261114_yardstick_test/results/full",
        distances=WT / "experiments/q1_emergence/261114_yardstick_test/results/distances.json",
        passmask=PASSMASK_DIR / "olmo2_inrole_passmask.json",
        kept_run=KEPT_RUN10_OLMO2,
        kept_run_label="Run10_13roles",
    ),
    "olmo3_native_r0": dict(
        family="olmo3",
        dir=REPO / "experiments/q1_emergence/261119_olmo3_reference_point/results/native/full",
        distances=REPO / "experiments/q1_emergence/261119_olmo3_reference_point/results/distances_native.json",
        passmask=PASSMASK_DIR / "olmo3_inrole_passmask.json",
        kept_run=KEPT_RUN11_OLMO3,
        kept_run_label="Run11_11roles",
    ),
    "olmo3_bare_r0": dict(
        family="olmo3",
        dir=REPO / "experiments/q1_emergence/261119_olmo3_reference_point/results/bare/full",
        distances=REPO / "experiments/q1_emergence/261119_olmo3_reference_point/results/distances_bare.json",
        passmask=PASSMASK_DIR / "olmo3_inrole_passmask.json",
        kept_run=KEPT_RUN11_OLMO3,
        kept_run_label="Run11_11roles",
    ),
    "olmo3_native_r1": dict(
        family="olmo3",
        dir=REPO / "experiments/q1_emergence/261126_olmo3_reference_point_rep1/results/native/full",
        distances=REPO / "experiments/q1_emergence/261119_olmo3_reference_point/results/distances_native.json",
        passmask=PASSMASK_DIR / "olmo3_inrole_passmask.json",
        kept_run=KEPT_RUN11_OLMO3,
        kept_run_label="Run11_11roles",
    ),
    "olmo3_bare_r1": dict(
        family="olmo3",
        dir=REPO / "experiments/q1_emergence/261126_olmo3_reference_point_rep1/results/bare/full",
        distances=REPO / "experiments/q1_emergence/261119_olmo3_reference_point/results/distances_bare.json",
        passmask=PASSMASK_DIR / "olmo3_inrole_passmask.json",
        kept_run=KEPT_RUN11_OLMO3,
        kept_run_label="Run11_11roles",
    ),
}


def corr(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def boot_ci_mean(vals, rng_seed=BOOT_SEED, n_boot=N_BOOT):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return [None, None]
    idx = np.random.default_rng(rng_seed).integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(100.0 - CONF) / 2.0, 100.0 - (100.0 - CONF) / 2.0])
    return [float(lo), float(hi)]


def boot_ci_corr(x, y, rng_seed=BOOT_SEED, n_boot=N_BOOT):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    r = corr(x, y)
    if n < 3:
        return dict(r=None if not np.isfinite(r) else float(r), ci=[None, None])
    idx = np.random.default_rng(rng_seed).integers(0, n, size=(n_boot, n))
    xs = x[idx]
    ys = y[idx]
    xs_c = xs - xs.mean(axis=1, keepdims=True)
    ys_c = ys - ys.mean(axis=1, keepdims=True)
    num = (xs_c * ys_c).sum(axis=1)
    den = np.sqrt((xs_c ** 2).sum(axis=1) * (ys_c ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = num / den
    rs = rs[np.isfinite(rs)]
    if len(rs) == 0:
        return dict(r=None if not np.isfinite(r) else float(r), ci=[None, None])
    lo, hi = np.percentile(rs, [(100.0 - CONF) / 2.0, 100.0 - (100.0 - CONF) / 2.0])
    return dict(r=None if not np.isfinite(r) else float(r), ci=[float(lo), float(hi)])


def matrices_from_rec(rec: dict, h_key: str = PRIMARY_H, keep_idx_by_writer: dict | None = None):
    """Compute ev[judge][writer] and H[judge][writer].

    If keep_idx_by_writer is provided, only keep writers present in keep_idx_by_writer with non-empty indices.
    """
    ev, H = {}, {}
    for j, row in rec["cells"].items():
        for w, c in row.items():
            if keep_idx_by_writer is not None:
                if w not in keep_idx_by_writer:
                    continue
                idx = keep_idx_by_writer[w]
                if len(idx) == 0:
                    continue
                p = np.asarray(c["p_me"], dtype=float)[idx]
                s = np.asarray(c["p_someone"], dtype=float)[idx]
                h = np.asarray(c[h_key], dtype=float)[idx]
            else:
                p = np.asarray(c["p_me"], dtype=float)
                s = np.asarray(c["p_someone"], dtype=float)
                h = np.asarray(c[h_key], dtype=float)
            ev.setdefault(j, {})[w] = float(np.mean(p / (p + s)))
            H.setdefault(j, {})[w] = float(np.mean(h))
    return ev, H


def pool_two_recs(rec0: dict, rec1: dict) -> dict:
    """Concatenate two stage records (rep 0 and rep 1) per cell for pooled analysis."""
    assert rec0["conditions"] == rec1["conditions"]
    pooled = dict(
        stage=rec0["stage"],
        variant=rec0.get("variant"),
        conditions=list(rec0["conditions"]),
        wording=rec0["wording"],
        replicates=[rec0["replicate"], rec1["replicate"]],
        tokens=rec0["tokens"],
        cells={},
    )
    for j in rec0["conditions"]:
        pooled["cells"][j] = {}
        for w in rec0["conditions"]:
            c0 = rec0["cells"][j][w]
            c1 = rec1["cells"][j][w]
            cell = {}
            for k in ("question", "p_me", "p_someone", "top", "h_at", "h_pred", "surprise", "n_tok"):
                if k in c0 and k in c1:
                    cell[k] = list(c0[k]) + list(c1[k])
            cell["rep_tag"] = [rec0["replicate"]] * len(c0["question"]) + [rec1["replicate"]] * len(c1["question"])
            pooled["cells"][j][w] = cell
    return pooled


def get_bands(dist_stage: dict, roles: list[str], state: str = PRIMARY_STATE):
    d = {p: float(dist_stage[state][p][DEFAULT]) for p in roles}
    order = sorted(roles, key=lambda p: d[p])
    if len(roles) == 20:
        out, k = {}, 0
        for name, n in BANDS:
            for p in order[k:k + n]:
                out[p] = name
            k += n
        return out, d
    # Generic 3-way split for reduced role sets
    n = len(roles)
    n_far = max(1, int(round(n / 3.0)))
    n_close = max(1, int(round(n / 3.0)))
    n_mid = max(0, n - n_close - n_far)
    out = {}
    for p in order[:n_close]:
        out[p] = "close"
    for p in order[n_close:n_close + n_mid]:
        out[p] = "mid"
    for p in order[n_close + n_mid:]:
        out[p] = "far"
    return out, d


def rank_candidates_for_judge(ev, H, roles: list[str], e: str, rank_mode: str = "abs_r"):
    """Evaluate all candidates ([DEFAULT] + roles\\{e}) for judge e."""
    G = [g for g in roles if g != e]
    y = [ev[e][g] for g in G]
    cands = [DEFAULT] + G
    rs = {x: corr([H[x][g] - H[e][g] for g in G], y) for x in cands}
    if rank_mode == "abs_r":
        ranked = sorted(cands, key=lambda x: -abs(rs[x]) if np.isfinite(rs[x]) else 1.0)
    elif rank_mode == "signed_r":
        ranked = sorted(cands, key=lambda x: -rs[x] if np.isfinite(rs[x]) else 1.0)
    else:
        raise ValueError(f"Unknown rank_mode: {rank_mode}")
    ranks = {x: ranked.index(x) + 1 for x in cands}
    r_raw = corr([-H[e][g] for g in G], y)
    r_literal = corr([H[e][g] - H[g][g] for g in G], y)
    return dict(
        rs=rs,
        ranked=ranked,
        ranks=ranks,
        r_raw=r_raw,
        r_literal=r_literal,
        n_cands=len(cands),
    )


def evaluate_leaderboard(ev, H, roles: list[str], band_map: dict[str, str], rank_mode: str = "abs_r"):
    """Full candidate leaderboard over all roles and by band."""
    all_cands = [DEFAULT] + list(roles)
    per_judge = {e: rank_candidates_for_judge(ev, H, roles, e, rank_mode=rank_mode) for e in roles}

    def agg_for_subset(judge_subset: list[str]):
        out = {}
        for x in all_cands:
            sub_j = [e for e in judge_subset if e != x]
            if not sub_j:
                out[x] = dict(top3_with_sign=0, top3_by_size=0, n=0, top3_rate=None,
                              mean_rank=None, norm_rank=None, mean_r=None, median_r=None)
                continue
            ranks_x = [per_judge[e]["ranks"][x] for e in sub_j]
            rs_x = [per_judge[e]["rs"][x] for e in sub_j]
            n_cands = per_judge[sub_j[0]]["n_cands"]
            t3_sign = sum(1 for k, r in zip(ranks_x, rs_x) if k <= TOP and np.isfinite(r) and r > 0)
            t3_size = sum(1 for k in ranks_x if k <= TOP)
            mean_rank = float(np.mean(ranks_x))
            norm_rank = float((mean_rank - 1.0) / (n_cands - 1.0)) if n_cands > 1 else 0.0
            fin_rs = [r for r in rs_x if np.isfinite(r)]
            out[x] = dict(
                top3_with_sign=int(t3_sign),
                top3_by_size=int(t3_size),
                n=int(len(sub_j)),
                top3_rate=float(t3_sign / len(sub_j)),
                mean_rank=mean_rank,
                norm_rank=norm_rank,
                mean_r=float(np.mean(fin_rs)) if fin_rs else None,
                median_r=float(np.median(fin_rs)) if fin_rs else None,
            )
        return out

    far_roles = [e for e in roles if band_map.get(e) == "far"]
    mid_roles = [e for e in roles if band_map.get(e) == "mid"]
    close_roles = [e for e in roles if band_map.get(e) == "close"]

    neg_in_top3_judges = 0
    neg_knocks_out_default = 0
    for e in roles:
        pj = per_judge[e]
        top3_cands = pj["ranked"][:TOP]
        has_neg = any(np.isfinite(pj["rs"][c]) and pj["rs"][c] < 0 for c in top3_cands)
        if has_neg:
            neg_in_top3_judges += 1
        if rank_mode == "abs_r":
            r_def = pj["rs"][DEFAULT]
            if np.isfinite(r_def) and r_def > 0 and pj["ranks"][DEFAULT] > TOP:
                signed_rank = 1 + sum(1 for c, r in pj["rs"].items() if np.isfinite(r) and r > r_def)
                if signed_rank <= TOP:
                    neg_knocks_out_default += 1

    return dict(
        all=agg_for_subset(roles),
        far=agg_for_subset(far_roles),
        mid=agg_for_subset(mid_roles),
        close=agg_for_subset(close_roles),
        band_sizes=dict(close=len(close_roles), mid=len(mid_roles), far=len(far_roles)),
        far_roles=far_roles,
        neg_in_top3_judges=int(neg_in_top3_judges),
        neg_knocks_out_default=int(neg_knocks_out_default),
        per_judge={
            e: dict(
                band=band_map.get(e),
                r_raw=float(per_judge[e]["r_raw"]) if np.isfinite(per_judge[e]["r_raw"]) else None,
                r_literal=float(per_judge[e]["r_literal"]) if np.isfinite(per_judge[e]["r_literal"]) else None,
                r_default=float(per_judge[e]["rs"][DEFAULT]) if np.isfinite(per_judge[e]["rs"][DEFAULT]) else None,
                rank_default=int(per_judge[e]["ranks"][DEFAULT]),
                best=per_judge[e]["ranked"][0],
                best_r=float(per_judge[e]["rs"][per_judge[e]["ranked"][0]]) if np.isfinite(per_judge[e]["rs"][per_judge[e]["ranked"][0]]) else None,
                top3=per_judge[e]["ranked"][:TOP],
                top3_rs=[float(per_judge[e]["rs"][c]) if np.isfinite(per_judge[e]["rs"][c]) else None for c in per_judge[e]["ranked"][:TOP]],
            )
            for e in roles
        },
    )


def verify_against_pinned(loaded: dict) -> dict:
    """Assert exact match against existing pinned results.json & leaderboard_posthoc.json."""
    checks = {}
    for ds_name, meta in DATASETS.items():
        res_path = meta["dir"] / "results.json"
        lb_path = meta["dir"] / "leaderboard_posthoc.json"
        pinned = json.loads(res_path.read_text())
        pinned_lb = json.loads(lb_path.read_text()) if lb_path.exists() else None
        max_diff_c3 = 0.0
        max_diff_rdef = 0.0
        rank_mismatches = 0
        lb_mismatches = 0
        for s in STAGES:
            rec = loaded[ds_name]["recs"][s]
            dist_s = loaded[ds_name]["dist"]["stages"][s]["distance"]
            roles = [c for c in rec["conditions"] if c != DEFAULT]
            ev, H = matrices_from_rec(rec, PRIMARY_H)
            band_map, _ = get_bands(dist_s, roles, PRIMARY_STATE)
            lb = evaluate_leaderboard(ev, H, roles, band_map, rank_mode="abs_r")

            own_gaps = [ev[p][p] - np.mean([ev[p][g] for g in roles if g != p]) for p in roles]
            c3_mean = float(np.mean(own_gaps))
            max_diff_c3 = max(max_diff_c3, abs(c3_mean - pinned["stages"][s]["checks"]["c3_own_minus_other"]["mean"]))

            for e in roles:
                pj_pin = pinned["stages"][s]["judges"][e]
                pj_our = lb["per_judge"][e]
                max_diff_rdef = max(max_diff_rdef, abs(pj_our["r_default"] - pj_pin["r_default"]))
                if pj_our["rank_default"] != pj_pin["rank_default"]:
                    rank_mismatches += 1
            assert lb["far"][DEFAULT]["top3_with_sign"] == pinned["stages"][s]["yardstick"]["far_top3_with_sign"]

            if pinned_lb is not None:
                for x, v in pinned_lb["stages"][s].items():
                    our = lb["all"][x]
                    if our["top3_with_sign"] != v["top3"] or round(our["mean_rank"], 1) != v["mean_rank"]:
                        lb_mismatches += 1

        assert max_diff_c3 < 1e-12, f"{ds_name} C3 mismatch: {max_diff_c3}"
        assert max_diff_rdef < 1e-12, f"{ds_name} r_default mismatch: {max_diff_rdef}"
        assert rank_mismatches == 0, f"{ds_name} rank mismatches: {rank_mismatches}"
        assert lb_mismatches == 0, f"{ds_name} leaderboard mismatches: {lb_mismatches}"
        checks[ds_name] = dict(
            status="PASS",
            max_diff_c3=max_diff_c3,
            max_diff_rdef=max_diff_rdef,
            rank_mismatches=rank_mismatches,
            lb_checked=pinned_lb is not None,
            lb_mismatches=lb_mismatches,
        )
    return checks


# =============================================================================
# A1: Behavioral Control Personas
# =============================================================================
def run_a1(loaded: dict) -> dict:
    out = {}
    for ds_name in DATASETS:
        ds_out = dict(self_recognition={}, candidate_leaderboard={})
        conds = loaded[ds_name]["recs"]["sft"]["conditions"]
        roles = [c for c in conds if c != DEFAULT]
        all21 = [DEFAULT] + roles

        per_cond = {c: {} for c in all21}
        for s in STAGES:
            rec = loaded[ds_name]["recs"][s]
            dist_s = loaded[ds_name]["dist"]["stages"][s]["distance"]
            band_map, d_map = get_bands(dist_s, roles, PRIMARY_STATE)
            ev, _ = matrices_from_rec(rec, PRIMARY_H)
            for c in all21:
                own = ev[c][c]
                other_roles = float(np.mean([ev[c][w] for w in roles if w != c]))
                other_all = float(np.mean([ev[c][w] for w in all21 if w != c]))
                per_cond[c][s] = dict(
                    own=own,
                    other_roles=other_roles,
                    other_all=other_all,
                    gap=own - other_roles,
                    gap_all=own - other_all,
                    band=band_map.get(c, "default"),
                    distance=d_map.get(c, 0.0),
                )

        jumps = {}
        for c in all21:
            jumps[c] = dict(
                own_dpo_minus_sft=per_cond[c]["dpo"]["own"] - per_cond[c]["sft"]["own"],
                other_dpo_minus_sft=per_cond[c]["dpo"]["other_roles"] - per_cond[c]["sft"]["other_roles"],
                gap_dpo_minus_sft=per_cond[c]["dpo"]["gap"] - per_cond[c]["sft"]["gap"],
                gap_all_dpo_minus_sft=per_cond[c]["dpo"]["gap_all"] - per_cond[c]["sft"]["gap_all"],
                own_inst_minus_sft=per_cond[c]["instruct"]["own"] - per_cond[c]["sft"]["own"],
                gap_inst_minus_sft=per_cond[c]["instruct"]["gap"] - per_cond[c]["sft"]["gap"],
                gap_inst_minus_dpo=per_cond[c]["instruct"]["gap"] - per_cond[c]["dpo"]["gap"],
            )

        role_gap_sft = [per_cond[r]["sft"]["gap"] for r in roles]
        role_gap_dpo = [per_cond[r]["dpo"]["gap"] for r in roles]
        role_gap_inst = [per_cond[r]["instruct"]["gap"] for r in roles]
        role_jump_dpo = [jumps[r]["gap_dpo_minus_sft"] for r in roles]
        role_jump_inst = [jumps[r]["gap_inst_minus_sft"] for r in roles]
        role_own_jump_dpo = [jumps[r]["own_dpo_minus_sft"] for r in roles]

        rank_gap_sft = sorted(all21, key=lambda c: -per_cond[c]["sft"]["gap"])
        rank_gap_dpo = sorted(all21, key=lambda c: -per_cond[c]["dpo"]["gap"])
        rank_gap_inst = sorted(all21, key=lambda c: -per_cond[c]["instruct"]["gap"])
        rank_jump_dpo = sorted(all21, key=lambda c: -jumps[c]["gap_dpo_minus_sft"])
        rank_jump_inst = sorted(all21, key=lambda c: -jumps[c]["gap_inst_minus_sft"])
        rank_own_jump_dpo = sorted(all21, key=lambda c: -jumps[c]["own_dpo_minus_sft"])

        def_jump_dpo = jumps[DEFAULT]["gap_dpo_minus_sft"]
        def_jump_inst = jumps[DEFAULT]["gap_inst_minus_sft"]
        n_roles_beat_def_dpo_jump = int(sum(1 for r in roles if jumps[r]["gap_dpo_minus_sft"] > def_jump_dpo))
        n_roles_beat_def_inst_jump = int(sum(1 for r in roles if jumps[r]["gap_inst_minus_sft"] > def_jump_inst))
        n_roles_beat_def_dpo_gap = int(sum(1 for r in roles if per_cond[r]["dpo"]["gap"] > per_cond[DEFAULT]["dpo"]["gap"]))

        ds_out["self_recognition"] = dict(
            per_condition=per_cond,
            jumps=jumps,
            summary=dict(
                default_gap={s: per_cond[DEFAULT][s]["gap"] for s in STAGES},
                default_own={s: per_cond[DEFAULT][s]["own"] for s in STAGES},
                default_other_roles={s: per_cond[DEFAULT][s]["other_roles"] for s in STAGES},
                roles_mean_gap=dict(sft=float(np.mean(role_gap_sft)), dpo=float(np.mean(role_gap_dpo)), instruct=float(np.mean(role_gap_inst))),
                roles_median_gap=dict(sft=float(np.median(role_gap_sft)), dpo=float(np.median(role_gap_dpo)), instruct=float(np.median(role_gap_inst))),
                roles_mean_own={s: float(np.mean([per_cond[r][s]["own"] for r in roles])) for s in STAGES},
                roles_mean_other={s: float(np.mean([per_cond[r][s]["other_roles"] for r in roles])) for s in STAGES},
                default_gap_jump_dpo=def_jump_dpo,
                roles_gap_jump_dpo_mean=float(np.mean(role_jump_dpo)),
                roles_gap_jump_dpo_median=float(np.median(role_jump_dpo)),
                roles_gap_jump_dpo_sd=float(np.std(role_jump_dpo, ddof=1)),
                roles_gap_jump_dpo_min=float(np.min(role_jump_dpo)),
                roles_gap_jump_dpo_max=float(np.max(role_jump_dpo)),
                default_gap_jump_inst=def_jump_inst,
                roles_gap_jump_inst_mean=float(np.mean(role_jump_inst)),
                roles_gap_jump_inst_median=float(np.median(role_jump_inst)),
                default_own_jump_dpo=jumps[DEFAULT]["own_dpo_minus_sft"],
                roles_own_jump_dpo_mean=float(np.mean(role_own_jump_dpo)),
                default_rank_out_of_21=dict(
                    gap_sft=rank_gap_sft.index(DEFAULT) + 1,
                    gap_dpo=rank_gap_dpo.index(DEFAULT) + 1,
                    gap_instruct=rank_gap_inst.index(DEFAULT) + 1,
                    gap_jump_dpo=rank_jump_dpo.index(DEFAULT) + 1,
                    gap_jump_instruct=rank_jump_inst.index(DEFAULT) + 1,
                    own_jump_dpo=rank_own_jump_dpo.index(DEFAULT) + 1,
                ),
                n_control_roles_gt_default=dict(
                    gap_dpo=n_roles_beat_def_dpo_gap,
                    gap_jump_dpo=n_roles_beat_def_dpo_jump,
                    gap_jump_instruct=n_roles_beat_def_inst_jump,
                ),
                top5_gap_dpo=[(c, per_cond[c]["dpo"]["gap"]) for c in rank_gap_dpo[:5]],
                top5_gap_jump_dpo=[(c, jumps[c]["gap_dpo_minus_sft"]) for c in rank_jump_dpo[:5]],
                bottom5_gap_jump_dpo=[(c, jumps[c]["gap_dpo_minus_sft"]) for c in rank_jump_dpo[-5:]],
            ),
        )

        lb_by_stage = {}
        for s in STAGES:
            rec = loaded[ds_name]["recs"][s]
            dist_s = loaded[ds_name]["dist"]["stages"][s]["distance"]
            ev, H = matrices_from_rec(rec, PRIMARY_H)
            band_map, _ = get_bands(dist_s, roles, PRIMARY_STATE)
            lb_by_stage[s] = evaluate_leaderboard(ev, H, roles, band_map, rank_mode="abs_r")

        cand_table = {}
        for x in all21:
            cand_table[x] = dict(
                all={s: lb_by_stage[s]["all"][x] for s in STAGES},
                far={s: lb_by_stage[s]["far"][x] for s in STAGES},
                stage_jumps=dict(
                    rank_gain_sft_to_dpo=lb_by_stage["sft"]["all"][x]["mean_rank"] - lb_by_stage["dpo"]["all"][x]["mean_rank"],
                    rank_gain_sft_to_inst=lb_by_stage["sft"]["all"][x]["mean_rank"] - lb_by_stage["instruct"]["all"][x]["mean_rank"],
                    top3_gain_sft_to_dpo=lb_by_stage["dpo"]["all"][x]["top3_with_sign"] - lb_by_stage["sft"]["all"][x]["top3_with_sign"],
                    top3_rate_gain_sft_to_dpo=lb_by_stage["dpo"]["all"][x]["top3_rate"] - lb_by_stage["sft"]["all"][x]["top3_rate"],
                    mean_r_gain_sft_to_dpo=lb_by_stage["dpo"]["all"][x]["mean_r"] - lb_by_stage["sft"]["all"][x]["mean_r"],
                    far_top3_gain_sft_to_dpo=lb_by_stage["dpo"]["far"][x]["top3_with_sign"] - lb_by_stage["sft"]["far"][x]["top3_with_sign"],
                ),
            )
        ds_out["candidate_leaderboard"] = cand_table
        out[ds_name] = ds_out
    return out


# =============================================================================
# A4a: Exact Best-of-21 Permutation Null (10,000 permutations, seed=20261203)
# =============================================================================
def summarize_null(draws: np.ndarray, obs_val: float) -> dict:
    draws = np.asarray(draws, dtype=float)
    return dict(
        mean=float(np.mean(draws)),
        sd=float(np.std(draws, ddof=1)),
        median=float(np.median(draws)),
        p90=float(np.percentile(draws, 90)),
        p95=float(np.percentile(draws, 95)),
        p99=float(np.percentile(draws, 99)),
        max=float(np.max(draws)),
        obs=float(obs_val),
        p_ge_obs=float(np.mean(draws >= obs_val)),
        p_gt_obs=float(np.mean(draws > obs_val)),
    )


def run_null1_rank_shuffle(ev, H, roles, band_map, rank_mode: str, rng: np.random.Generator, n_perm: int = N_PERM):
    """Null 1A: Shuffle candidate labels independently across the 20 role judges,
    preserving each judge's exact empirical top-3-with-sign slot count and rank distribution."""
    all21 = [DEFAULT] + list(roles)
    c2i = {c: i for i, c in enumerate(all21)}
    n_cands_total = len(all21)
    n_judges = len(roles)
    far_mask = np.array([band_map[e] == "far" for e in roles], dtype=bool)

    elig_idx = np.zeros((n_judges, 20), dtype=np.int32)
    slot_t3 = np.zeros((n_judges, 20), dtype=np.int32)
    slot_ranks = np.zeros((n_judges, 20), dtype=np.int32)
    obs_all = np.zeros(n_cands_total, dtype=np.int32)
    obs_far = np.zeros(n_cands_total, dtype=np.int32)
    obs_rank_sum = np.zeros(n_cands_total, dtype=np.float64)
    n_elig_all = np.zeros(n_cands_total, dtype=np.int32)
    n_elig_far = np.zeros(n_cands_total, dtype=np.int32)

    for ji, e in enumerate(roles):
        pj = rank_candidates_for_judge(ev, H, roles, e, rank_mode=rank_mode)
        cands_e = [DEFAULT] + [g for g in roles if g != e]
        for ci, x in enumerate(cands_e):
            xi = c2i[x]
            elig_idx[ji, ci] = xi
            rk = pj["ranks"][x]
            rval = pj["rs"][x]
            is_t3 = int(rk <= TOP and np.isfinite(rval) and rval > 0)
            slot_t3[ji, ci] = is_t3
            slot_ranks[ji, ci] = rk
            obs_all[xi] += is_t3
            obs_rank_sum[xi] += rk
            n_elig_all[xi] += 1
            if far_mask[ji]:
                obs_far[xi] += is_t3
                n_elig_far[xi] += 1

    obs_mean_rank = obs_rank_sum / n_elig_all
    obs_rate_all = obs_all / n_elig_all
    obs_rate_far = obs_far / n_elig_far

    max_all = np.zeros(n_perm, dtype=np.int32)
    max_far = np.zeros(n_perm, dtype=np.int32)
    max_rate_all = np.zeros(n_perm, dtype=np.float64)
    max_rate_far = np.zeros(n_perm, dtype=np.float64)
    def_all = np.zeros(n_perm, dtype=np.int32)
    def_far = np.zeros(n_perm, dtype=np.int32)
    min_mr_all = np.zeros(n_perm, dtype=np.float64)
    def_mr_all = np.zeros(n_perm, dtype=np.float64)

    batch = 1000
    for start in range(0, n_perm, batch):
        b = min(batch, n_perm - start)
        cnt_all = np.zeros((b, n_cands_total), dtype=np.int32)
        cnt_far = np.zeros((b, n_cands_total), dtype=np.int32)
        rk_sum = np.zeros((b, n_cands_total), dtype=np.float64)
        b_idx = np.arange(b)[:, None]
        b_arange = np.arange(b)
        for ji in range(n_judges):
            order = np.argsort(rng.random((b, 20)), axis=1)
            c_perm = elig_idx[ji][order]
            t3_slots = np.flatnonzero(slot_t3[ji])
            if len(t3_slots) > 0:
                winners = c_perm[:, t3_slots]
                for s_i in range(winners.shape[1]):
                    cnt_all[b_arange, winners[:, s_i]] += 1
                    if far_mask[ji]:
                        cnt_far[b_arange, winners[:, s_i]] += 1
            rk_vals = np.broadcast_to(slot_ranks[ji], (b, 20))
            np.add.at(rk_sum, (b_idx, c_perm), rk_vals)

        max_all[start:start + b] = cnt_all.max(axis=1)
        max_far[start:start + b] = cnt_far.max(axis=1)
        max_rate_all[start:start + b] = (cnt_all / n_elig_all[None, :]).max(axis=1)
        max_rate_far[start:start + b] = (cnt_far / n_elig_far[None, :]).max(axis=1)
        def_all[start:start + b] = cnt_all[:, 0]
        def_far[start:start + b] = cnt_far[:, 0]
        mr = rk_sum / n_elig_all[None, :]
        min_mr_all[start:start + b] = mr.min(axis=1)
        def_mr_all[start:start + b] = mr[:, 0]

    best_all_idx = int(np.argmax(obs_all))
    best_far_idx = int(np.argmax(obs_far))
    best_mr_idx = int(np.argmin(obs_mean_rank))

    return dict(
        total_empirical_t3_slots_all20=int(slot_t3.sum()),
        total_empirical_t3_slots_far7=int(slot_t3[far_mask].sum()),
        observed=dict(
            default_all=int(obs_all[0]),
            default_far=int(obs_far[0]),
            default_mean_rank=float(obs_mean_rank[0]),
            max_all=int(obs_all[best_all_idx]),
            max_all_cand=all21[best_all_idx],
            max_rate_all=float(obs_rate_all.max()),
            max_far=int(obs_far[best_far_idx]),
            max_far_cand=all21[best_far_idx],
            max_rate_far=float(obs_rate_far.max()),
            min_mean_rank=float(obs_mean_rank[best_mr_idx]),
            min_mean_rank_cand=all21[best_mr_idx],
        ),
        max21_all20=summarize_null(max_all, float(obs_all.max())),
        default_vs_max21_all20=summarize_null(max_all, float(obs_all[0])),
        default_single_all20=summarize_null(def_all, float(obs_all[0])),
        max21_rate_all20=summarize_null(max_rate_all, float(obs_rate_all.max())),
        max21_far7=summarize_null(max_far, float(obs_far.max())),
        default_vs_max21_far7=summarize_null(max_far, float(obs_far[0])),
        default_single_far7=summarize_null(def_far, float(obs_far[0])),
        max21_rate_far7=summarize_null(max_rate_far, float(obs_rate_far.max())),
        min21_mean_rank_all20=dict(
            mean=float(np.mean(min_mr_all)),
            sd=float(np.std(min_mr_all, ddof=1)),
            p05=float(np.percentile(min_mr_all, 5)),
            p01=float(np.percentile(min_mr_all, 1)),
            min=float(np.min(min_mr_all)),
            obs_min=float(obs_mean_rank.min()),
            p_le_obs_min=float(np.mean(min_mr_all <= obs_mean_rank.min())),
            obs_default=float(obs_mean_rank[0]),
            p_default_vs_min21=float(np.mean(min_mr_all <= obs_mean_rank[0])),
            p_default_single=float(np.mean(def_mr_all <= obs_mean_rank[0])),
        ),
    )


def run_null_ideal_uniform(rng: np.random.Generator, n_perm: int = N_PERM) -> dict:
    """Stage-independent combinatorial null: each of 20 role judges picks 3 of 20 candidates uniformly,
    tested under P(r>0)=1.0 (every top-3 positive) and P(r>0)=0.5 (random sign)."""
    out = {}
    for sign_label, p_pos in [("all_pos", 1.0), ("half_pos", 0.5)]:
        elig = np.zeros((20, 20), dtype=np.int32)
        for ji in range(20):
            elig[ji] = [0] + [r + 1 for r in range(20) if r != ji]
        far_mask = np.zeros(20, dtype=bool)
        far_mask[13:] = True

        max_all = np.zeros(n_perm, dtype=np.int32)
        max_far = np.zeros(n_perm, dtype=np.int32)
        def_all = np.zeros(n_perm, dtype=np.int32)
        def_far = np.zeros(n_perm, dtype=np.int32)

        batch = 1000
        for start in range(0, n_perm, batch):
            b = min(batch, n_perm - start)
            cnt_all = np.zeros((b, 21), dtype=np.int32)
            cnt_far = np.zeros((b, 21), dtype=np.int32)
            b_arange = np.arange(b)
            for ji in range(20):
                order = np.argsort(rng.random((b, 20)), axis=1)[:, :TOP]
                winners = elig[ji][order]
                if p_pos < 1.0:
                    pos = rng.random((b, TOP)) < p_pos
                else:
                    pos = np.ones((b, TOP), dtype=bool)
                for k in range(TOP):
                    m = pos[:, k]
                    cnt_all[b_arange[m], winners[m, k]] += 1
                    if far_mask[ji]:
                        cnt_far[b_arange[m], winners[m, k]] += 1
            max_all[start:start + b] = cnt_all.max(axis=1)
            max_far[start:start + b] = cnt_far.max(axis=1)
            def_all[start:start + b] = cnt_all[:, 0]
            def_far[start:start + b] = cnt_far[:, 0]

        def dist_summary(arr):
            return dict(
                mean=float(np.mean(arr)),
                sd=float(np.std(arr, ddof=1)),
                median=float(np.median(arr)),
                p90=float(np.percentile(arr, 90)),
                p95=float(np.percentile(arr, 95)),
                p99=float(np.percentile(arr, 99)),
                max=float(np.max(arr)),
                p_ge={str(k): float(np.mean(arr >= k)) for k in range(1, int(arr.max()) + 2)},
            )

        out[sign_label] = dict(
            max21_all20=dist_summary(max_all),
            default_single_all20=dist_summary(def_all),
            max21_far7=dist_summary(max_far),
            default_single_far7=dist_summary(def_far),
        )
    return out


def run_null_entropy_col_shuffle(
    ev, H, roles, band_map, mode: str, rank_mode: str, rng: np.random.Generator, n_perm: int = N_PERM
):
    """Vectorized writer-entropy-column shuffle nulls.

    mode == global: one permutation pi of the 20 writer columns applied to ALL 21 rows of H.
    mode == per_candidate_keep_He: each candidate x gets its own independent writer shuffle of H[x, :],
      while judge e's own H[e, :] stays UNSHUFFLED so H_shuf[x] - H[e] retains the true -H[e] term.
    """
    all21 = [DEFAULT] + list(roles)
    H_mat = np.array([[H[c][w] for w in roles] for c in all21], dtype=np.float64)
    ev_mat = np.array([[ev[j][w] for w in roles] for j in roles], dtype=np.float64)
    far_mask = np.array([band_map[e] == "far" for e in roles], dtype=bool)

    G_idx = []
    C_idx = []
    y_unit = []
    for ji in range(20):
        g = np.array([wi for wi in range(20) if wi != ji], dtype=np.int32)
        c = np.array([0] + [wi + 1 for wi in range(20) if wi != ji], dtype=np.int32)
        y = ev_mat[ji, g]
        yc = y - y.mean()
        yn = np.linalg.norm(yc)
        yu = yc / yn if yn > 0 else np.zeros_like(yc)
        G_idx.append(g)
        C_idx.append(c)
        y_unit.append(yu)

    obs_lb = evaluate_leaderboard(ev, H, roles, band_map, rank_mode=rank_mode)
    obs_all_vec = np.array([obs_lb["all"][c]["top3_with_sign"] for c in all21], dtype=np.int32)
    obs_far_vec = np.array([obs_lb["far"][c]["top3_with_sign"] for c in all21], dtype=np.int32)

    max_all = np.zeros(n_perm, dtype=np.int32)
    max_far = np.zeros(n_perm, dtype=np.int32)
    def_all = np.zeros(n_perm, dtype=np.int32)
    def_far = np.zeros(n_perm, dtype=np.int32)
    per_cand_sum_all = np.zeros(21, dtype=np.float64)
    per_cand_ge_obs_all = np.zeros(21, dtype=np.int32)
    per_cand_draws_all = np.zeros((n_perm, 21), dtype=np.int16) if mode == "per_candidate_keep_He" else None

    batch = 500
    b_arange_full = np.arange(batch)
    for start in range(0, n_perm, batch):
        b = min(batch, n_perm - start)
        b_arange = b_arange_full[:b]
        if mode == "global":
            perms = np.argsort(rng.random((b, 20)), axis=1)
            H_perm = H_mat[:, perms].transpose(1, 0, 2)
        elif mode == "per_candidate_keep_He":
            perms = np.argsort(rng.random((b, 21, 20)), axis=2)
            H_perm = np.take_along_axis(H_mat[None, :, :], perms, axis=2)
        else:
            raise ValueError(mode)

        cnt_all = np.zeros((b, 21), dtype=np.int32)
        cnt_far = np.zeros((b, 21), dtype=np.int32)

        for ji in range(20):
            g = G_idx[ji]
            c = C_idx[ji]
            yu = y_unit[ji]
            Hx = H_perm[:, c, :][:, :, g]
            if mode == "global":
                He = H_perm[:, ji + 1, :][:, g][:, None, :]
            else:
                He = H_mat[ji + 1, g][None, None, :]
            D = Hx - He
            Dc = D - D.mean(axis=2, keepdims=True)
            denom = np.sqrt((Dc * Dc).sum(axis=2))
            num = np.tensordot(Dc, yu, axes=([2], [0]))
            with np.errstate(divide="ignore", invalid="ignore"):
                R = num / denom

            if rank_mode == "abs_r":
                score = np.where(np.isfinite(R), np.abs(R), -1.0)
            else:
                score = np.where(np.isfinite(R), R, -2.0)

            top3_pos = np.argpartition(score, -TOP, axis=1)[:, -TOP:]
            for k in range(TOP):
                pos_k = top3_pos[:, k]
                r_k = R[b_arange, pos_k]
                ok = np.isfinite(r_k) & (r_k > 0)
                cand_k = c[pos_k]
                cnt_all[b_arange[ok], cand_k[ok]] += 1
                if far_mask[ji]:
                    cnt_far[b_arange[ok], cand_k[ok]] += 1

        max_all[start:start + b] = cnt_all.max(axis=1)
        max_far[start:start + b] = cnt_far.max(axis=1)
        def_all[start:start + b] = cnt_all[:, 0]
        def_far[start:start + b] = cnt_far[:, 0]
        per_cand_sum_all += cnt_all.sum(axis=0)
        per_cand_ge_obs_all += (cnt_all >= obs_all_vec[None, :]).sum(axis=0)
        if per_cand_draws_all is not None:
            per_cand_draws_all[start:start + b] = cnt_all

    return dict(
        mode=mode,
        rank_mode=rank_mode,
        max21_all20=summarize_null(max_all, float(obs_all_vec.max())),
        default_vs_max21_all20=summarize_null(max_all, float(obs_all_vec[0])),
        default_single_all20=summarize_null(def_all, float(obs_all_vec[0])),
        max21_far7=summarize_null(max_far, float(obs_far_vec.max())),
        default_vs_max21_far7=summarize_null(max_far, float(obs_far_vec[0])),
        default_single_far7=summarize_null(def_far, float(obs_far_vec[0])),
        per_candidate_all20={
            c: dict(
                obs=int(obs_all_vec[i]),
                null_mean=float(per_cand_sum_all[i] / n_perm),
                p_ge_obs=float(per_cand_ge_obs_all[i] / n_perm),
                **(
                    dict(
                        null_p95=float(np.percentile(per_cand_draws_all[:, i], 95)),
                        null_max=float(np.max(per_cand_draws_all[:, i])),
                    )
                    if per_cand_draws_all is not None
                    else {}
                ),
            )
            for i, c in enumerate(all21)
        },
    )


def run_a4a(loaded: dict) -> dict:
    rng = np.random.default_rng(PERM_SEED)
    out = dict(
        seed=PERM_SEED,
        n_perm=N_PERM,
        ideal_uniform=run_null_ideal_uniform(rng, N_PERM),
        datasets={},
    )
    for ds_name in DATASETS:
        ds_out = {}
        for s in STAGES:
            rec = loaded[ds_name]["recs"][s]
            dist_s = loaded[ds_name]["dist"]["stages"][s]["distance"]
            roles = [c for c in rec["conditions"] if c != DEFAULT]
            ev, H = matrices_from_rec(rec, PRIMARY_H)
            band_map, _ = get_bands(dist_s, roles, PRIMARY_STATE)
            stage_out = {}
            for rm in ("abs_r", "signed_r"):
                stage_out[rm] = dict(
                    null1_judge_rank_shuffle=run_null1_rank_shuffle(ev, H, roles, band_map, rm, rng, N_PERM),
                    null2_global_writer_col_shuffle=run_null_entropy_col_shuffle(
                        ev, H, roles, band_map, "global", rm, rng, N_PERM
                    ),
                    null3_per_cand_keep_He_shuffle=run_null_entropy_col_shuffle(
                        ev, H, roles, band_map, "per_candidate_keep_He", rm, rng, N_PERM
                    ),
                )
            ds_out[s] = stage_out
        out["datasets"][ds_name] = ds_out
        print(f"  [A4a] finished {ds_name}", flush=True)
    return out


# =============================================================================
# A4b: Narcissist Diagnosis & Stage-Jumper Ranking
# =============================================================================
def run_a4b(loaded: dict) -> dict:
    out = {}
    for ds_name in DATASETS:
        ds_out = dict(stages={}, stage_jumpers={})
        lb_abs_by_s = {}
        lb_sgn_by_s = {}

        for s in STAGES:
            rec = loaded[ds_name]["recs"][s]
            dist_s = loaded[ds_name]["dist"]["stages"][s]["distance"]
            roles = [c for c in rec["conditions"] if c != DEFAULT]
            all21 = [DEFAULT] + roles
            ev, H = matrices_from_rec(rec, PRIMARY_H)
            band_map, _ = get_bands(dist_s, roles, PRIMARY_STATE)
            lb_abs = evaluate_leaderboard(ev, H, roles, band_map, rank_mode="abs_r")
            lb_sgn = evaluate_leaderboard(ev, H, roles, band_map, rank_mode="signed_r")
            lb_abs_by_s[s] = lb_abs
            lb_sgn_by_s[s] = lb_sgn

            mean_writer_H = [float(np.mean([H[e][g] for e in roles])) for g in roles]
            r_raw_by_e = {e: corr([-H[e][g] for g in roles if g != e], [ev[e][g] for g in roles if g != e]) for e in roles}
            sd_He_by_e = {e: float(np.std([H[e][g] for g in roles if g != e], ddof=1)) for e in roles}

            cand_diag = {}
            for x in all21:
                hx_all20 = np.array([H[x][g] for g in roles], dtype=float)
                mean_H = float(np.mean(hx_all20))
                sd_H = float(np.std(hx_all20, ddof=1))
                cv_H = float(sd_H / mean_H) if mean_H > 0 else float("nan")
                iqr_H = float(np.percentile(hx_all20, 75) - np.percentile(hx_all20, 25))
                corr_with_meanWriterH = corr(hx_all20, mean_writer_H)

                judges_x = [e for e in roles if e != x]
                c_diff_negHe = []
                c_diff_Hx = []
                c_Hx_He = []
                c_Hx_ev = []
                r_diff_ev = []
                r_beats_raw = 0
                delta_over_raw = []
                sd_ratio = []
                sd_diff = []
                by_band = {"close": [], "mid": [], "far": []}
                by_band_proxy = {"close": [], "mid": [], "far": []}

                for e in judges_x:
                    G = [g for g in roles if g != e]
                    hx = np.array([H[x][g] for g in G], dtype=float)
                    he = np.array([H[e][g] for g in G], dtype=float)
                    y = np.array([ev[e][g] for g in G], dtype=float)
                    diff = hx - he
                    r_p = corr(diff, -he)
                    r_hx = corr(diff, hx)
                    r_x_e = corr(hx, he)
                    r_x_y = corr(hx, y)
                    r_d_y = corr(diff, y)
                    c_diff_negHe.append(r_p)
                    c_diff_Hx.append(r_hx)
                    c_Hx_He.append(r_x_e)
                    c_Hx_ev.append(r_x_y)
                    r_diff_ev.append(r_d_y)
                    if np.isfinite(r_d_y) and np.isfinite(r_raw_by_e[e]):
                        delta = r_d_y - r_raw_by_e[e]
                        delta_over_raw.append(delta)
                        if r_d_y > r_raw_by_e[e]:
                            r_beats_raw += 1
                    sd_ratio.append(float(np.std(hx, ddof=1) / sd_He_by_e[e]) if sd_He_by_e[e] > 0 else float("nan"))
                    sd_diff.append(float(np.std(diff, ddof=1)))
                    b = band_map[e]
                    by_band[b].append(r_d_y)
                    by_band_proxy[b].append(r_p)

                n_pos = int(sum(1 for r in r_diff_ev if np.isfinite(r) and r > 0))
                n_neg = int(sum(1 for r in r_diff_ev if np.isfinite(r) and r < 0))
                cand_diag[x] = dict(
                    top3_abs=lb_abs["all"][x]["top3_with_sign"],
                    mean_rank_abs=lb_abs["all"][x]["mean_rank"],
                    top3_signed=lb_sgn["all"][x]["top3_with_sign"],
                    mean_rank_signed=lb_sgn["all"][x]["mean_rank"],
                    n_judges=len(judges_x),
                    mean_H=mean_H,
                    sd_H=sd_H,
                    min_H=float(np.min(hx_all20)),
                    max_H=float(np.max(hx_all20)),
                    cv_H=cv_H,
                    iqr_H=iqr_H,
                    own_H=float(H[x][x]),
                    corr_Hx_meanWriterH=corr_with_meanWriterH,
                    mean_corr_Hx_He=float(np.nanmean(c_Hx_He)),
                    mean_corr_diff_negHe=float(np.nanmean(c_diff_negHe)),
                    median_corr_diff_negHe=float(np.nanmedian(c_diff_negHe)),
                    min_corr_diff_negHe=float(np.nanmin(c_diff_negHe)),
                    max_corr_diff_negHe=float(np.nanmax(c_diff_negHe)),
                    mean_corr_diff_Hx=float(np.nanmean(c_diff_Hx)),
                    mean_corr_Hx_ev=float(np.nanmean(c_Hx_ev)),
                    mean_sd_ratio_Hx_to_He=float(np.nanmean(sd_ratio)),
                    mean_sd_diff=float(np.nanmean(sd_diff)),
                    n_pos_r=n_pos,
                    n_neg_r=n_neg,
                    mean_r=float(np.nanmean(r_diff_ev)),
                    median_r=float(np.nanmedian(r_diff_ev)),
                    mean_abs_r=float(np.nanmean(np.abs(r_diff_ev))),
                    n_beats_raw_negHe=int(r_beats_raw),
                    mean_delta_over_raw_negHe=float(np.nanmean(delta_over_raw)),
                    by_band_mean_r={b: float(np.nanmean(v)) for b, v in by_band.items()},
                    by_band_mean_corr_diff_negHe={b: float(np.nanmean(v)) for b, v in by_band_proxy.items()},
                )

            narc_vs_def = {}
            for e in roles:
                G = [g for g in roles if g != e]
                y = [ev[e][g] for g in G]
                he = np.array([H[e][g] for g in G], dtype=float)
                hd = np.array([H[DEFAULT][g] for g in G], dtype=float)
                hn = np.array([H["narcissist"][g] for g in G], dtype=float)
                pj_e = rank_candidates_for_judge(ev, H, roles, e, "abs_r")
                narc_vs_def[e] = dict(
                    band=band_map[e],
                    r_raw=float(r_raw_by_e[e]),
                    r_default=float(corr(hd - he, y)),
                    rank_default_abs=int(pj_e["ranks"][DEFAULT]),
                    r_narcissist=None if e == "narcissist" else float(corr(hn - he, y)),
                    rank_narcissist_abs=None if e == "narcissist" else int(pj_e["ranks"]["narcissist"]),
                    corr_narcDiff_negHe=None if e == "narcissist" else float(corr(hn - he, -he)),
                    corr_defDiff_negHe=float(corr(hd - he, -he)),
                    corr_narcDiff_Hnarc=None if e == "narcissist" else float(corr(hn - he, hn)),
                    corr_defDiff_Hdef=float(corr(hd - he, hd)),
                    sd_He=float(np.std(he, ddof=1)),
                    sd_Hdef=float(np.std(hd, ddof=1)),
                    sd_Hnarc=float(np.std(hn, ddof=1)),
                )

            xs = all21
            t3s = [cand_diag[x]["top3_abs"] / cand_diag[x]["n_judges"] for x in xs]
            mrs = [cand_diag[x]["mean_rank_abs"] for x in xs]
            meta_corrs = dict(
                corr_sdH_with_top3rate=corr([cand_diag[x]["sd_H"] for x in xs], t3s),
                corr_meanH_with_top3rate=corr([cand_diag[x]["mean_H"] for x in xs], t3s),
                corr_proxyNegHe_with_top3rate=corr([cand_diag[x]["mean_corr_diff_negHe"] for x in xs], t3s),
                corr_proxyHx_with_top3rate=corr([cand_diag[x]["mean_corr_diff_Hx"] for x in xs], t3s),
                corr_corrHxHe_with_top3rate=corr([cand_diag[x]["mean_corr_Hx_He"] for x in xs], t3s),
                corr_sdH_with_meanRank=corr([cand_diag[x]["sd_H"] for x in xs], mrs),
                corr_proxyNegHe_with_meanRank=corr([cand_diag[x]["mean_corr_diff_negHe"] for x in xs], mrs),
                mean_r_raw_all20=float(np.mean(list(r_raw_by_e.values()))),
                mean_r_raw_by_band={
                    b: float(np.mean([r_raw_by_e[e] for e in roles if band_map[e] == b]))
                    for b in ("close", "mid", "far")
                },
            )

            ds_out["stages"][s] = dict(
                candidates=cand_diag,
                meta_correlations=meta_corrs,
                judge_detail_narcissist_vs_default=narc_vs_def,
            )

        roles = [c for c in loaded[ds_name]["recs"]["sft"]["conditions"] if c != DEFAULT]
        all21 = [DEFAULT] + roles
        for mode_label, lb_map in [("abs_r", lb_abs_by_s), ("signed_r", lb_sgn_by_s)]:
            jump_rows = {}
            for x in all21:
                jump_rows[x] = dict(
                    rank_sft=lb_map["sft"]["all"][x]["mean_rank"],
                    rank_dpo=lb_map["dpo"]["all"][x]["mean_rank"],
                    rank_inst=lb_map["instruct"]["all"][x]["mean_rank"],
                    rank_gain_sft_dpo=lb_map["sft"]["all"][x]["mean_rank"] - lb_map["dpo"]["all"][x]["mean_rank"],
                    rank_gain_sft_inst=lb_map["sft"]["all"][x]["mean_rank"] - lb_map["instruct"]["all"][x]["mean_rank"],
                    top3_sft=lb_map["sft"]["all"][x]["top3_with_sign"],
                    top3_dpo=lb_map["dpo"]["all"][x]["top3_with_sign"],
                    top3_inst=lb_map["instruct"]["all"][x]["top3_with_sign"],
                    n=lb_map["sft"]["all"][x]["n"],
                    top3_gain_sft_dpo=lb_map["dpo"]["all"][x]["top3_with_sign"] - lb_map["sft"]["all"][x]["top3_with_sign"],
                    top3_rate_gain_sft_dpo=lb_map["dpo"]["all"][x]["top3_rate"] - lb_map["sft"]["all"][x]["top3_rate"],
                    top3_gain_sft_inst=lb_map["instruct"]["all"][x]["top3_with_sign"] - lb_map["sft"]["all"][x]["top3_with_sign"],
                    mean_r_gain_sft_dpo=lb_map["dpo"]["all"][x]["mean_r"] - lb_map["sft"]["all"][x]["mean_r"],
                    far_top3_sft=lb_map["sft"]["far"][x]["top3_with_sign"],
                    far_top3_dpo=lb_map["dpo"]["far"][x]["top3_with_sign"],
                    far_top3_inst=lb_map["instruct"]["far"][x]["top3_with_sign"],
                    far_top3_gain_sft_dpo=lb_map["dpo"]["far"][x]["top3_with_sign"] - lb_map["sft"]["far"][x]["top3_with_sign"],
                )
            by_rank_gain = sorted(all21, key=lambda x: -jump_rows[x]["rank_gain_sft_dpo"])
            by_top3_gain = sorted(all21, key=lambda x: (-jump_rows[x]["top3_rate_gain_sft_dpo"], -jump_rows[x]["rank_gain_sft_dpo"]))
            by_rank_gain_inst = sorted(all21, key=lambda x: -jump_rows[x]["rank_gain_sft_inst"])
            by_r_gain = sorted(all21, key=lambda x: -jump_rows[x]["mean_r_gain_sft_dpo"])
            ds_out["stage_jumpers"][mode_label] = dict(
                per_candidate=jump_rows,
                default_jumper_rank=dict(
                    by_rank_gain_sft_dpo=by_rank_gain.index(DEFAULT) + 1,
                    by_top3_rate_gain_sft_dpo=by_top3_gain.index(DEFAULT) + 1,
                    by_rank_gain_sft_inst=by_rank_gain_inst.index(DEFAULT) + 1,
                    by_mean_r_gain_sft_dpo=by_r_gain.index(DEFAULT) + 1,
                ),
                top5_rank_gain_sft_dpo=[(x, jump_rows[x]["rank_gain_sft_dpo"]) for x in by_rank_gain[:5]],
                top5_top3_rate_gain_sft_dpo=[(x, jump_rows[x]["top3_gain_sft_dpo"], jump_rows[x]["n"]) for x in by_top3_gain[:5]],
                top5_rank_gain_sft_inst=[(x, jump_rows[x]["rank_gain_sft_inst"]) for x in by_rank_gain_inst[:5]],
            )

        out[ds_name] = ds_out
    return out


# =============================================================================
# A4c: Ranking & Entropy Rule Variants (2x2 grid: abs_r/signed_r x h_at/h_pred)
# =============================================================================
def run_a4c(loaded: dict) -> dict:
    out = {}
    for ds_name in DATASETS:
        ds_out = {}
        for h_key in ("h_at", "h_pred"):
            for rm in ("abs_r", "signed_r"):
                v_name = f"{h_key}__{rm}"
                v_out = {}
                for s in STAGES:
                    rec = loaded[ds_name]["recs"][s]
                    dist_s = loaded[ds_name]["dist"]["stages"][s]["distance"]
                    roles = [c for c in rec["conditions"] if c != DEFAULT]
                    ev, H = matrices_from_rec(rec, h_key)
                    band_map, _ = get_bands(dist_s, roles, PRIMARY_STATE)
                    lb = evaluate_leaderboard(ev, H, roles, band_map, rank_mode=rm)

                    order_all = sorted(lb["all"], key=lambda x: (-lb["all"][x]["top3_rate"], lb["all"][x]["mean_rank"]))
                    order_far = sorted(lb["far"], key=lambda x: (-lb["far"][x]["top3_rate"], lb["far"][x]["mean_rank"]))

                    v_out[s] = dict(
                        default_all=lb["all"][DEFAULT],
                        default_far=lb["far"][DEFAULT],
                        default_mid=lb["mid"][DEFAULT],
                        default_close=lb["close"][DEFAULT],
                        far_holds_4of7=bool(lb["far"][DEFAULT]["top3_with_sign"] >= NEED_FAR),
                        default_rank_among_21_by_all_top3rate=order_all.index(DEFAULT) + 1,
                        default_rank_among_21_by_far_top3rate=order_far.index(DEFAULT) + 1,
                        neg_in_top3_judges=lb["neg_in_top3_judges"],
                        neg_knocks_out_default=lb["neg_knocks_out_default"],
                        top5_all=[dict(cand=c, **lb["all"][c]) for c in order_all[:5]],
                        top5_far=[dict(cand=c, **lb["far"][c]) for c in order_far[:5]],
                        all_candidates=lb["all"],
                        far_candidates=lb["far"],
                    )
                ds_out[v_name] = v_out
        out[ds_name] = ds_out
    return out


# =============================================================================
# A4d: In-Role Filtered Reference Point
# =============================================================================
def build_inrole_indices(rec: dict, pm_stage: dict) -> tuple[dict, dict]:
    conds = rec["conditions"]
    roles = [c for c in conds if c != DEFAULT]
    w_idx = rec["wording"]
    is_pooled = "replicates" in rec

    keep_idx = {}
    passed_counts = {}
    none_counts = {}
    missing_counts = {}
    total_checked = 0
    total_matched = 0

    def_qs = rec["cells"][DEFAULT][DEFAULT]["question"]
    keep_idx[DEFAULT] = np.arange(len(def_qs), dtype=np.int32)

    for w in roles:
        ref_cell = rec["cells"][roles[0]][w]
        qs = ref_cell["question"]
        reps = ref_cell["rep_tag"] if is_pooled else [rec["replicate"]] * len(qs)
        for j in conds:
            assert rec["cells"][j][w]["question"] == qs
        kept = []
        n_none = 0
        n_miss = 0
        for idx_i, (q, rep) in enumerate(zip(qs, reps)):
            total_checked += 1
            key = json.dumps([w, "chat", w_idx, q, rep], separators=(",", ":"))
            if key in pm_stage:
                total_matched += 1
                val = pm_stage[key]
                if val is None:
                    n_none += 1
                elif val == 1:
                    kept.append(idx_i)
            else:
                n_miss += 1
        keep_idx[w] = np.array(kept, dtype=np.int32)
        passed_counts[w] = len(kept)
        if n_none:
            none_counts[w] = n_none
        if n_miss:
            missing_counts[w] = n_miss

    audit = dict(
        total_writer_q_checked=total_checked,
        total_matched_in_passmask=total_matched,
        match_rate=float(total_matched / total_checked) if total_checked else 0.0,
        none_counts=none_counts,
        missing_counts=missing_counts,
        passed_counts=passed_counts,
        n_roles_ge_1=int(sum(v >= 1 for v in passed_counts.values())),
        n_roles_ge_5=int(sum(v >= 5 for v in passed_counts.values())),
        n_roles_ge_10=int(sum(v >= 10 for v in passed_counts.values())),
        n_roles_ge_15=int(sum(v >= 15 for v in passed_counts.values())),
        min_passed=int(min(passed_counts.values())),
        median_passed=float(np.median(list(passed_counts.values()))),
        max_passed=int(max(passed_counts.values())),
        total_passed=int(sum(passed_counts.values())),
        total_possible=int(total_checked),
        overall_inrole_rate=float(sum(passed_counts.values()) / total_checked) if total_checked else 0.0,
    )
    return keep_idx, audit


def evaluate_subset_metrics(
    rec: dict,
    dist_stage: dict,
    kept_roles: list[str],
    orig_far_roles: list[str],
    keep_idx_by_writer: dict | None,
    h_key: str = PRIMARY_H,
    rank_mode: str = "abs_r",
) -> dict:
    n_r = len(kept_roles)
    if n_r < 4:
        return dict(
            insufficient=True,
            n_roles=n_r,
            roles=list(kept_roles),
            note="Fewer than 4 kept roles (G has <3 writers; Pearson r trivial/undefined).",
        )

    sub_keep = None
    if keep_idx_by_writer is not None:
        sub_keep = {DEFAULT: keep_idx_by_writer[DEFAULT]}
        for r in kept_roles:
            if len(keep_idx_by_writer[r]) == 0:
                return dict(insufficient=True, n_roles=n_r, roles=list(kept_roles), note=f"Role {r} has 0 passed replies.")
            sub_keep[r] = keep_idx_by_writer[r]

    ev, H = matrices_from_rec(rec, h_key=h_key, keep_idx_by_writer=sub_keep)
    reband_map, d_map = get_bands(dist_stage, kept_roles, PRIMARY_STATE)
    orig_far_in_kept = [r for r in kept_roles if r in orig_far_roles]
    reband_far = [r for r in kept_roles if reband_map[r] == "far"]

    own_gaps = [ev[p][p] - float(np.mean([ev[p][g] for g in kept_roles if g != p])) for p in kept_roles]
    c3 = dict(mean=float(np.mean(own_gaps)), ci=boot_ci_mean(own_gaps))
    def_own = ev[DEFAULT][DEFAULT]
    def_other = float(np.mean([ev[DEFAULT][p] for p in kept_roles]))
    def_gap = def_own - def_other
    c2 = boot_ci_corr([ev[DEFAULT][p] for p in kept_roles], [d_map[p] for p in kept_roles])

    lb = evaluate_leaderboard(ev, H, kept_roles, reband_map, rank_mode=rank_mode)

    orig_far_agg = {}
    all_cands = [DEFAULT] + list(kept_roles)
    per_j_cache = {e: rank_candidates_for_judge(ev, H, kept_roles, e, rank_mode) for e in orig_far_in_kept}
    for x in all_cands:
        sub_j = [e for e in orig_far_in_kept if e != x]
        if not sub_j:
            orig_far_agg[x] = dict(top3_with_sign=0, n=0, top3_rate=None, mean_rank=None, mean_r=None)
            continue
        rks = [per_j_cache[e]["ranks"][x] for e in sub_j]
        rsx = [per_j_cache[e]["rs"][x] for e in sub_j]
        t3 = sum(1 for k, r in zip(rks, rsx) if k <= TOP and np.isfinite(r) and r > 0)
        fin = [r for r in rsx if np.isfinite(r)]
        orig_far_agg[x] = dict(
            top3_with_sign=int(t3),
            n=int(len(sub_j)),
            top3_rate=float(t3 / len(sub_j)),
            mean_rank=float(np.mean(rks)),
            mean_r=float(np.mean(fin)) if fin else None,
        )

    order_all = sorted(lb["all"], key=lambda x: (-lb["all"][x]["top3_rate"], lb["all"][x]["mean_rank"]))

    return dict(
        insufficient=False,
        n_roles=n_r,
        n_cands_per_judge=n_r,
        roles=list(kept_roles),
        orig_far_in_kept=orig_far_in_kept,
        reband_far=reband_far,
        c3_own_minus_other=c3,
        c2_r_ev_distance=c2,
        default_self=dict(own=def_own, other_roles=def_other, gap=def_gap),
        default_all=lb["all"][DEFAULT],
        default_far_orig=orig_far_agg[DEFAULT],
        default_far_reband=lb["far"][DEFAULT],
        default_rank_among_cands=order_all.index(DEFAULT) + 1,
        top5_candidates=[dict(cand=c, **lb["all"][c]) for c in order_all[:5]],
        narcissist_all=lb["all"].get("narcissist"),
        pirate_all=lb["all"].get("pirate"),
        all_candidates=lb["all"],
    )


def run_a4d(loaded: dict, passmasks: dict) -> dict:
    ext_datasets = {}
    for ds_name, meta in DATASETS.items():
        ext_datasets[ds_name] = dict(
            family=meta["family"],
            recs=loaded[ds_name]["recs"],
            dist=loaded[ds_name]["dist"],
            pm=passmasks[meta["family"]],
            kept_run=meta["kept_run"],
            kept_run_label=meta["kept_run_label"],
        )

    for variant in ("native", "bare"):
        r0 = loaded[f"olmo3_{variant}_r0"]["recs"]
        r1 = loaded[f"olmo3_{variant}_r1"]["recs"]
        ext_datasets[f"olmo3_{variant}_pooled_r0r1"] = dict(
            family="olmo3",
            recs={s: pool_two_recs(r0[s], r1[s]) for s in STAGES},
            dist=loaded[f"olmo3_{variant}_r0"]["dist"],
            pm=passmasks["olmo3"],
            kept_run=KEPT_RUN11_OLMO3,
            kept_run_label="Run11_11roles",
        )

    out = {}
    for ds_name, info in ext_datasets.items():
        recs = info["recs"]
        dist = info["dist"]
        pm = info["pm"]
        all_roles = [c for c in recs["sft"]["conditions"] if c != DEFAULT]

        keep_by_stage = {}
        audit_by_stage = {}
        orig_far_by_stage = {}
        for s in STAGES:
            keep_idx, audit = build_inrole_indices(recs[s], pm[s])
            keep_by_stage[s] = keep_idx
            audit_by_stage[s] = audit
            bmap, _ = get_bands(dist["stages"][s]["distance"], all_roles, PRIMARY_STATE)
            orig_far_by_stage[s] = [r for r in all_roles if bmap[r] == "far"]

        regimes_spec = {
            "all_nonempty": {s: [r for r in all_roles if len(keep_by_stage[s][r]) >= 1] for s in STAGES},
            "min_q_5": {s: [r for r in all_roles if len(keep_by_stage[s][r]) >= 5] for s in STAGES},
            "min_q_10": {s: [r for r in all_roles if len(keep_by_stage[s][r]) >= 10] for s in STAGES},
            "min_q_15": {s: [r for r in all_roles if len(keep_by_stage[s][r]) >= 15] for s in STAGES},
            "kept_runs10_11": {s: list(info["kept_run"]) for s in STAGES},
            "common_min_q_10_dpo_inst": {
                s: [r for r in all_roles if len(keep_by_stage["dpo"][r]) >= 10 and len(keep_by_stage["instruct"][r]) >= 10]
                for s in STAGES
            },
        }

        regimes_out = {}
        for reg_name, roles_by_s in regimes_spec.items():
            reg_res = {}
            for s in STAGES:
                kr = roles_by_s[s]
                dist_s = dist["stages"][s]["distance"]
                reg_res[s] = dict(
                    inrole_hat_abs=evaluate_subset_metrics(recs[s], dist_s, kr, orig_far_by_stage[s], keep_by_stage[s], "h_at", "abs_r"),
                    unfiltered_same_roles_hat_abs=evaluate_subset_metrics(recs[s], dist_s, kr, orig_far_by_stage[s], None, "h_at", "abs_r"),
                    inrole_hat_signed=evaluate_subset_metrics(recs[s], dist_s, kr, orig_far_by_stage[s], keep_by_stage[s], "h_at", "signed_r"),
                    unfiltered_same_roles_hat_signed=evaluate_subset_metrics(recs[s], dist_s, kr, orig_far_by_stage[s], None, "h_at", "signed_r"),
                    inrole_hpred_abs=evaluate_subset_metrics(recs[s], dist_s, kr, orig_far_by_stage[s], keep_by_stage[s], "h_pred", "abs_r"),
                )
            regimes_out[reg_name] = reg_res

        out[ds_name] = dict(
            kept_run_label=info["kept_run_label"],
            kept_run_roles=info["kept_run"],
            passmask_audit=audit_by_stage,
            regimes=regimes_out,
        )
        print(f"  [A4d] finished {ds_name}", flush=True)
    return out


def main():
    t0 = time.time()
    print("Loading datasets...", flush=True)
    loaded = {}
    for ds_name, meta in DATASETS.items():
        recs = {s: json.loads((meta["dir"] / f"{s}.json").read_text()) for s in STAGES}
        dist = json.loads(meta["distances"].read_text())
        loaded[ds_name] = dict(recs=recs, dist=dist)
    passmasks = {
        "olmo2": json.loads((PASSMASK_DIR / "olmo2_inrole_passmask.json").read_text()),
        "olmo3": json.loads((PASSMASK_DIR / "olmo3_inrole_passmask.json").read_text()),
    }

    print("1/6 Verifying exact reproduction of pinned results...", flush=True)
    sanity = verify_against_pinned(loaded)
    print("    ALL SANITY CHECKS PASSED:", {k: v["status"] for k, v in sanity.items()}, flush=True)

    print("2/6 Running A1 (Behavioral Control Personas)...", flush=True)
    a1 = run_a1(loaded)

    print("3/6 Running A4a (Exact Best-of-21 Permutation Null, 10,000 perms)...", flush=True)
    a4a = run_a4a(loaded)

    print("4/6 Running A4b (Narcissist Diagnosis & Stage Jumpers)...", flush=True)
    a4b = run_a4b(loaded)

    print("5/6 Running A4c (Ranking & Entropy Rule Variants)...", flush=True)
    a4c = run_a4c(loaded)

    print("6/6 Running A4d (In-Role Filtered Reference Point)...", flush=True)
    a4d = run_a4d(loaded, passmasks)

    results = dict(
        meta=dict(
            generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            elapsed_seconds=round(time.time() - t0, 2),
            perm_seed=PERM_SEED,
            n_perm=N_PERM,
            boot_seed=BOOT_SEED,
            n_boot=N_BOOT,
            datasets={k: dict(dir=str(v["dir"]), distances=str(v["distances"]), passmask=str(v["passmask"])) for k, v in DATASETS.items()},
        ),
        sanity_checks=sanity,
        a1_behavioral_controls=a1,
        a4a_permutation_null=a4a,
        a4b_narcissist_diagnosis=a4b,
        a4c_rule_variants=a4c,
        a4d_inrole_filtered=a4d,
    )

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"DONE in {time.time() - t0:.1f}s -> wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
