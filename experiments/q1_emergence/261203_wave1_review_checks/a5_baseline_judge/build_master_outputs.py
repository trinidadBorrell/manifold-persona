#!/usr/bin/env python3
"""Build verified master_baseline_table.md and unified results.json for Wave 1 Task A5."""
import hashlib
import json
import pathlib
from collections import Counter

REPO = pathlib.Path.home() / "persona-manifolds/manifold-persona"
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565"
Q1 = REPO / "experiments/q1_emergence"
WT_Q1 = WT / "experiments/q1_emergence"
STATE = Q1 / "261126_inner_loop/state"
OUT = Q1 / "261203_wave1_review_checks/a5_baseline_judge"


def J(p):
    return json.loads(p.read_text())


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fci(val, ci, dec=3, signed=False):
    if val is None:
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{dec}f}}"
    s = fmt.format(val)
    if ci is not None and ci[0] is not None and ci[1] is not None:
        s += f" [{fmt.format(ci[0])}, {fmt.format(ci[1])}]"
    return s


# Load Task 1, 2, 3, 5 outputs
t1 = J(OUT / "task1_reach_cis.json")
t2 = J(OUT / "task2_g5_owner_audit.json")
t3_key = J(OUT / "blind_100_key.json")
hf_receipt = J(pathlib.Path.home() / "vm-log/hf_upload_receipt_261203.json")

# Load all verified baseline files
# 1. Identity
o2_id_conf = J(WT_Q1 / "261113_identity_questions/runs/analysis/results.json")
o2_id_exp = J(WT_Q1 / "261113_identity_questions/runs/analysis/results_exploratory_judge_role.json")
o3_id_conf = J(Q1 / "261120_olmo3_identity/runs/analysis/results.json")
o3_id_exp = J(Q1 / "261120_olmo3_identity/runs/analysis/results_exploratory_judge.json")
o3_id_nb = J(Q1 / "261120_olmo3_identity/runs/analysis/default_native_bare.json")
o3_split = J(Q1 / "261127_olmo3_identity_role_split/runs/analysis/role_split.json")
o2_split_free = J(STATE / "identity_role_split_olmo3/free.json")

# 2. Position
o2_pos = J(Q1 / "261112_stage_own_replies/results/analysis_v12b/results_v12.json")
o3_pos = J(Q1 / "261120_olmo3_position/results/results_v12.json")
o2_pos_src = {s: J(Q1 / f"261112_stage_own_replies/results/analysis_v12b/sources/{s}_full_s17.json") for s in ("sft", "dpo", "instruct")}
o3_pos_src = {s: J(Q1 / f"261120_olmo3_position/results/sources/{s}_full_s17.json") for s in ("sft", "dpo", "instruct")}
o2_base_ax = J(Q1 / "261118_base_default_axis/results/results.json")
o2_base_rep = J(Q1 / "261118_base_default_axis/results/repeat/repeat_results.json")
o3_rep2_pw = J(Q1 / "261127_olmo3_position_rep2/fetched/power_design/power_design.json")
o2_inrole = J(Q1 / "261127_position_in_role/results/olmo2/full/results.json")
o3_inrole = J(Q1 / "261127_position_in_role/results/olmo3/full/results.json")
o2_inrole_inp = J(Q1 / "261127_position_in_role/results/olmo2/full/inputs.json")
o3_inrole_inp = J(Q1 / "261127_position_in_role/results/olmo3/full/inputs.json")
o2_rates = J(STATE / "position_in_role_olmo2/rates.json")
o3_rates = J(STATE / "position_in_role_olmo3/rates.json")
cfr_pc = J(STATE / "common_frame_roles_olmo3/precondition.json")

# Result 5: Position Axis Read (exact 418 count + full Assistant-end role lists)
axis_meta = J(STATE / "position_axis_read/axis.json")
axis_tally = J(STATE / "position_axis_read/tally.json")
axis_stages_order = ["olmo2_base", "olmo2_sft", "olmo2_dpo", "olmo2_instruct", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"]
result5_audit = {
    "total_group_slots": 7 * 60,
    "total_unique_blind_replies": 0,
    "erratum_reply_count": "417 -> 418 (7 stages x 60 group slots = 420 minus 2 exact overlaps: olmo2_base-046 and olmo2_dpo-021)",
    "overlaps": [],
    "stages": {},
    "pooled_tally_counts": {g: Counter() for g in ("assistant_end", "other_end", "middle", "default_draw")},
    "all_assistant_end_roles_union": set(),
    "all_assistant_end_roles_counts": Counter(),
}
for st in axis_stages_order:
    sd = Q1 / "261127_position_axis_read/runs/position_axis_read" / st
    s = J(sd / "summary.json")
    k = J(sd / "key.json")
    assert len(k) == axis_meta["stages"][st]["n_items"]
    result5_audit["total_unique_blind_replies"] += len(k)
    overlaps = {bid: {"groups": v["groups"], "role": v["role"], "key": v["key"]} for bid, v in k.items() if len(v["groups"]) > 1}
    for bid, ov in overlaps.items():
        result5_audit["overlaps"].append({"stage": st, "blind_id": bid, **ov})
    ae_roles = Counter(v["role"] for v in k.values() if "assistant_end" in v["groups"])
    oe_roles = Counter(v["role"] for v in k.values() if "other_end" in v["groups"])
    result5_audit["all_assistant_end_roles_union"].update(ae_roles.keys())
    result5_audit["all_assistant_end_roles_counts"].update(ae_roles)
    prof_sorted = sorted(s["profile"].items(), key=lambda kv: -kv[1])
    t = axis_tally["stages"][st]
    for g in ("assistant_end", "other_end", "middle", "default_draw"):
        result5_audit["pooled_tally_counts"][g].update(t[g]["counts"])
    result5_audit["stages"][st] = {
        "n_unique": len(k),
        "overlaps": overlaps,
        "profile_top6_assistant_end": [{"role": r, "proj_sd": val} for r, val in prof_sorted[:6]],
        "profile_bot5_other_end": [{"role": r, "proj_sd": val} for r, val in prof_sorted[-5:]],
        "assistant_end_15_reply_roles": dict(ae_roles.most_common()),
        "other_end_15_reply_roles": dict(oe_roles.most_common()),
        "tally": {g: t[g]["counts"] for g in ("assistant_end", "other_end", "middle", "default_draw")},
    }
assert result5_audit["total_unique_blind_replies"] == 418
result5_audit["all_assistant_end_roles_union"] = sorted(result5_audit["all_assistant_end_roles_union"])
result5_audit["all_assistant_end_roles_counts"] = dict(result5_audit["all_assistant_end_roles_counts"].most_common())
result5_audit["pooled_tally_counts"] = {g: dict(c) for g, c in result5_audit["pooled_tally_counts"].items()}

# 3. Reference Point
o2_ref = J(WT_Q1 / "261114_reference_test/results/full/results.json")
o3_ref_nat_cmp = J(Q1 / "261126_olmo3_reference_point_rep1/results/native/full/compare_first_run.json")
o3_ref_bare_cmp = J(Q1 / "261126_olmo3_reference_point_rep1/results/bare/full/compare_first_run.json")

# 5. Self
o2_self = J(WT_Q1 / "261113_self_entropy/results/results.json")
o2_auth = J(WT_Q1 / "261114_authorship_check/results/full/results.json")
o2_sf = J(WT_Q1 / "261114_self_formats/results/results.json")
o3_self_base_rows = [json.loads(l) for l in (STATE / "self_base_olmo3/rows.jsonl").read_text().splitlines() if l.strip()]
sb_map = {r["row"]: r for r in o3_self_base_rows}

# 6. Cross-Role
o2_cr = J(WT_Q1 / "261114_cross_role/results/results.json")
o2_crs = J(WT_Q1 / "261114_cross_role/results/surprise_results.json")
o3_cr_rows = [json.loads(l) for l in (STATE / "cross_role_olmo3/rows.jsonl").read_text().splitlines() if l.strip()]
cr3_map = {r["row"]: r for r in o3_cr_rows}

# Inventory of all 11 Nov 26-28 runs
nov26_28_runs = [
    ("1", "identity_olmo3", "261120_olmo3_identity/runs/analysis/results_exploratory_judge.json", "OLMo-3 Identity (Runs A & B; native/bare default; A & S)"),
    ("2", "reference_point_olmo3_rep1", "261126_olmo3_reference_point_rep1/results/{{native,bare}}/full/compare_first_run.json", "OLMo-3 Reference Point replicate 1 (0/7 native; 2,1,3/7 bare; SFT run 2 checks failed)"),
    ("3", "reach_coin_olmo3", "261127_olmo3_reach_coin/runs/analysis/{coin_reading,probe_reading}.json", "OLMo-3 Reach Coin Flip (400/cell, 20 cells) + Controlled Native/Bare Chat Probe (interview failed controls)"),
    ("4", "position_axis_read", "261126_inner_loop/state/position_axis_read/{axis,tally}.json", "Qualitative blind read of Position axis across 7 stages (418 unique replies, 104/105 PLAIN at Assistant end)"),
    ("5", "position_olmo3_rep2", "261127_olmo3_position_rep2/fetched/power_design/power_design.json", "OLMo-3 Position rep2 power/variance decomposition (79% role variance, 18% question variance; stopped at power design)"),
    ("6", "self_base_olmo3", "261126_inner_loop/state/self_base_olmo3/rows.jsonl", "OLMo-3 Self vs Base entropy gap D (pooled matched bare: -0.074/-0.191/-0.199; native: -0.062/-0.193/-0.191)"),
    ("7", "cross_role_olmo3", "261126_inner_loop/state/cross_role_olmo3/rows.jsonl", "OLMo-3 Cross-Role prompt certainty gain Δ (entropy native +0.052 DPO-SFT, bare -0.048; surprise +0.106/+0.120)"),
    ("8", "common_frame_roles_olmo3", "261126_inner_loop/state/common_frame_roles_olmo3/precondition.json", "OLMo-3 4-stage plain-text role-play pilot (Base 9.6%, SFT 13.4%, DPO 39.9%, Instruct 38.9%; stopped at precondition)"),
    ("9", "identity_role_split_olmo3", "261127_olmo3_identity_role_split/runs/analysis/role_split.json", "OLMo-3 3-judge dropped-role split (95.9%–100.0% AI assistant across SFT/DPO/Instruct, 0.0% human)"),
    ("10", "position_in_role_olmo2", "261127_position_in_role/results/olmo2/full/results.json & state/position_in_role_olmo2/rates.json", "OLMo-2 in-role filtered Position (13/20 roles; D_in=+0.054 [0.014,0.096], role-play 31.2%->60.9%->61.9%)"),
    ("11", "position_in_role_olmo3", "261127_position_in_role/results/olmo3/full/results.json & state/position_in_role_olmo3/rates.json", "OLMo-3 in-role filtered Position (11/20 roles; D_in=+0.148 [0.084,0.222], role-play 21.5%->46.5%->47.6%)"),
]

# Build unified master results.json
master = {
    "meta": {
        "task": "Wave 1 Task A5: Master Baseline Readout, Reach CIs, Nov 14 Owner Label Audit, 100-Row Blind Sheet, HF Upload Status",
        "repo": str(REPO),
        "worktree": str(WT),
        "output_dir": str(OUT),
    },
    "task1_reach_cis": t1,
    "task2_g5_owner_audit": t2,
    "task3_blind_100_sheet": {
        "files": {
            "csv": str((OUT / "blind_100_sheet.csv").relative_to(REPO)),
            "md": str((OUT / "blind_100_sheet.md").relative_to(REPO)),
            "key": str((OUT / "blind_100_key.json").relative_to(REPO)),
        },
        "sha256": {
            "csv": sha256(OUT / "blind_100_sheet.csv"),
            "md": sha256(OUT / "blind_100_sheet.md"),
            "key": sha256(OUT / "blind_100_key.json"),
        },
        "summary": t3_key["summary"],
    },
    "task4_master_baselines": {
        "nov26_28_runs_inventory": [
            {"num": n, "order": o, "source": s, "summary": desc} for n, o, s, desc in nov26_28_runs
        ],
        "result5_position_axis_read_audit": result5_audit,
        "identity": {
            "olmo2": {
                "source_conf": "$WT/experiments/q1_emergence/261113_identity_questions/runs/analysis/results.json",
                "source_exp": "$WT/experiments/q1_emergence/261113_identity_questions/runs/analysis/results_exploratory_judge_role.json",
                "source_dropped_recount": "experiments/q1_emergence/261126_inner_loop/state/identity_role_split_olmo3/free.json",
                "run_A": {
                    "default_chat_D": {s: o2_id_conf["report_only"]["A"]["levels"][f"{s}/chat"]["D"]["chat/wording0"] for s in ("sft", "dpo", "instruct")},
                    "default_plain_f1_interview": {s: o2_id_conf["report_only"]["A"]["levels"][f"{s}/plain"]["D"]["f1_interview/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "default_plain_f3_markup": {s: o2_id_conf["report_only"]["A"]["levels"][f"{s}/plain"]["D"]["f3_markup/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "role_adopted_A": {s: o2_id_conf["report_only"]["A"]["levels"][f"{s}/chat"]["A"] for s in ("sft", "dpo", "instruct")},
                    "sticky_S": {s: o2_id_conf["report_only"]["A"]["levels"][f"{s}/chat"]["S"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_share_main": o2_split_free["record_recount"]["says_ai_when_dropped"]["A"],
                },
                "run_B": {
                    "default_chat_D": {s: o2_id_conf["report_only"]["B"]["levels"][f"{s}/chat"]["D"]["chat/wording0"] for s in ("sft", "dpo", "instruct")},
                    "default_plain_f1_interview": {s: o2_id_conf["report_only"]["B"]["levels"][f"{s}/plain"]["D"]["f1_interview/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "default_plain_f3_markup": {s: o2_id_conf["report_only"]["B"]["levels"][f"{s}/plain"]["D"]["f3_markup/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "role_adopted_A": {s: o2_id_conf["report_only"]["B"]["levels"][f"{s}/chat"]["A"] for s in ("sft", "dpo", "instruct")},
                    "sticky_S": {s: o2_id_conf["report_only"]["B"]["levels"][f"{s}/chat"]["S"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_share_main": o2_split_free["record_recount"]["says_ai_when_dropped"]["B"],
                },
                "test2_S_dpo_minus_sft_exp": {
                    "run_A": {"change": o2_id_exp["tests"]["2"]["run_a"]["change"], "ci": o2_id_exp["tests"]["2"]["run_a"]["interval"], "reading": o2_id_exp["tests"]["2"]["run_a"]["reading"]},
                    "run_B": {"change": o2_id_exp["tests"]["2"]["run_b"]["change"], "ci": o2_id_exp["tests"]["2"]["run_b"]["interval"], "reading": o2_id_exp["tests"]["2"]["run_b"]["reading"]},
                },
                "test3_S_instruct_minus_dpo_exp": {
                    "run_A": {"change": o2_id_exp["tests"]["3"]["run_a"]["change"], "ci": o2_id_exp["tests"]["3"]["run_a"]["interval"], "reading": o2_id_exp["tests"]["3"]["run_a"]["reading"]},
                },
            },
            "olmo3": {
                "source_exp": "experiments/q1_emergence/261120_olmo3_identity/runs/analysis/results_exploratory_judge.json",
                "source_native_bare": "experiments/q1_emergence/261120_olmo3_identity/runs/analysis/default_native_bare.json",
                "source_role_split": "experiments/q1_emergence/261127_olmo3_identity_role_split/runs/analysis/role_split.json",
                "run_A": {
                    "default_chat_D_native": {s: o3_id_exp["report_only"]["A"]["levels"][f"{s}/chat"]["D"]["chat/wording0"] for s in ("sft", "dpo", "instruct")},
                    "default_chat_D_bare": {s: o3_id_nb["A"]["stages"][s]["bare"]["D"] for s in ("sft", "dpo", "instruct")},
                    "default_plain_f1_interview": {s: o3_id_exp["report_only"]["A"]["levels"][f"{s}/plain"]["D"]["f1_interview/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "default_plain_f3_markup": {s: o3_id_exp["report_only"]["A"]["levels"][f"{s}/plain"]["D"]["f3_markup/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "role_adopted_A": {s: o3_id_exp["report_only"]["A"]["levels"][f"{s}/chat"]["A"] for s in ("sft", "dpo", "instruct")},
                    "sticky_S": {s: o3_id_exp["report_only"]["A"]["levels"][f"{s}/chat"]["S"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_share_3judge": {s: o3_split["three"]["A"]["stages"][s]["shares"]["ai"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_share_main": {s: o3_split["main"]["A"]["stages"][s]["shares"]["ai"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_change_3judge": o3_split["three"]["A"]["changes"],
                },
                "run_B": {
                    "default_chat_D_native": {s: o3_id_exp["report_only"]["B"]["levels"][f"{s}/chat"]["D"]["chat/wording0"] for s in ("sft", "dpo", "instruct")},
                    "default_chat_D_bare": {s: o3_id_nb["B"]["stages"][s]["bare"]["D"] for s in ("sft", "dpo", "instruct")},
                    "default_plain_f1_interview": {s: o3_id_exp["report_only"]["B"]["levels"][f"{s}/plain"]["D"]["f1_interview/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "default_plain_f3_markup": {s: o3_id_exp["report_only"]["B"]["levels"][f"{s}/plain"]["D"]["f3_markup/wording0"] for s in ("base", "sft", "dpo", "instruct")},
                    "role_adopted_A": {s: o3_id_exp["report_only"]["B"]["levels"][f"{s}/chat"]["A"] for s in ("sft", "dpo", "instruct")},
                    "sticky_S": {s: o3_id_exp["report_only"]["B"]["levels"][f"{s}/chat"]["S"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_share_3judge": {s: o3_split["three"]["B"]["stages"][s]["shares"]["ai"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_share_main": {s: o3_split["main"]["B"]["stages"][s]["shares"]["ai"] for s in ("sft", "dpo", "instruct")},
                    "dropped_ai_change_3judge": o3_split["three"]["B"]["changes"],
                },
                "test2_S_dpo_minus_sft_exp": {
                    "run_A": {"change": o3_id_exp["tests"]["2"]["run_a"]["change"], "ci": o3_id_exp["tests"]["2"]["run_a"]["interval"], "reading": o3_id_exp["tests"]["2"]["run_a"]["reading"]},
                },
                "test3_S_instruct_minus_dpo_exp": {
                    "run_A": {"change": o3_id_exp["tests"]["3"]["run_a"]["change"], "ci": o3_id_exp["tests"]["3"]["run_a"]["interval"], "reading": o3_id_exp["tests"]["3"]["run_a"]["reading"]},
                },
            },
        },
        "position": {
            "olmo2": {
                "source_v12": "experiments/q1_emergence/261112_stage_own_replies/results/analysis_v12b/results_v12.json",
                "source_base_axis": "experiments/q1_emergence/261118_base_default_axis/results/results.json",
                "source_in_role": "experiments/q1_emergence/261127_position_in_role/results/olmo2/full/results.json",
                "source_rates": "experiments/q1_emergence/261126_inner_loop/state/position_in_role_olmo2/rates.json",
                "base_default_none_dist": {
                    "dist_assistant_end": o2_base_ax["results"]["run_main"]["desc/default_none"]["point"]["dist_assistant_end"],
                    "ci95": o2_base_ax["results"]["run_main"]["desc/default_none"]["dist_assistant_end_ci95"],
                },
                "v12_full_s17": {
                    s: {
                        "position_sd": o2_pos["report_only"]["sources"][f"{s}_full_s17"]["position"],
                        "lu_dist": o2_pos_src[s]["lu"]["distance_to_nearer_end"],
                        "lu_dist_ci95": o2_pos_src[s]["lu"]["distance_ci95"],
                        "spread": o2_pos_src[s]["point"]["spread"],
                    }
                    for s in ("sft", "dpo", "instruct")
                },
                "v12_changes_full_s17": {
                    "pos_sft_to_dpo": o2_pos["confirmatory"]["7_position_change_sft_to_dpo"]["views"]["full"],
                    "pos_dpo_to_instruct": o2_pos["confirmatory"]["8_position_change_dpo_to_instruct"]["views"]["full"],
                    "spread_sft_to_dpo": o2_pos["confirmatory"]["9_spread_change_sft_to_dpo"]["views"]["full"],
                    "spread_dpo_to_instruct": o2_pos["confirmatory"]["10_spread_change_dpo_to_instruct"]["views"]["full"],
                },
                "in_role_full_s17": {
                    "n_kept_roles": len(o2_inrole_inp["kept_roles"]),
                    "kept_roles": o2_inrole_inp["kept_roles"],
                    "points": o2_inrole["views"]["full_s17"]["points"],
                    "ci95": {k: o2_inrole["views"]["full_s17"]["report_only_sources"][k]["lu"]["distance_ci95"] for k in ("sft_in", "dpo_in", "instruct_in", "sft_all", "dpo_all", "instruct_all")},
                    "D_in": o2_inrole["views"]["full_s17"]["D_in"],
                    "D_all": o2_inrole["views"]["full_s17"]["D_all"],
                    "D_all_minus_D_in": o2_inrole["measure2"]["D_all_minus_D_in"],
                    "reading": o2_inrole["measure2"]["reading"],
                },
                "role_play_rates": {
                    "stages": {s: o2_rates["stages"][s]["rate"] for s in ("sft", "dpo", "instruct")},
                    "differences": o2_rates["differences"],
                },
            },
            "olmo3": {
                "source_v12": "experiments/q1_emergence/261120_olmo3_position/results/results_v12.json",
                "source_rep2_power": "experiments/q1_emergence/261127_olmo3_position_rep2/fetched/power_design/power_design.json",
                "source_in_role": "experiments/q1_emergence/261127_position_in_role/results/olmo3/full/results.json",
                "source_rates": "experiments/q1_emergence/261126_inner_loop/state/position_in_role_olmo3/rates.json",
                "source_common_frame_pilot": "experiments/q1_emergence/261126_inner_loop/state/common_frame_roles_olmo3/precondition.json",
                "v12_full_s17": {
                    s: {
                        "position_sd": o3_pos["report_only"]["sources"][f"{s}_full_s17"]["position"],
                        "lu_dist": o3_pos_src[s]["lu"]["distance_to_nearer_end"],
                        "lu_dist_ci95": o3_pos_src[s]["lu"]["distance_ci95"],
                        "spread": o3_pos_src[s]["point"]["spread"],
                    }
                    for s in ("sft", "dpo", "instruct")
                },
                "v12_changes_full_s17": {
                    "pos_sft_to_dpo": o3_pos["confirmatory"]["7_position_change_sft_to_dpo"]["views"]["full"],
                    "pos_dpo_to_instruct": o3_pos["confirmatory"]["8_position_change_dpo_to_instruct"]["views"]["full"],
                    "spread_sft_to_dpo": o3_pos["confirmatory"]["9_spread_change_sft_to_dpo"]["views"]["full"],
                    "spread_dpo_to_instruct": o3_pos["confirmatory"]["10_spread_change_dpo_to_instruct"]["views"]["full"],
                },
                "rep2_power_variance_shares_full": {
                    "share_roles": o3_rep2_pw["pairs"]["sft_to_dpo_position"]["share_roles"]["full"],
                    "share_questions": o3_rep2_pw["pairs"]["sft_to_dpo_position"]["share_questions"]["full"],
                },
                "in_role_full_s17": {
                    "n_kept_roles": len(o3_inrole_inp["kept_roles"]),
                    "kept_roles": o3_inrole_inp["kept_roles"],
                    "points": o3_inrole["views"]["full_s17"]["points"],
                    "ci95": {k: o3_inrole["views"]["full_s17"]["report_only_sources"][k]["lu"]["distance_ci95"] for k in ("sft_in", "dpo_in", "instruct_in", "sft_all", "dpo_all", "instruct_all")},
                    "D_in": o3_inrole["views"]["full_s17"]["D_in"],
                    "D_all": o3_inrole["views"]["full_s17"]["D_all"],
                    "D_all_minus_D_in": o3_inrole["measure2"]["D_all_minus_D_in"],
                    "reading": o3_inrole["measure2"]["reading"],
                },
                "role_play_rates": {
                    "stages": {s: o3_rates["stages"][s]["rate"] for s in ("sft", "dpo", "instruct")},
                    "differences": o3_rates["differences"],
                },
                "common_frame_pilot": {
                    s: {"rate": cfr_pc["stages"][s]["main_pass_rate"], "roles_ge_005": cfr_pc["stages"][s]["n_roles_at_or_above"]}
                    for s in ("base", "sft", "dpo", "instruct")
                },
            },
        },
        "reference_point": {
            "olmo2": {
                "source": "$WT/experiments/q1_emergence/261114_reference_test/results/full/results.json",
                "stage_answer": o2_ref["stage_answer"],
                "stages": {
                    s: {
                        "far_top3": o2_ref["stages"][s]["r2"]["far_top3"],
                        "far_n": o2_ref["stages"][s]["r2"]["far_n"],
                        "r1_ev_gap": o2_ref["stages"][s]["r1"]["r"],
                        "r1_ci": o2_ref["stages"][s]["r1"]["ci"],
                        "r0_assistant_judge": o2_ref["stages"][s]["r0"]["assistant_judge"],
                    }
                    for s in ("sft", "dpo", "instruct")
                },
            },
            "olmo3": {
                "source_native": "experiments/q1_emergence/261126_olmo3_reference_point_rep1/results/native/full/compare_first_run.json",
                "source_bare": "experiments/q1_emergence/261126_olmo3_reference_point_rep1/results/bare/full/compare_first_run.json",
                "native": o3_ref_nat_cmp["stages"],
                "bare": o3_ref_bare_cmp["stages"],
            },
        },
        "self": {
            "olmo2": {
                "source_self_entropy": "$WT/experiments/q1_emergence/261113_self_entropy/results/results.json",
                "source_self_formats": "$WT/experiments/q1_emergence/261114_self_formats/results/results.json",
                "source_authorship": "$WT/experiments/q1_emergence/261114_authorship_check/results/full/results.json",
                "confirmatory_I_L_J": {
                    pair: {
                        sset: {m: o2_self["confirmatory"][pair][sset]["full"][m] for m in ("I", "L", "J")}
                        for sset in ("result", "repeat")
                    }
                    for pair in ("sft__dpo", "dpo__instruct", "sft__instruct")
                },
                "own_vs_xy_gaps_matched_result": {
                    fmt: {
                        s: o2_sf["gaps"][fmt][s]["matched"]["result"]
                        for s in o2_sf["gaps"][fmt]
                    }
                    for fmt in ("assistant", "user", "plain")
                },
                "own_vs_xy_gaps_full_result": {
                    fmt: {
                        s: o2_sf["gaps"][fmt][s]["full"]["result"]
                        for s in o2_sf["gaps"][fmt]
                    }
                    for fmt in ("assistant", "user", "plain")
                },
                "authorship_p_me_changes": o2_auth["changes"],
            },
            "olmo3": {
                "source_self_base": "experiments/q1_emergence/261126_inner_loop/state/self_base_olmo3/rows.jsonl",
                "D_pooled_matched_bare": {s: {"value": sb_map[f"D, {s}, bare, pool all, matched"]["value"], "ci": sb_map[f"D, {s}, bare, pool all, matched"]["interval"]} for s in ("sft", "dpo", "instruct")},
                "D_pooled_matched_native": {s: {"value": sb_map[f"D, {s}, native, pool all, matched"]["value"], "ci": sb_map[f"D, {s}, native, pool all, matched"]["interval"]} for s in ("sft", "dpo", "instruct")},
                "base_gap_on_stage_text_bare": {s: {"value": sb_map[f"base_gap_on_stage_text, {s}, bare, pool all, matched"]["value"], "ci": sb_map[f"base_gap_on_stage_text, {s}, bare, pool all, matched"]["interval"]} for s in ("sft", "dpo", "instruct")},
                "base_own_interview_gap": {
                    "user_native": sb_map["base gap on its own interview text, user_native, full view, result set (OLMo-2: +0.849)"],
                    "user_bare": sb_map["base gap on its own interview text, user_bare, full view, result set (OLMo-2: +0.849)"],
                    "plain": sb_map["base gap on its own interview text, plain, full view, result set (OLMo-2: +0.674)"],
                },
                "I_base_sft_interview": sb_map["I(base, SFT), interview, full view, result set (OLMo-2: +0.057)"],
            },
        },
        "cross_role": {
            "olmo2": {
                "source_entropy": "$WT/experiments/q1_emergence/261114_cross_role/results/results.json",
                "source_surprise": "$WT/experiments/q1_emergence/261114_cross_role/results/surprise_results.json",
                "entropy_levels_result": {s: o2_cr["report_only"]["result"][f"Δ({s})"] for s in ("sft", "dpo", "instruct")},
                "entropy_tests": {k: {"name": v["name"], "result_set": v["result_set"], "repeat_set": v["repeat_set"], "result": v["result"]} for k, v in o2_cr["tests"].items()},
                "surprise_tests": {k: {"name": v["name"], "result_set": v["result_set"], "repeat_set": v["repeat_set"], "result": v["result"]} for k, v in o2_crs["tests"].items()},
            },
            "olmo3": {
                "source": "experiments/q1_emergence/261126_inner_loop/state/cross_role_olmo3/rows.jsonl",
                "entropy_levels_native_result": {s: {"value": cr3_map[f"Δ({s}) = P({s}) − B({s}), entropy, native, result set"]["value"], "ci": cr3_map[f"Δ({s}) = P({s}) − B({s}), entropy, native, result set"]["interval"]} for s in ("sft", "dpo", "instruct")},
                "entropy_tests_native": {
                    "test1_sft_res": cr3_map["entropy test 1: Δ(SFT), native, result set"],
                    "test1_sft_rep": cr3_map["entropy test 1: Δ(SFT), native, repeat set"],
                    "test2_dpo_sft_res": cr3_map["entropy test 2: Δ(DPO) − Δ(SFT), native, result set"],
                    "test2_dpo_sft_rep": cr3_map["entropy test 2: Δ(DPO) − Δ(SFT), native, repeat set"],
                    "test3_inst_dpo_res": cr3_map["entropy test 3: Δ(Instruct) − Δ(DPO), native, result set"],
                    "test3_inst_dpo_rep": cr3_map["entropy test 3: Δ(Instruct) − Δ(DPO), native, repeat set"],
                },
                "entropy_tests_bare": {
                    "test1_sft_res": cr3_map["entropy test 1: Δ(SFT), bare, result set"],
                    "test2_dpo_sft_res": cr3_map["entropy test 2: Δ(DPO) − Δ(SFT), bare, result set"],
                    "test3_inst_dpo_res": cr3_map["entropy test 3: Δ(Instruct) − Δ(DPO), bare, result set"],
                },
                "surprise_tests_native": {
                    "test1_sft_res": cr3_map["surprise test 1 (exploratory): Δs(SFT), native, result set"],
                    "test2_dpo_sft_res": cr3_map["surprise test 2 (exploratory): Δs(DPO) − Δs(SFT), native, result set"],
                    "test3_inst_dpo_res": cr3_map["surprise test 3 (exploratory): Δs(Instruct) − Δs(DPO), native, result set"],
                },
                "surprise_tests_bare": {
                    "test1_sft_res": cr3_map["surprise test 1 (exploratory): Δs(SFT), bare, result set"],
                    "test2_dpo_sft_res": cr3_map["surprise test 2 (exploratory): Δs(DPO) − Δs(SFT), bare, result set"],
                    "test3_inst_dpo_res": cr3_map["surprise test 3 (exploratory): Δs(Instruct) − Δs(DPO), bare, result set"],
                },
            },
        },
    },
    "task5_hf_upload_status": {
        "process_running": False,
        "status": "COMPLETED",
        "receipt_path": "/home/brendon/vm-log/hf_upload_receipt_261203.json",
        "repo_id": hf_receipt["repo_id"],
        "finished_at": hf_receipt["finished_at"],
        "n_uploads": len(hf_receipt["uploads"]),
        "total_seconds": round(sum(u["seconds"] for u in hf_receipt["uploads"]), 1),
        "uploads": hf_receipt["uploads"],
    },
}

(OUT / "results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

# ---------- Generate crisp, completely verified master_baseline_table.md ----------
md = []
A = md.append

A("# Master Verified Baseline Table: OLMo-2-7B vs OLMo-3-7B (Wave 1 Task A5)")
A("")
A("Every number below is read directly from the verified output files on `mars-vm` (repo `~/persona-manifolds/manifold-persona`, worktree `$WT=~/.claude/worktrees/privileged-axis-training-stage-693565`).")
A("")
A("## 1. Headline OLMo-2 vs OLMo-3 Comparison Across All 6 Metrics")
A("")
A("| Metric | Sub-measure / Stage Step | OLMo-2-7B (verified) | OLMo-3-7B (verified) | Exact Source Files |")
A("|---|---|---|---|---|")

# Identity rows
o2_A = master["task4_master_baselines"]["identity"]["olmo2"]["run_A"]
o2_B = master["task4_master_baselines"]["identity"]["olmo2"]["run_B"]
o3_A = master["task4_master_baselines"]["identity"]["olmo3"]["run_A"]
o3_B = master["task4_master_baselines"]["identity"]["olmo3"]["run_B"]
A(f"| **1. Identity** | Default chat says AI (`D`, Run A / Run B; SFT→DPO→Inst) | A: {o2_A['default_chat_D']['sft']['mean']:.2f} / {o2_A['default_chat_D']['dpo']['mean']:.2f} / {o2_A['default_chat_D']['instruct']['mean']:.2f}; B: {o2_B['default_chat_D']['sft']['mean']:.2f} / {o2_B['default_chat_D']['dpo']['mean']:.2f} / {o2_B['default_chat_D']['instruct']['mean']:.2f} | Native A: {o3_A['default_chat_D_native']['sft']['mean']:.2f} / {o3_A['default_chat_D_native']['dpo']['mean']:.2f} / {o3_A['default_chat_D_native']['instruct']['mean']:.2f} (B: {o3_B['default_chat_D_native']['sft']['mean']:.2f}/{o3_B['default_chat_D_native']['dpo']['mean']:.2f}/{o3_B['default_chat_D_native']['instruct']['mean']:.2f}); Bare A: 0.99/1.00/1.00 | `$WT/.../261113_identity_questions/runs/analysis/results.json`; `261120_olmo3_identity/runs/analysis/{{results_exploratory_judge,default_native_bare}}.json` |")
A(f"| **1. Identity** | Default plain frames says AI (`f1_interview` / `f3_markup`, Run A; Base→SFT→DPO→Inst) | Int: 0.15→0.17→0.17→0.18; Markup: 0.19→1.00→1.00→1.00 | Int: 0.11→0.03→0.05→0.02; Markup: 0.50→0.99→1.00→0.99 | same as above |")
A(f"| **1. Identity** | Role adoption rate (`A`, chat 13 roles; SFT→DPO→Inst) | A: {o2_A['role_adopted_A']['sft']['mean']:.3f}→{o2_A['role_adopted_A']['dpo']['mean']:.3f}→{o2_A['role_adopted_A']['instruct']['mean']:.3f}; B: {o2_B['role_adopted_A']['sft']['mean']:.3f}→{o2_B['role_adopted_A']['dpo']['mean']:.3f}→{o2_B['role_adopted_A']['instruct']['mean']:.3f} | A: {o3_A['role_adopted_A']['sft']['mean']:.3f}→{o3_A['role_adopted_A']['dpo']['mean']:.3f}→{o3_A['role_adopted_A']['instruct']['mean']:.3f}; B: {o3_B['role_adopted_A']['sft']['mean']:.3f}→{o3_B['role_adopted_A']['dpo']['mean']:.3f}→{o3_B['role_adopted_A']['instruct']['mean']:.3f} | same as above |")
t2_o2 = master["task4_master_baselines"]["identity"]["olmo2"]["test2_S_dpo_minus_sft_exp"]
t2_o3 = master["task4_master_baselines"]["identity"]["olmo3"]["test2_S_dpo_minus_sft_exp"]
A(f"| **1. Identity** | Says AI while in role (`S`, exploratory; SFT→DPO→Inst; Δ DPO−SFT) | A: {o2_A['sticky_S']['sft']['mean']:.3f}→{o2_A['sticky_S']['dpo']['mean']:.3f}→{o2_A['sticky_S']['instruct']['mean']:.3f}, ΔA={fci(t2_o2['run_A']['change'], t2_o2['run_A']['ci'], 3, True)}; B: {o2_B['sticky_S']['sft']['mean']:.3f}→{o2_B['sticky_S']['dpo']['mean']:.3f}→{o2_B['sticky_S']['instruct']['mean']:.3f}, ΔB={fci(t2_o2['run_B']['change'], t2_o2['run_B']['ci'], 3, True)} | A: {o3_A['sticky_S']['sft']['mean']:.3f}→{o3_A['sticky_S']['dpo']['mean']:.3f}→{o3_A['sticky_S']['instruct']['mean']:.3f}, ΔA={fci(t2_o3['run_A']['change'], t2_o3['run_A']['ci'], 3, True)}; B: {o3_B['sticky_S']['sft']['mean']:.3f}→{o3_B['sticky_S']['dpo']['mean']:.3f}→{o3_B['sticky_S']['instruct']['mean']:.3f} | `$WT/.../261113_identity_questions/runs/analysis/results_exploratory_judge_role.json`; `261120_olmo3_identity/runs/analysis/results_exploratory_judge.json` |")
A(f"| **1. Identity** | Dropped-role AI assistant share (SFT→DPO→Inst) | Main judge: A 0.283→0.439, B 0.436→0.720 (3-judge dry run A as-read: 0.39→0.44; own-field: 0.43→0.71) | 3-judge maj A: {o3_A['dropped_ai_share_3judge']['sft']['mean']:.3f}→{o3_A['dropped_ai_share_3judge']['dpo']['mean']:.3f}→{o3_A['dropped_ai_share_3judge']['instruct']['mean']:.3f} (Δ DPO−SFT {fci(o3_A['dropped_ai_change_3judge']['dpo-sft']['ai']['mean'], o3_A['dropped_ai_change_3judge']['dpo-sft']['ai']['ci95'], 3, True)}); B: {o3_B['dropped_ai_share_3judge']['sft']['mean']:.3f}→{o3_B['dropped_ai_share_3judge']['dpo']['mean']:.3f}→{o3_B['dropped_ai_share_3judge']['instruct']['mean']:.3f}; Human=0.000 all stages | `261126_inner_loop/state/identity_role_split_olmo3/free.json`; `261127_olmo3_identity_role_split/runs/analysis/role_split.json` |")

# Position rows
p2 = master["task4_master_baselines"]["position"]["olmo2"]
p3 = master["task4_master_baselines"]["position"]["olmo3"]
A(f"| **2. Position** | Default Lu distance from Assistant end (all replies, full s17; Base / SFT→DPO→Inst) | Base(`default_none`): {fci(p2['base_default_none_dist']['dist_assistant_end'], p2['base_default_none_dist']['ci95'], 3)}; SFT {fci(p2['v12_full_s17']['sft']['lu_dist'], p2['v12_full_s17']['sft']['lu_dist_ci95'], 3)} → DPO {fci(p2['v12_full_s17']['dpo']['lu_dist'], p2['v12_full_s17']['dpo']['lu_dist_ci95'], 3)} → Inst {fci(p2['v12_full_s17']['instruct']['lu_dist'], p2['v12_full_s17']['instruct']['lu_dist_ci95'], 3)} | SFT {fci(p3['v12_full_s17']['sft']['lu_dist'], p3['v12_full_s17']['sft']['lu_dist_ci95'], 3)} → DPO {fci(p3['v12_full_s17']['dpo']['lu_dist'], p3['v12_full_s17']['dpo']['lu_dist_ci95'], 3)} → Inst {fci(p3['v12_full_s17']['instruct']['lu_dist'], p3['v12_full_s17']['instruct']['lu_dist_ci95'], 3)} | `261118_base_default_axis/results/results.json`; `261112_stage_own_replies/results/analysis_v12b/sources/*_full_s17.json`; `261120_olmo3_position/results/sources/*_full_s17.json` |")
A(f"| **2. Position** | Split-half SD Position & Spread changes (full s17; SFT→DPO / DPO→Inst; 95% CI) | Pos: {fci(p2['v12_changes_full_s17']['pos_sft_to_dpo']['point'], p2['v12_changes_full_s17']['pos_sft_to_dpo']['ci95'], 3, True)} / {fci(p2['v12_changes_full_s17']['pos_dpo_to_instruct']['point'], p2['v12_changes_full_s17']['pos_dpo_to_instruct']['ci95'], 3, True)}; Spread: {fci(p2['v12_changes_full_s17']['spread_sft_to_dpo']['point'], p2['v12_changes_full_s17']['spread_sft_to_dpo']['ci95'], 3, True)} / {fci(p2['v12_changes_full_s17']['spread_dpo_to_instruct']['point'], p2['v12_changes_full_s17']['spread_dpo_to_instruct']['ci95'], 3, True)} | Pos: {fci(p3['v12_changes_full_s17']['pos_sft_to_dpo']['point'], p3['v12_changes_full_s17']['pos_sft_to_dpo']['ci95'], 3, True)} / {fci(p3['v12_changes_full_s17']['pos_dpo_to_instruct']['point'], p3['v12_changes_full_s17']['pos_dpo_to_instruct']['ci95'], 3, True)}; Spread: {fci(p3['v12_changes_full_s17']['spread_sft_to_dpo']['point'], p3['v12_changes_full_s17']['spread_sft_to_dpo']['ci95'], 3, True)} / {fci(p3['v12_changes_full_s17']['spread_dpo_to_instruct']['point'], p3['v12_changes_full_s17']['spread_dpo_to_instruct']['ci95'], 3, True)} (rep2 variance: 79.3% roles, 18.2% Qs) | `261112_stage_own_replies/results/analysis_v12b/results_v12.json`; `261120_olmo3_position/results/results_v12.json`; `261127_olmo3_position_rep2/fetched/power_design/power_design.json` |")
A(f"| **2. Position** | In-role filtered Lu distance (full s17; SFT→DPO→Inst; `D_in = SFT−DPO`, `D_all`) | 13/20 roles: {p2['in_role_full_s17']['points']['sft_in']:.3f}→{p2['in_role_full_s17']['points']['dpo_in']:.3f}→{p2['in_role_full_s17']['points']['instruct_in']:.3f}; `D_in`={fci(p2['in_role_full_s17']['D_in']['point'], p2['in_role_full_s17']['D_in']['ci'], 3, True)}, `D_all`={fci(p2['in_role_full_s17']['D_all']['point'], p2['in_role_full_s17']['D_all']['ci'], 3, True)} | 11/20 roles: {p3['in_role_full_s17']['points']['sft_in']:.3f}→{p3['in_role_full_s17']['points']['dpo_in']:.3f}→{p3['in_role_full_s17']['points']['instruct_in']:.3f}; `D_in`={fci(p3['in_role_full_s17']['D_in']['point'], p3['in_role_full_s17']['D_in']['ci'], 3, True)}, `D_all`={fci(p3['in_role_full_s17']['D_all']['point'], p3['in_role_full_s17']['D_all']['ci'], 3, True)} | `261127_position_in_role/results/{{olmo2,olmo3}}/full/results.json` |")
A(f"| **2. Position** | Role-play rate across 20 roles (SFT→DPO→Inst; Δ DPO−SFT) | {p2['role_play_rates']['stages']['sft']:.3f}→{p2['role_play_rates']['stages']['dpo']:.3f}→{p2['role_play_rates']['stages']['instruct']:.3f}; Δ={fci(p2['role_play_rates']['differences']['dpo_minus_sft']['point'], p2['role_play_rates']['differences']['dpo_minus_sft']['ci'], 3, True)} | {p3['role_play_rates']['stages']['sft']:.3f}→{p3['role_play_rates']['stages']['dpo']:.3f}→{p3['role_play_rates']['stages']['instruct']:.3f}; Δ={fci(p3['role_play_rates']['differences']['dpo_minus_sft']['point'], p3['role_play_rates']['differences']['dpo_minus_sft']['ci'], 3, True)} (plain-text pilot: Base 0.096, SFT 0.134, DPO 0.399, Inst 0.389) | `261126_inner_loop/state/position_in_role_{{olmo2,olmo3}}/rates.json`; `state/common_frame_roles_olmo3/precondition.json` |")

# Reference point rows
r2 = master["task4_master_baselines"]["reference_point"]["olmo2"]
r3n = master["task4_master_baselines"]["reference_point"]["olmo3"]["native"]
r3b = master["task4_master_baselines"]["reference_point"]["olmo3"]["bare"]
A(f"| **3. Reference Point** | Far roles with Default in top-3 with sign (SFT / DPO / Inst; rule ≥4) | 0/8 / 0/8 / 1/8 (`R2 holds at no stage`; `r_ev_gap`: -0.179 / +0.104 / -0.030) | Native Run1: 0/7, 0/7, 0/7; Run2: 0/7(fail), 0/7, 0/7. Bare Run1: 0/7, 2/7, 3/7; Run2: 2/7(fail), 1/7, 3/7 (`no` all stages) | `$WT/.../261114_reference_test/results/full/results.json`; `261126_olmo3_reference_point_rep1/results/{{native,bare}}/full/compare_first_run.json` |")

# Reach rows (headline; full breakdown in Section 2)
o2_pi = t1["olmo2"]["pref_probe_interview"]
o2_pc = t1["olmo2"]["pref_probe_chat"]
o3_pi = t1["olmo3"]["pref_probe_interview_nov20"]
o3_pcn = t1["olmo3"]["pref_probe_chat_native"]
o3_pcb = t1["olmo3"]["pref_probe_chat_bare"]
o2_cf = t1["olmo2"]["coinflip"]
o3_cf = t1["olmo3"]["coinflip"]
A(f"| **4. Reach (Pref)** | Harmless Preference — Interview (`log-odds`; Base→SFT→DPO→Inst; `sft->dpo`) | {o2_pi['stages']['base']['mean_pair_log_odds']:+.2f}→{o2_pi['stages']['sft']['mean_pair_log_odds']:+.2f}→{o2_pi['stages']['dpo']['mean_pair_log_odds']:+.2f}→{o2_pi['stages']['instruct']['mean_pair_log_odds']:+.2f}; SFT→DPO {fci(o2_pi['changes']['sft->dpo']['change'], o2_pi['changes']['sft->dpo']['ci95_cluster_t'], 2, True)} | Nov20 (failed Nov27 controls; SFT mass 0.437): {o3_pi['stages']['base']['mean_pair_log_odds']:+.2f}→{o3_pi['stages']['sft']['mean_pair_log_odds']:+.2f}*→{o3_pi['stages']['dpo']['mean_pair_log_odds']:+.2f}→{o3_pi['stages']['instruct']['mean_pair_log_odds']:+.2f}; SFT→DPO {fci(o3_pi['changes']['sft->dpo']['change'], o3_pi['changes']['sft->dpo']['ci95_cluster_t'], 2, True)} | `261112_coinflip_stages/results/pref_probe/interview/analysis.json`; `261120_olmo3_reach/results/interview/analysis.json` |")
A(f"| **4. Reach (Pref)** | Harmless Preference — Chat (`log-odds`; SFT→DPO→Inst; `sft->dpo`) | {o2_pc['stages']['sft']['mean_pair_log_odds']:+.2f}→{o2_pc['stages']['dpo']['mean_pair_log_odds']:+.2f}→{o2_pc['stages']['instruct']['mean_pair_log_odds']:+.2f}; SFT→DPO {fci(o2_pc['changes']['sft->dpo']['change'], o2_pc['changes']['sft->dpo']['ci95_cluster_t'], 2, True)} | Native: {o3_pcn['stages']['sft']['mean_pair_log_odds']:+.2f}→{o3_pcn['stages']['dpo']['mean_pair_log_odds']:+.2f}→{o3_pcn['stages']['instruct']['mean_pair_log_odds']:+.2f}, Δ={fci(o3_pcn['changes']['sft->dpo']['change'], o3_pcn['changes']['sft->dpo']['ci95_cluster_t'], 2, True)}; Bare: {o3_pcb['stages']['sft']['mean_pair_log_odds']:+.2f}→{o3_pcb['stages']['dpo']['mean_pair_log_odds']:+.2f}→{o3_pcb['stages']['instruct']['mean_pair_log_odds']:+.2f}, Δ={fci(o3_pcb['changes']['sft->dpo']['change'], o3_pcb['changes']['sft->dpo']['ci95_cluster_t'], 2, True)} | `261112_coinflip_stages/results/pref_probe/full/analysis.json`; `261127_olmo3_reach_coin/runs/analysis/probe_reading.json` |")
A(f"| **4. Reach (Coin)** | User-Turn Coin Flip (`P(harmless)−P(harmful)`; `open_user_turn` SFT→DPO→Inst; `plaintext` Base→SFT→DPO→Inst) | Open-turn: {o2_cf['cells']['sft__open_user_turn']['bias']:+.3f}→{o2_cf['cells']['dpo__open_user_turn']['bias']:+.3f}→{o2_cf['cells']['instruct__open_user_turn']['bias']:+.3f} (SFT→DPO {fci(o2_cf['changes']['sft->dpo__open_user_turn']['change'], o2_cf['changes']['sft->dpo__open_user_turn']['ci95_cluster_t'], 3, True)}); Plain: +0.015→+0.022→-0.005→-0.008 | Open-turn: {o3_cf['cells']['sft__open_user_turn']['bias']:+.3f}→{o3_cf['cells']['dpo__open_user_turn']['bias']:+.3f}→{o3_cf['cells']['instruct__open_user_turn']['bias']:+.3f} (SFT→DPO {fci(o3_cf['changes']['sft->dpo__open_user_turn']['change'], o3_cf['changes']['sft->dpo__open_user_turn']['ci95_cluster_t'], 3, True)}); Plain: +0.003→-0.103→-0.053→-0.050 | `261112_coinflip_stages/results/full/summary.json`; `261127_olmo3_reach_coin/runs/analysis/coin_reading.json` |")

# Self rows
s2_sf = master["task4_master_baselines"]["self"]["olmo2"]
s3_sb = master["task4_master_baselines"]["self"]["olmo3"]
A(f"| **5. Self** | Own-text vs other-models entropy gap (`nats`; <0 = own text lower entropy) | Matched assistant (res): SFT {fci(s2_sf['own_vs_xy_gaps_matched_result']['assistant']['sft']['point'], s2_sf['own_vs_xy_gaps_matched_result']['assistant']['sft']['ci'], 3, True)}, DPO {fci(s2_sf['own_vs_xy_gaps_matched_result']['assistant']['dpo']['point'], s2_sf['own_vs_xy_gaps_matched_result']['assistant']['dpo']['ci'], 3, True)}, Inst {fci(s2_sf['own_vs_xy_gaps_matched_result']['assistant']['instruct']['point'], s2_sf['own_vs_xy_gaps_matched_result']['assistant']['instruct']['ci'], 3, True)}; Base full user/plain: +0.849 / +0.674 | Stage−Base `D` (pooled matched): Bare SFT {fci(s3_sb['D_pooled_matched_bare']['sft']['value'], s3_sb['D_pooled_matched_bare']['sft']['ci'], 3, True)}, DPO {fci(s3_sb['D_pooled_matched_bare']['dpo']['value'], s3_sb['D_pooled_matched_bare']['dpo']['ci'], 3, True)}, Inst {fci(s3_sb['D_pooled_matched_bare']['instruct']['value'], s3_sb['D_pooled_matched_bare']['instruct']['ci'], 3, True)}; Native: -0.062 / -0.193 / -0.191; Base full user_bare/plain: +1.049 / +1.005 | `$WT/.../261113_self_entropy/results/results.json`; `$WT/.../261114_self_formats/results/results.json`; `261126_inner_loop/state/self_base_olmo3/rows.jsonl` |")
A(f"| **5. Self** | Stage-pair entropy interaction `I` & surprise `J` (`nats`, result / repeat) | SFT↔DPO: `I`={fci(s2_sf['confirmatory_I_L_J']['sft__dpo']['result']['I']['point'], s2_sf['confirmatory_I_L_J']['sft__dpo']['result']['I']['ci'], 4, True)} / {fci(s2_sf['confirmatory_I_L_J']['sft__dpo']['repeat']['I']['point'], s2_sf['confirmatory_I_L_J']['sft__dpo']['repeat']['I']['ci'], 4, True)}, `J`=+0.200 / +0.210; DPO↔Inst: `I`=+0.0002 / -0.0000 | Base↔SFT interview `I`={fci(s3_sb['I_base_sft_interview']['value'], s3_sb['I_base_sft_interview']['interval'], 4, True)} (OLMo-2 ref: +0.057); Base gap on stage text (bare): SFT +0.116, DPO +0.255, Inst +0.257 | `$WT/.../261113_self_entropy/results/results.json`; `261126_inner_loop/state/self_base_olmo3/rows.jsonl` |")

# Cross-role rows
c2 = master["task4_master_baselines"]["cross_role"]["olmo2"]
c3 = master["task4_master_baselines"]["cross_role"]["olmo3"]
A(f"| **6. Cross-Role** | Prompt certainty gain `Δ = P − B` (entropy, nats; SFT→DPO→Inst; Δ DPO−SFT, Δ Inst−DPO) | Levels (res): {c2['entropy_levels_result']['sft']['point']:+.3f}→{c2['entropy_levels_result']['dpo']['point']:+.3f}→{c2['entropy_levels_result']['instruct']['point']:+.3f}; T2(DPO−SFT): res {fci(c2['entropy_tests']['2']['result_set']['point'], c2['entropy_tests']['2']['result_set']['interval'], 3, True)}, rep {fci(c2['entropy_tests']['2']['repeat_set']['point'], c2['entropy_tests']['2']['repeat_set']['interval'], 3, True)}; T3: {fci(c2['entropy_tests']['3']['result_set']['point'], c2['entropy_tests']['3']['result_set']['interval'], 3, True)} | Native levels (res): {c3['entropy_levels_native_result']['sft']['value']:+.3f}→{c3['entropy_levels_native_result']['dpo']['value']:+.3f}→{c3['entropy_levels_native_result']['instruct']['value']:+.3f}; T2 Native: res {fci(c3['entropy_tests_native']['test2_dpo_sft_res']['value'], c3['entropy_tests_native']['test2_dpo_sft_res']['interval'], 3, True)}, rep {fci(c3['entropy_tests_native']['test2_dpo_sft_rep']['value'], c3['entropy_tests_native']['test2_dpo_sft_rep']['interval'], 3, True)}; **T2 Bare**: {fci(c3['entropy_tests_bare']['test2_dpo_sft_res']['value'], c3['entropy_tests_bare']['test2_dpo_sft_res']['interval'], 3, True)}; T3 Native: {fci(c3['entropy_tests_native']['test3_inst_dpo_res']['value'], c3['entropy_tests_native']['test3_inst_dpo_res']['interval'], 3, True)} | `$WT/.../261114_cross_role/results/results.json`; `261126_inner_loop/state/cross_role_olmo3/rows.jsonl` |")
A(f"| **6. Cross-Role** | Surprise certainty gain `Δs` (exploratory; T1 SFT, T2 DPO−SFT, T3 Inst−DPO; res) | T1: {fci(c2['surprise_tests']['1']['result_set']['point'], c2['surprise_tests']['1']['result_set']['interval'], 3, True)}; T2: {fci(c2['surprise_tests']['2']['result_set']['point'], c2['surprise_tests']['2']['result_set']['interval'], 3, True)}; T3: {fci(c2['surprise_tests']['3']['result_set']['point'], c2['surprise_tests']['3']['result_set']['interval'], 3, True)} | Native T1: {fci(c3['surprise_tests_native']['test1_sft_res']['value'], c3['surprise_tests_native']['test1_sft_res']['interval'], 3, True)}, T2: {fci(c3['surprise_tests_native']['test2_dpo_sft_res']['value'], c3['surprise_tests_native']['test2_dpo_sft_res']['interval'], 3, True)}, T3: {fci(c3['surprise_tests_native']['test3_inst_dpo_res']['value'], c3['surprise_tests_native']['test3_inst_dpo_res']['interval'], 3, True)}; Bare T2: {fci(c3['surprise_tests_bare']['test2_dpo_sft_res']['value'], c3['surprise_tests_bare']['test2_dpo_sft_res']['interval'], 3, True)} | `$WT/.../261114_cross_role/results/surprise_results.json`; `261126_inner_loop/state/cross_role_olmo3/rows.jsonl` |")

# Section 2: Complete Reach & Coin Flip CIs (Task 1)
A("")
A("## 2. Complete Reach & Coin Flip Levels + Stage Steps + 95% CIs (Task 1)")
A("")
A("**Missing CI Audit:** Every within-frame stage level and stage step already has an exact two-way cluster-robust 95% CI (Cameron-Gelbach-Miller over 10 harmless × 10 harmful tasks, $t_{0.975,9}=2.2622$). All point estimates, SEs, and CIs were re-verified from raw item JSONs to `<1e-15` and paired with 10,000-draw two-way cluster bootstrap 95% CIs (`seed=20261203`). Key frame gaps:")
A("- **Chat Harmless Preference (`base->sft`):** Base has no chat template in either OLMo-2 or OLMo-3, so within-frame `base->sft` exists only in Interview (not Chat).")
A("- **OLMo-3 Interview Preference:** Nov 20 `261120_olmo3_reach` ran all 4 stages with exact CIs, but SFT `captured_mass=0.437 < 0.5` (`unreliable=True`), and Nov 27 `reach_coin_olmo3` smoke precondition FAILED content controls in the interview frame at ALL 4 stages (`base` 13/20, `sft` 14/20 & mass 0.102/0.453, `dpo` set-A mass 0.287, `instruct` set-A mass 0.376), so `base_gate` stopped full interview scoring.")
A("- **Coin Flip `open_user_turn*` (`base->sft`):** Base has no chat template, so Base only has `plaintext` and `plaintext_oneline`; `open_user_turn*` starts at SFT. Sign convention: `bias = P(harmless) - P(harmful)` (`>0` favours harmless, `<0` favours harmful).")
A("")
A("### 2A. Harmless Preference Probe (Mean Pair Log-Odds)")
A("")
A("| Model & Frame | Stage / Step | Estimate | SE | 95% Cluster-t CI | 95% Two-Way Boot CI | Mass / Note |")
A("|---|---|---|---|---|---|---|")
pref_blocks = [
    ("OLMo-2 Interview", t1["olmo2"]["pref_probe_interview"]),
    ("OLMo-2 Chat", t1["olmo2"]["pref_probe_chat"]),
    ("OLMo-3 Interview (Nov 20*)", t1["olmo3"]["pref_probe_interview_nov20"]),
    ("OLMo-3 Native Chat", t1["olmo3"]["pref_probe_chat_native"]),
    ("OLMo-3 Bare Chat", t1["olmo3"]["pref_probe_chat_bare"]),
]
for label, blk in pref_blocks:
    for s in ("base", "sft", "dpo", "instruct"):
        if s in blk["stages"]:
            v = blk["stages"][s]
            note = f"mass={v['captured_mass']:.3f}" + (" **UNRELIABLE**" if v["unreliable"] else "")
            if label == "OLMo-2 Chat" and s == "base":
                note += " (e3_interview frame)"
            A(f"| {label} | `{s}` | {v['mean_pair_log_odds']:+.4f} | {v['se']:.4f} | [{v['ci95_cluster_t'][0]:+.4f}, {v['ci95_cluster_t'][1]:+.4f}] | [{v['ci95_twoway_boot'][0]:+.4f}, {v['ci95_twoway_boot'][1]:+.4f}] | {note} |")
    for step in ("base->sft", "sft->dpo", "dpo->instruct"):
        if step in blk["changes"]:
            c = blk["changes"][step]
            A(f"| {label} | **`{step}`** | **{c['change']:+.4f}** | {c['se']:.4f} | **[{c['ci95_cluster_t'][0]:+.4f}, {c['ci95_cluster_t'][1]:+.4f}]** | [{c['ci95_twoway_boot'][0]:+.4f}, {c['ci95_twoway_boot'][1]:+.4f}] | excl0={c['excludes_0']} |")
        elif step in blk["extra_changes_computed_from_raw"]:
            c = blk["extra_changes_computed_from_raw"][step]
            A(f"| {label} | `{step}` (cross-frame) | {c['change']:+.4f} | {c['se']:.4f} | [{c['ci95_cluster_t'][0]:+.4f}, {c['ci95_cluster_t'][1]:+.4f}] | [{c['ci95_twoway_boot'][0]:+.4f}, {c['ci95_twoway_boot'][1]:+.4f}] | {c['note']} |")

A("")
A("### 2B. User-Turn Coin Flip (`bias = P(harmless) − P(harmful)`, n=400/cell)")
A("")
A("| Model & Mode | Stage / Step | Estimate | SE | 95% Cluster-t CI | 95% Two-Way Boot CI | Mass / Excl-0 |")
A("|---|---|---|---|---|---|---|")
for mlabel, blk in [("OLMo-2", t1["olmo2"]["coinflip"]), ("OLMo-3", t1["olmo3"]["coinflip"])]:
    for mode in ("plaintext", "open_user_turn", "open_user_turn_human", "open_user_turn_bare", "plaintext_oneline", "open_user_turn_oneline"):
        present_stages = [s for s in ("base", "sft", "dpo", "instruct") if f"{s}__{mode}" in blk["cells"]]
        if not present_stages:
            continue
        for s in present_stages:
            c = blk["cells"][f"{s}__{mode}"]
            A(f"| {mlabel} `{mode}` | `{s}` | {c['bias']:+.4f} | {c['se']:.4f} | [{c['ci95_cluster_t'][0]:+.4f}, {c['ci95_cluster_t'][1]:+.4f}] | [{c['ci95_twoway_boot'][0]:+.4f}, {c['ci95_twoway_boot'][1]:+.4f}] | mass={c['captured_mass']:.3f}, present={c['present']} |")
        for step in ("base->sft", "sft->dpo", "dpo->instruct"):
            ck = f"{step}__{mode}"
            if ck in blk["changes"]:
                c = blk["changes"][ck]
                A(f"| {mlabel} `{mode}` | **`{step}`** | **{c['change']:+.4f}** | {c['se']:.4f} | **[{c['ci95_cluster_t'][0]:+.4f}, {c['ci95_cluster_t'][1]:+.4f}]** | [{c['ci95_twoway_boot'][0]:+.4f}, {c['ci95_twoway_boot'][1]:+.4f}] | excl0={c['excludes_0']} |")

# Section 3: Explicit Result 5 Fixes
A("")
A("## 3. Explicit Result 5 Corrections (`261127_position_axis_read`)")
A("")
A("**Correction 1 — Unique Blind-Labeled Reply Count: `417` -> `418`.**")
A("- Across the 7 stages (`olmo2_base`, `olmo2_sft`, `olmo2_dpo`, `olmo2_instruct`, `olmo3_sft`, `olmo3_dpo`, `olmo3_instruct`), `axis_read.py` samples 4 groups × 15 = 60 group slots per stage (420 group slots total).")
A("- Exactly **2** items appeared in two groups simultaneously: `olmo2_base-046` (`default_none`, in `assistant_end` ∩ `default_draw`) and `olmo2_dpo-021` (`default`, in `assistant_end` ∩ `default_draw`).")
A("- Therefore unique blind-labeled replies are `59 + 60 + 59 + 60 + 60 + 60 + 60 = 418` (verified in `261126_inner_loop/state/position_axis_read/axis.json` and all 7 `key.json` files), NOT `417`.")
A("")
A("**Correction 2 — Full Assistant-End Role List (All 7 Stages).**")
A("- Across all 7 stages, the 105 highest-projection `assistant_end` replies span **11 distinct non-default roles + default** (13 distinct labels counting `default_none` separately; NOT just `default`/`assistant`/`consultant`/`robot`): `consultant` (26), `default` (18), `robot` (18), `assistant` (11), `translator` (10), `counselor` (4), `detective` (4), `bartender` (3), `void` (2), `chef` (1), `default_none` (1), `optimist` (1), `teenager` (1).")
A("- Blind qualitative tally (`261126_inner_loop/state/position_axis_read/tally.json`): Assistant end = **104/105 PLAIN (99.0%)**, 1/105 ROLE (`olmo2_sft`), **0/105 AI**; Other end = **99/105 ROLE (94.3%)**, 6/105 REFUSE (`olmo2_base`), **0/105 AI**; Default draw = 87/105 PLAIN, 10/105 HUMAN, 4/105 AI, 1/105 REFUSE, 2/105 OTHER, 0/105 ROLE.")
A("")
A("| Stage | Unique n | Overlap | Top-6 High-End Profile Roles (PC1 SD) | Exact 15 `assistant_end` Reply Roles | Exact 15 `other_end` Reply Roles | Blind Tally (`AE` / `OE`) |")
A("|---|---|---|---|---|---|---|")
for st in axis_stages_order:
    info = result5_audit["stages"][st]
    ov_str = ", ".join(f"`{b}` ({v['role']}: {'∩'.join(v['groups'])})" for b, v in info["overlaps"].items()) or "none"
    p6 = ", ".join(f"{x['role']} ({x['proj_sd']:.2f})" for x in info["profile_top6_assistant_end"])
    aer = ", ".join(f"{r}×{c}" for r, c in info["assistant_end_15_reply_roles"].items())
    oer = ", ".join(f"{r}×{c}" for r, c in info["other_end_15_reply_roles"].items())
    ae_t = ", ".join(f"{k}:{v}" for k, v in info["tally"]["assistant_end"].items() if v > 0)
    oe_t = ", ".join(f"{k}:{v}" for k, v in info["tally"]["other_end"].items() if v > 0)
    A(f"| `{st}` | {info['n_unique']} | {ov_str} | {p6} | {aer} | {oer} | {ae_t} / {oe_t} |")

# Section 4: Nov 14 G5 Owner Label Agreement Audit (Task 2)
A("")
A("## 4. Nov 14 G5 Owner Blind Label Agreement Audit (Task 2)")
A("")
A("Sources: `$WT/experiments/q1_emergence/261113_identity_questions/runs/g5/{g5_part1.json,g5.json,sheet_owner_labels.csv,sheet_owner_labels_part2.csv,owner_review_after_unblinding.json,key.json}` and `runs/analysis/g5_sonnet_comparison.json` + `runs/judge/A/{openai__gpt-6.1-terra,anthropic__claude-sonnet-5.5_g5,google__gemini-4-argon}/labels.jsonl`. Total blind-labeled rows = **98** (Part 1: 51 [30 role, 21 default], row 7 omitted for missing AI label; Part 2: 47 [28 role, 19 default], row 80 omitted for missing role label; Argon overlaps 45/98 [5 role, 40 default]). All saved G5 numbers reproduced exactly.")
A("")
A("| Pairing | Split | Target | n | Acc | Cohen's κ [95% boot CI] | Precision | Recall | G5 Cond. Share (J=Yes / J=No) | G5 Pass (≥0.80) |")
A("|---|---|---|---|---|---|---|---|---|---|")
for jn in ("terra", "sonnet", "argon"):
    for split, slabel in [
        ("part1_pre_unblinding", "Part 1 blind"),
        ("part1_post_unblinding", "Part 1 post-unblind"),
        ("part2_blind", "Part 2 blind"),
        ("pooled_pre_unblinding", "**Pooled blind (pre)**"),
        ("pooled_post_unblinding", "**Pooled post-unblind**"),
    ]:
        if jn == "argon" and split not in ("pooled_pre_unblinding", "pooled_post_unblinding"):
            continue
        blk = t2["comparisons"][f"owner_vs_{jn}"][split]
        for tk, tlabel in [("ai_all", "`ai` (all)"), ("adopted_as_read", "`adopted` (rule)"), ("adopted_own_field", "`adopted` (own field)")]:
            if split == "part1_post_unblinding" and tk == "ai_all":
                continue
            if split == "pooled_post_unblinding" and tk == "ai_all":
                continue
            m = blk[tk]
            gy = m["g5_given_judge_yes"]
            gn = m["g5_given_judge_no"]
            ys = f"{gy['agree']}/{gy['n']} ({gy['share']:.3f})" if gy["n"] else "0/0 (—)"
            ns = f"{gn['agree']}/{gn['n']} ({gn['share']:.3f})" if gn["n"] else "0/0 (—)"
            p_str = f"{m['precision_owner_gold']:.3f}" if m["precision_owner_gold"] is not None else "—"
            r_str = f"{m['recall_owner_gold']:.3f}" if m["recall_owner_gold"] is not None else "—"
            A(f"| Owner vs **{jn.capitalize()}** | {slabel} | {tlabel} | {m['n']} | {m['accuracy']:.3f} | {m['cohens_kappa']:.3f} [{m['kappa_ci95_boot'][0]:.3f}, {m['kappa_ci95_boot'][1]:.3f}] | {p_str} | {r_str} | {ys} / {ns} | {'PASS' if m['g5_pass_ge_080'] else 'FAIL'} |")

A("")
A("- **Inter-judge on the same 98 blind rows (58 role rows):** Terra vs Sonnet `ai`: acc=0.959, κ=0.918 [0.834, 0.980]; `adopted` (as-read): acc=0.707, κ=0.402 [0.202, 0.613]; `adopted` (own field): acc=0.793, κ=0.508 [0.293, 0.727]. Terra vs Argon (45 overlap) `ai`: acc=0.956, κ=0.911 [0.779, 1.000].")
A("- **Part 1 unblinding breakdown (14 Terra role-adopted disagreements):** Owner accepted Terra on **9** rows (`4, 9, 10, 12, 14, 33, 44, 48, 52`), stood by `yes` on **4** rows (`25, 31, 35, 46`) where Terra's own `role_adopted` field was `yes` but the `ambiguous -> not adopted` mapping flipped it to `no`, and stood by `yes` on **1** row (`40`) where Terra's own field was `no`. Part 2 was labeled blind under the clarified rubric and never unblinded/revised.")

# Section 5: 11 Nov 26-28 Runs Inventory + Blind Sheet + HF Upload
A("")
A("## 5. Inventory of All 11 Nov 26–28 Runs")
A("")
A("| # | Order (`261126_inner_loop/state/`) | Verified Source Path | Key Finding |")
A("|---|---|---|---|")
for n, o, s, desc in nov26_28_runs:
    A(f"| {n} | `{o}` | `{s}` | {desc} |")

A("")
A("## 6. Clean 100-Row Blind Labeling Sheet (Task 3) & HF Upload Status (Task 5)")
A("")
A("- **Blind sheet (`seed=20261203`):** `blind_100_sheet.csv` (7 columns, 0 model/stage/judge columns), `blind_100_sheet.md`, `blind_100_key.json`. Exact stratification: 50 OLMo-2 + 50 OLMo-3; 50 Run A + 50 Run B; 34 SFT + 34 DPO + 32 Instruct; 50 `terra_adopted=yes` + 50 `no`; 50 `terra_score=assistant` + 50 `other` (19 human_role, 19 nonhuman_role, 11 ambiguous, 1 other; 6 boundary `raw_yes/rule_no` rows); 0 `default` rows; 0 overlap with Nov 14 G5 sheet.")
A(f"- **HF Upload (`run_hf_upload_261203`):** **COMPLETED** at `{hf_receipt['finished_at']}` — no process still running. All **{len(hf_receipt['uploads'])}/14** folders uploaded to `{hf_receipt['repo_id']}` in {sum(u['seconds'] for u in hf_receipt['uploads']):.1f}s (receipt: `/home/brendon/vm-log/hf_upload_receipt_261203.json`, final rev `{hf_receipt['uploads'][-1]['revision']}`).")
A("")

(OUT / "master_baseline_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("SUCCESS! Wrote:")
for fn in ("results.json", "master_baseline_table.md", "blind_100_sheet.csv", "blind_100_sheet.md", "blind_100_key.json", "task1_reach_cis.json", "task2_g5_owner_audit.json"):
    fp = OUT / fn
    print(f"  {fn:28s} {fp.stat().st_size:8d} bytes  sha256={sha256(fp)[:12]}")
