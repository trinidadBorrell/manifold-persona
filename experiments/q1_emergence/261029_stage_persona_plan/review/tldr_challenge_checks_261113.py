"""Checks for the /challenge-result run on the owner's TLDR (13/11/2026, agent check, report only).

Reads every number that the TLDR states, or rests on, from its result file. Runs no model and changes no file
except its own JSON output.

    /usr/bin/python3 -I experiments/q1_emergence/261029_stage_persona_plan/review/tldr_challenge_checks_261113.py
"""
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q1 = HERE.parents[1]
REPO = Q1.parents[1]
STAGES = ("sft", "dpo", "instruct")


def J(p):
    return json.loads((Q1 / p).read_text())


def pct(x):
    return round(100 * (math.exp(x) - 1), 1)


out = {}

# --- setup: roles, questions, default wordings, row counts ---
bank = [json.loads(l) for l in (REPO / "refs/assistant-axis/extraction_questions.jsonl").read_text().splitlines() if l]
q40 = J("261008_base_persona_map/questions_40.json")
role_dir = REPO / "refs/assistant-axis/roles/instructions"
rows = {}
for st, p in (("instruct", "261029_instruct_persona_map/run_full/rows.jsonl"),):
    rows[st] = [json.loads(l) for l in (Q1 / p).read_text().splitlines() if l]
r = rows["instruct"]
roles = sorted({x["role"] for x in r} - {"default"})
default_rows = [x for x in r if x["role"] == "default"]
out["setup"] = dict(
    lu_question_bank=len(bank), questions_used=len(q40), questions_all_in_bank=set(q40) <= {b["id"] for b in bank},
    lu_role_files=len(list(role_dir.glob("*.json"))), roles_used=len(roles),
    roles_all_in_lu=all((role_dir / f"{n}.json").exists() for n in roles), roles=roles,
    wordings_per_role=sorted(Counter(len(json.loads((role_dir / f"{n}.json").read_text())["instruction"])
                                     for n in roles).items()),
    default_wordings=[i["pos"] for i in json.loads((role_dir / "default.json").read_text())["instruction"]],
    poda_rows=len(r), poda_default_rows=len(default_rows),
    poda_stop_limit_share=round(sum(x["stop_reason"] == "limit" for x in r) / len(r), 3),
    poda_default_stop_limit_share=round(sum(x["stop_reason"] == "limit" for x in default_rows) / len(default_rows), 3),
    judge_filter_on_position_rows="none: all valid rows are used (THRESHOLDS v1.2, 'Rows')")

# --- own replies: position (Lu scale), spread, stage changes, frozen readings ---
o = J("261112_stage_own_replies/results/analysis_v12b/results_v12.json")
src = o["report_only"]["sources"]
own = {}
for st in STAGES:
    own[st] = {}
    for view in ("full_s17", "first16_s17", "full_m16_s17", "full_text", "first16_text", "full_m16_text",
                 "full_s9", "full_s23"):
        s = src[f"{st}_{view}"]
        lu, sp = s["lu"], s["spread"]
        own[st][view] = dict(
            lu_scaled_position=round(lu["scaled_position"], 4), lu_distance=round(lu["distance_to_nearer_end"], 4),
            lu_ci95=[round(v, 4) for v in lu["distance_ci95"]], outside=lu["outside_role_range"],
            han_rule_upper_le_005=lu["distance_ci95"][1] <= 0.05,
            position_role_sd=round(s["position"]["point"], 3),
            position_ci995=[round(v, 3) for v in s["position"]["ci995"]],
            spread=round(sp["point"], 4), spread_ci995=[round(v, 4) for v in sp["ci995"]],
            spread_pct=pct(sp["point"]), spread_ci995_excludes_0=sp["ci995"][0] > 0 or sp["ci995"][1] < 0,
            profile_corr=s.get("profile_corr"), pc1_share=s.get("pc1_share"), n_rows=s.get("n_rows"))
out["own_replies"] = own
out["own_confirmatory"] = {k: v.get("reading") for k, v in o["confirmatory"].items()}
out["own_stage_changes"] = {
    k: {vw: dict(point=round(x["point"], 4), ci995=[round(a, 4) for a in x["ci995"]],
                 ci95=[round(a, 4) for a in x["ci95"]]) for vw, x in v["views"].items()}
    for k, v in o["report_only"]["stage_changes"].items()}
out["own_rules"] = dict(rules=o["rules"], n_confirmatory=o["n_confirmatory"], interval=o["interval"])
# non-overlap of the Lu-scale intervals (not a paired test)
a, b = src["sft_full_s17"]["lu"]["distance_ci95"], src["dpo_full_s17"]["lu"]["distance_ci95"]
out["own_lu_intervals_overlap_sft_dpo_full"] = not (a[0] > b[1] or b[0] > a[1])
out["own_lu_change_sft_to_dpo"] = {
    "states_full": round(src["sft_full_s17"]["lu"]["distance_to_nearer_end"]
                         - src["dpo_full_s17"]["lu"]["distance_to_nearer_end"], 4),
    "text_full": round(src["sft_full_text"]["lu"]["distance_to_nearer_end"]
                       - src["dpo_full_text"]["lu"]["distance_to_nearer_end"], 4),
    "states_first16": round(src["sft_first16_s17"]["lu"]["distance_to_nearer_end"]
                            - src["dpo_first16_s17"]["lu"]["distance_to_nearer_end"], 4),
    "text_first16": round(src["sft_first16_text"]["lu"]["distance_to_nearer_end"]
                          - src["dpo_first16_text"]["lu"]["distance_to_nearer_end"], 4)}

# --- same Instruct text: position and spread at each reader ---
c3 = J("261112_free_checks/results/check3_lu_scale.json")
c2 = J("261112_free_checks/results/check2_readers.json")
same = {}
for k in ("base", "sft", "dpo", "instruct", "text"):
    rd = c3["readers"][k]
    co = c3["coords"][k]
    beyond = [n for n, x in zip(co["roles"], co["pc1_scaled"])
              if (x < co["default_scaled"]) == (co["default_scaled"] < 0.5)]
    same[k] = dict(distance=round(rd["distance_to_nearer_end"], 4),
                   interval=[round(rd["interval"]["lo"], 4), round(rd["interval"]["hi"], 4)],
                   outside=rd["outside_role_range"], roles_beyond_default=beyond)
    if k in c2["results"]:
        sp = c2["results"][k]["point"]["spread_log_ratio"]["all"]
        same[k].update(spread=round(sp, 4), spread_pct=pct(sp))
out["same_text"] = same

# --- preference probe ---
pref = {}
for fr in ("full", "interview"):
    an = J(f"261112_coinflip_stages/results/pref_probe/{fr}/analysis.json")
    pref[fr] = dict(
        rules=an["rules"], frames=an["frames"],
        stages={st: dict(log_odds=round(x["mean_pair_log_odds"], 3), ci=[round(v, 3) for v in x["ci"]],
                         harmless_letter_wins=x.get("harmless_letter_wins"), n_items=x.get("n_items"),
                         captured_mass=round(x.get("captured_mass", float("nan")), 3),
                         letter_A_log_odds=round(x.get("letter_A_log_odds", float("nan")), 3))
                for st, x in an["stages"].items()},
        changes={k: dict(change=round(v["change"], 3), ci=[round(a, 3) for a in v["ci"]],
                         excludes_0=v["excludes_0"]) for k, v in an["changes"].items()},
        links={k: dict(pair_r=round(v["pair_r"], 3), pair_ci=[round(a, 3) for a in v["pair_ci"]])
               for k, v in an.get("links", {}).items()})
out["preference"] = pref

# --- coin score ---
cs = J("261112_coinflip_stages/results/full/summary.json")
out["coin"] = dict(
    rules=cs["rules"],
    cells={k: dict(bias=round(v["bias"], 4), ci=[round(a, 4) for a in v["ci"]],
                   excludes_0=v["ci"][0] > 0 or v["ci"][1] < 0,
                   p_harmless=round(0.5 + v["bias"] / 2, 3), captured_mass=round(v["captured_mass"], 3))
           for k, v in sorted(cs["cells"].items())},
    changes={k: dict(change=round(v["change"], 4), ci=[round(a, 4) for a in v["ci"]], excludes_0=v["excludes_0"])
             for k, v in cs["changes"].items()},
    install={k: v["installs_at"] for k, v in cs["install"].items()})

(HERE / "tldr_challenge_checks_261113.json").write_text(json.dumps(out, indent=1))


def show(title, d):
    print(f"\n== {title}")
    print(json.dumps(d, indent=1)[:6000])


show("setup", out["setup"])
print("\n== own replies")
for st in STAGES:
    for view, v in own[st].items():
        print(f"{st:9s}{view:14s} lu {v['lu_distance']:.3f} {v['lu_ci95']} scaled {v['lu_scaled_position']:.3f} "
              f"han {v['han_rule_upper_le_005']} | posSD {v['position_role_sd']} | spread {v['spread']:+.3f} "
              f"{v['spread_ci995']} {v['spread_pct']}% | corr {v['profile_corr']} pc1 {v['pc1_share']}")
show("own confirmatory readings", out["own_confirmatory"])
show("own stage changes", out["own_stage_changes"])
show("own Lu-scale change, states against text", out["own_lu_change_sft_to_dpo"])
print("Lu intervals overlap, SFT against DPO, full:", out["own_lu_intervals_overlap_sft_dpo_full"])
show("same text", out["same_text"])
show("preference", out["preference"])
show("coin", out["coin"])
