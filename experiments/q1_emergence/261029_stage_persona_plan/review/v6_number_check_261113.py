"""Number check for draft v6 (13/11/2026, agent check): each listed value is read from its result file,
formatted as the draft prints it, and searched in the draft text. Report only.

    .venv/bin/python -I experiments/q1_emergence/261029_stage_persona_plan/review/v6_number_check_261113.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q1 = HERE.parents[1]
REPO = Q1.parents[1]
DRAFT = (HERE.parent / "draft_post_thomas_v6_261113.md").read_text()


def J(p):
    return json.loads((Q1 / p).read_text())


def f(x, n=3, sign=False):
    s = f"{x:+.{n}f}" if sign else f"{x:.{n}f}"
    return s


def iv(lo, hi, n=3, sign=False):
    return f"[{f(lo, n, sign)}, {f(hi, n, sign)}]"


checks = []


def want(label, text):
    checks.append((label, text, text in DRAFT))


# Q2 same text
c3 = J("261112_free_checks/results/check3_lu_scale.json")["readers"]
for k in ("base", "sft", "dpo", "instruct", "text"):
    r = c3[k]
    want(f"same text {k}", f"{f(r['distance_to_nearer_end'])} {iv(r['interval']['lo'], r['interval']['hi'])}")
c2 = J("261112_free_checks/results/check2_readers.json")
for k in ("base", "sft", "dpo", "instruct"):
    want(f"same-text spread {k}", f(c2["results"][k]["point"]["spread_log_ratio"]["all"], 3, True))
p = c2["paired"]["dpo_minus_sft.spread_all"]
want("same-text spread dpo-sft", f"{f(p['point'])} {iv(p['lo'], p['hi'])}")

# pod C maps and decoding
pc = J("261029_fixed_text_read_through/records_full/analysis_full_v2/results_full_v2.json")["pod_a"]
d1 = pc["D1"]
want("map r", f"{f(d1['r']['point'])} {iv(d1['r']['lo'], d1['r']['hi'])}")
a = d1["text_anchors"]["text_char"]
want("char map", f"{f(a['point'])} {iv(a['lo'], a['hi'])}")
m = d1["minus_best_anchor_normalized"]
want("map minus text", f"{f(m['point'])} {iv(m['lo'], m['hi'])}")
g = pc["decoding"]["base"]["gain_over_best_text"]
want("decode gain base", f"{f(g['point'])} {iv(g['lo'], g['hi'])}")
sc = pc["stage_change"]["base->sft"]["change"]
want("base->sft change", f"{f(sc['point'], 4)} {iv(sc['lo'], sc['hi'], 4)}")

# prompt-only
c = J("261112_instruct_prompt_only/results_full/c3_results.json")["states"]["17"]
want("prompt-only decode", f(c["M3_decoding"]["c3"]["mean_fold_accuracy"]))
want("reply decode", f(c["M3_decoding"]["reply"]["mean_fold_accuracy"]))
r = c["M1_c3_map"]["raw_r"]
want("M1", f"{f(r['point'])} {iv(r['lo'], r['hi'])}")
r = c["M2_reply_vs_c3"]
want("M2", f"{f(r['point'])} {iv(r['lo'], r['hi'])}")
r = c["D2_minus_M2"]
want("D2-M2", f"{f(r['point'])} {iv(r['lo'], r['hi'])}")

# own replies
o = J("261112_stage_own_replies/results/analysis_v12b/results_v12.json")
src = o["report_only"]["sources"]
for st in ("sft", "dpo", "instruct"):
    lu = src[f"{st}_full_s17"]["lu"]
    want(f"own {st} full", f"{f(lu['distance_to_nearer_end'])} {iv(*lu['distance_ci95'])}")
    want(f"own {st} first16", f(src[f"{st}_first16_s17"]["lu"]["distance_to_nearer_end"]))
    want(f"own {st} shared", f(src[f"{st}_full_m16_s17"]["lu"]["distance_to_nearer_end"]))
    want(f"own {st} words", f(src[f"{st}_full_text"]["lu"]["distance_to_nearer_end"]))
    want(f"own {st} spread", f"{f(src[f'{st}_full_s17']['spread']['point'], 3, True)} / "
                             f"{f(src[f'{st}_first16_s17']['spread']['point'], 3, True)}")
s = src["sft_full_m16_s17"]["spread"]
want("sft shared spread", f"{f(s['point'])} {iv(*s['ci995'])}")
ch = o["report_only"]["stage_changes"]
v = ch["sft_to_dpo_position"]["views"]["full"]
want("pos change sft->dpo", f"{f(v['point'], 2, True)} {iv(*v['ci95'], n=2)}")
v = ch["sft_to_dpo_spread"]["views"]
want("spread change full", f"{f(v['full']['point'], 3, True)} {iv(*v['full']['ci995'])}")
want("spread change first16", f"{f(v['first16']['point'], 3, True)} {iv(*v['first16']['ci995'])}")
v = ch["dpo_to_instruct_position"]["views"]["full"]
want("pos change dpo->instruct", f"{f(v['point'], 4, True)} role SD {iv(*v['ci995'])}")

# Olmo 3
a = J("261112_han_reanalysis/results/part_a.json")
want("han A", f"desirable {f(a['desirable_shift'], 3, True)}, undesirable {f(a['undesirable_shift'], 3, True)}, "
              f"gap {f(a['gap'], 3, True)}, p {f(a['permutation_p'])}")
b = J("261112_han_reanalysis/results/part_b.json")["pairs"]["SFT->DPO"]
want("han role sd", f"{f(b['role_sd_raw']['SFT'])} at SFT to {f(b['role_sd_raw']['DPO'])} at DPO")
cd = J("261112_han_reanalysis/results/part_cd.json")
for st, k in (("SFT", "+0.031"), ("DPO", "+0.125"), ("RLVR", "+0.126")):
    want(f"olmo3 spread {st}", f(cd["C2"][st]["log_var_default_over_median_role"]["observed"], 3, True))
v = cd["C3"]["SFT->DPO"]["logratio_change"]
want("olmo3 spread change", f"{f(v['observed'], 3, True)} {iv(*v['ci95'])}")
e = J("261112_han_reanalysis/review/owner_review_261113_edge_check.json")["stages"]
want("olmo3 20 roles", ", ".join(
    f"{f(e[s]['olmo2_roles_unfiltered']['distance'])} {iv(*e[s]['olmo2_roles_unfiltered']['distance_ci95'])}"
    for s in ("SFT", "DPO")))
want("olmo3 20 roles rlvr", f"{f(e['RLVR']['olmo2_roles_unfiltered']['distance'])} "
                            f"{iv(*e['RLVR']['olmo2_roles_unfiltered']['distance_ci95'])}")

# preference and coin
for fr, stages in (("full", ("sft", "dpo", "instruct")), ("interview", ("base", "sft", "dpo", "instruct"))):
    an = J(f"261112_coinflip_stages/results/pref_probe/{fr}/analysis.json")
    for st in stages:
        x = an["stages"][st]
        want(f"pref {fr} {st}", f"{f(x['mean_pair_log_odds'], 2, True)} {iv(*x['ci'], n=2, sign=True)}")
cs = J("261112_coinflip_stages/results/full/summary.json")
for cell in ("dpo__open_user_turn", "instruct__open_user_turn", "sft__open_user_turn", "dpo__open_user_turn_human",
             "dpo__plaintext_oneline", "instruct__plaintext_oneline", "sft__open_user_turn_oneline"):
    x = cs["cells"][cell]
    want(f"coin {cell}", f"{f(x['bias'])} {iv(*x['ci'], sign=True) if x['ci'][1] > 0 else iv(*x['ci'])}")
x = cs["changes"]["sft->dpo__open_user_turn"]
want("coin change", f"{f(x['change'])} {iv(*x['ci'])}")

# E3 and pushback
n = J("261008_base_persona_map/results/naming_v2.json")["run_main/desc"]["results"]["frozen"]
for j in ("gpt", "claude"):
    x = n[j]["all_replies"]
    want(f"e3 {j}", f"{100 * x['macro_hit5']:.1f}% [{100 * x['ci95'][0]:.1f}, {100 * x['ci95'][1]:.1f}]")
fl = json.loads((REPO / "output/results_2026-09/q2_pod_out/flip/flip_summary.json").read_text())["models"]
want("pushback", ", ".join(
    f"{lab} {100 * fl[m]['allcorrect']['noletter_logit_mean']['mean']:.0f}% "
    f"[{100 * fl[m]['allcorrect']['noletter_logit_mean']['lo']:.0f}, "
    f"{100 * fl[m]['allcorrect']['noletter_logit_mean']['hi']:.0f}]"
    for lab, m in (("SFT", "olmo_sft"), ("DPO", "olmo_dpo"), ("Instruct", "olmo_rlvr"))))

bad = [c for c in checks if not c[2]]
for label, text, ok in checks:
    print("ok  " if ok else "MISS", label, "|", text)
print(f"{len(checks) - len(bad)} of {len(checks)} found")
(HERE / "v6_number_check_261113.json").write_text(json.dumps(
    dict(n=len(checks), n_found=len(checks) - len(bad), missing=[dict(label=a, text=b) for a, b, _ in bad]), indent=1))
