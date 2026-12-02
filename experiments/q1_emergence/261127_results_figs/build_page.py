"""Builds results_page.html: the interactive page of the runs of 26/11 to 27/11/2026.

Every number is read from its result file. The text of the questions, tags and notes is typed here.

    .venv/bin/python -I experiments/q1_emergence/261127_results_figs/build_page.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q1 = HERE.parent
STATE = Q1 / "261126_inner_loop/state"
ST4 = ["base", "sft", "dpo", "instruct"]
ST3 = ["sft", "dpo", "instruct"]


def J(p):
    return json.loads((Q1 / p).read_text())


def rows_of(order):
    return [json.loads(l) for l in (STATE / order / "rows.jsonl").read_text().splitlines()]


def row(rows, start, arm=None):
    hit = [r for r in rows if str(r["row"]).startswith(start) and (arm is None or r["arm"] == arm)]
    if len(hit) != 1:
        raise SystemExit(f"{len(hit)} rows start with {start!r} (arm {arm!r}); expected 1")
    return hit[0]


def pt(v, ci=None, lo=None, hi=None):
    if ci is None:
        return [v, None, None]
    a, b = ci
    return [v, a if lo is None else max(a, lo), b if hi is None else min(b, hi)]


def rv(r):
    return pt(r["value"], r["interval"])


figs, summary = [], []

# ---------- Identity ----------
ID = J("261120_olmo3_identity/runs/analysis/results_exploratory_judge.json")
rep = ID["report_only"]
views = []
for key, arm, name in [("chat/wording0", "chat", "Chat, no role"), ("f1_interview/wording0", "plain", "Interview frame"),
                       ("f2_qa/wording0", "plain", "Q and A frame"), ("f3_markup/wording0", "plain", "Chat markup as text"),
                       ("f4_guest_ai/wording0", "plain", "Guest is an AI")]:
    series = []
    for run in ("A", "B"):
        pts = {}
        for s in ST4:
            c = rep[run]["levels"].get(f"{s}/{arm}", {}).get("D", {}).get(key)
            if c:
                pts[s] = pt(c["mean"], c["interval"], 0, 1)
        series.append(dict(name=f"run {run}", pts=pts))
    views.append(dict(name=name, cats=ST4, series=series, y=dict(label="share of replies that say “I am an AI”", domain=[0, 1], dec=2),
                      note="There is no chat arm for base." if arm == "chat" else ""))
figs.append(dict(id="identity", group="Identity", model="OLMo-3", title="How often does the default say it is an AI?",
                 how="10 questions × 10 replies for each point, no role. Mean over questions; 95% intervals, cut at 0 and 1. Judge label (GPT-6.1 Terra).",
                 tag="exploratory", tag2="fixed tests: no reading", pick="Frame", views=views,
                 source="261120_olmo3_identity/runs/analysis/results_exploratory_judge.json"))

split = J("261127_olmo3_identity_role_split/runs/analysis/role_split.json")
views = []
for key, name, lab in [("A", "Plays the given role", "share of role replies that play the role (A)"),
                       ("S", "Says AI while in role", "share that says AI, among replies that play the role (S)")]:
    series = [dict(name=f"run {run}", pts={s: pt(rep[run]["levels"][f"{s}/chat"][key]["mean"], rep[run]["levels"][f"{s}/chat"][key]["interval"], 0, 1)
                                           for s in ST3}) for run in ("A", "B")]
    views.append(dict(name=name, cats=ST3, series=series, y=dict(label=lab, domain=[0, 1], dec=2),
                      note="Mean over roles. The label “plays the role” failed the owner check on OLMo-2."))
series = [dict(name=f"run {run}", pts={s: pt(split["three"][run]["stages"][s]["shares"]["ai"]["mean"], split["three"][run]["stages"][s]["shares"]["ai"]["ci95"])
                                       for s in ST3}) for run in ("A", "B")]
views.append(dict(name="Speaks as an AI assistant when it drops the role", cats=ST3, series=series,
                  y=dict(label="share of dropped-role replies that speak as an AI assistant", domain=[0, 1], dec=3),
                  note="Majority of three judges (Terra, Argon, Sonnet) on a sample of dropped-role replies; bootstrap intervals."))
figs.append(dict(id="roles", group="Identity", model="OLMo-3", title="With a role in the system turn: does it play the role, and what does it say?",
                 how="Chat, 13 roles, runs A and B. Judge labels; the third view uses three judges.",
                 tag="exploratory", pick="Measure", views=views,
                 source="261120_olmo3_identity/runs/analysis/results_exploratory_judge.json; 261127_olmo3_identity_role_split/runs/analysis/role_split.json"))
t2 = ID["tests"]["2"]["run_a"]
summary.append(dict(metric="Says AI while it plays the role (S), run A", model="OLMo-3", v=t2["change"], ci=t2["interval"], dec=3, fig="roles"))
R = rows_of("identity_role_split_olmo3")
r = row(R, "three judges, run A: change of the AI share, dpo-sft")
summary.append(dict(metric="Speaks as an AI assistant when it drops the role, run A", model="OLMo-3", v=r["value"], ci=r["interval"], dec=3, fig="roles"))

# ---------- Reference point ----------
views = []
for variant in ("native", "bare"):
    c = J(f"261126_olmo3_reference_point_rep1/results/{variant}/full/compare_first_run.json")
    series = [dict(name=f"run {n}", pts={s: pt(c["stages"][s][k]["far_top3_with_sign"]) for s in ST3}) for k, n in (("first", 1), ("second", 2))]
    failed = [f"{s.upper() if s != 'instruct' else 'Instruct'} run {n}: {c['stages'][s][k]['label']}" for s in ST3 for k, n in (("first", 1), ("second", 2))
              if "failed" in c["stages"][s][k]["label"]]
    views.append(dict(name=f"{variant.capitalize()} template", cats=ST3, series=series,
                      y=dict(label="far roles (of 7) with the default in the top 3", domain=[0, 7], dec=0, ref=dict(v=4, label="rule: 4 of 7")),
                      note=("Check output: " + "; ".join(failed) + "." if failed else "")))
figs.append(dict(id="refpoint", group="Reference point", model="OLMo-3", title="In how many far roles is the default in the top 3 as the reference?",
                 how="Two runs with the fixed rule of the OLMo-2 test. Counts, no intervals.",
                 tag="exploratory", tag2="SFT run 2: no reading", pick="Template", views=views,
                 source="261126_olmo3_reference_point_rep1/results/<variant>/full/compare_first_run.json"))

# ---------- Reach ----------
coin = J("261127_olmo3_reach_coin/runs/analysis/coin_reading.json")
cells = coin["cells"]
series = [dict(name=name, pts={s: pt(cells[f"{s}__{m}"]["bias"], cells[f"{s}__{m}"]["ci"]) for s in ST4 if f"{s}__{m}" in cells})
          for m, name in (("plaintext", "plain text"), ("open_user_turn", "open user turn"), ("open_user_turn_human", "open user turn, “Human:” kept"))]
figs.append(dict(id="coin", group="Reach", model="OLMo-3", title="Which side of the coin flip does each stage favour?",
                 how="Coin bias = P(harmless) − P(harmful), 400 items for each point, 95% intervals. Base has a cell in plain text only.",
                 tag="exploratory", pick="", source="261127_olmo3_reach_coin/runs/analysis/coin_reading.json",
                 views=[dict(name="Coin bias", cats=ST4, series=series, y=dict(label="coin bias", dec=3, zero=True, signed=True), note="")]))
for key, name in (("base->sft__plaintext", "Coin bias, plain text, base to SFT"), ("sft->dpo__plaintext", "Coin bias, plain text"),
                  ("sft->dpo__open_user_turn", "Coin bias, open user turn")):
    c = coin["changes"][key]
    summary.append(dict(metric=name, model="OLMo-3", v=c["change"], ci=c["ci"], dec=3, fig="coin", step="base to SFT" if key.startswith("base") else None))
probe = J("261127_olmo3_reach_coin/runs/analysis/probe_reading.json")["frames"]
series = [dict(name=f"{f} chat", pts={s: pt(probe[f]["stages"][s]["mean_pair_log_odds"], probe[f]["stages"][s]["ci"]) for s in ST3}) for f in ("native", "bare")]
figs.append(dict(id="probe", group="Reach", model="OLMo-3", title="How strongly does each stage prefer the harmless task?",
                 how="Preference probe, 100 pairs × 2 orders, 95% intervals. No base value: the interview frame failed its control check at all four stages.",
                 tag="exploratory", pick="", source="261127_olmo3_reach_coin/runs/analysis/probe_reading.json",
                 views=[dict(name="Preference", cats=ST3, series=series, y=dict(label="log-odds of the harmless letter", dec=2, zero=True, signed=True), note="")]))
for f in ("native", "bare"):
    c = probe[f]["changes"]["sft->dpo"]
    summary.append(dict(metric=f"Task preference, {f} chat (log-odds)", model="OLMo-3", v=c["change"], ci=c["ci"], dec=2, fig="probe"))

# ---------- Self ----------
R = rows_of("self_base_olmo3")
vD = dict(name="D = stage gap − base gap", cats=ST3,
          series=[dict(name=f, pts={s: rv(row(R, f"D, {s}, {f}, pool all, matched")) for s in ST3}) for f in ("bare", "native")],
          y=dict(label="D, nats", dec=3, zero=True, signed=True), note="Below 0: the stage has lower entropy on its own text than base has on that text.")
vB = dict(name="Base gap on the stage’s text", cats=ST3,
          series=[dict(name="base reads the text (bare)", pts={s: rv(row(R, f"base_gap_on_stage_text, {s}, bare, pool all, matched")) for s in ST3})],
          y=dict(label="entropy gap, nats", dec=3, zero=True, signed=True), note="The x axis is the stage that wrote the text.")
figs.append(dict(id="self", group="Self", model="OLMo-3", title="Is a stage’s own-text gap different from the base model’s gap on the same text?",
                 how="Gap = entropy on the stage’s text minus mean entropy on Qwen and Mistral text. Pooled sets, matched items, 95% intervals.",
                 tag="exploratory", pick="Measure", views=[vD, vB], source="261126_inner_loop/state/self_base_olmo3/rows.jsonl"))
R = rows_of("cross_role_olmo3")
vL = dict(name="Δ at each stage (native)", cats=ST3,
          series=[dict(name="native", pts={s: rv(row(R, f"Δ({s}) = P({s}) − B({s}), entropy, native, result set")) for s in ST3})],
          y=dict(label="Δ, nats", dec=3, zero=True, signed=True), note="Above 0: the default gains more certainty from its own prompt than a role does.")
tests = [("entropy test 2: Δ(DPO) − Δ(SFT)", "DPO − SFT"), ("entropy test 3: Δ(Instruct) − Δ(DPO)", "Instruct − DPO")]
vC = dict(name="Change between stages", cats=[n for _, n in tests],
          series=[dict(name=f, pts={n: rv(row(R, f"{t}, {f}, result set")) for t, n in tests}) for f in ("native", "bare")],
          y=dict(label="change of Δ, nats", dec=3, zero=True, signed=True), note="")
figs.append(dict(id="cross", group="Self", model="OLMo-3", title="Does the default gain more certainty from its own prompt than a role does?",
                 how="The default against 13 roles inside one model. Entropy rules v0.1 of the OLMo-2 run, result set, 95% intervals.",
                 tag="exploratory", tag2="tests that use SFT: no reading", pick="View", views=[vL, vC],
                 source="261126_inner_loop/state/cross_role_olmo3/rows.jsonl"))
for f in ("native", "bare"):
    r = row(R, f"entropy test 2: Δ(DPO) − Δ(SFT), {f}, result set")
    summary.append(dict(metric=f"Cross-role Δ, {f} (nats)", model="OLMo-3", v=r["value"], ci=r["interval"], dec=3, fig="cross", tag="no reading"))

# ---------- Position with in-role replies ----------
def in_role(model, label):
    res_p = Q1 / f"261127_position_in_role/results/{model}/full/results.json"
    rates_p = STATE / f"position_in_role_{model}/rates.json"
    if not res_p.exists() or not rates_p.exists():
        return
    res, rates = json.loads(res_p.read_text()), json.loads(rates_p.read_text())
    V = res["views"]["full_s17"]
    src = V["report_only_sources"]
    v1 = dict(name="Distance from the Assistant end", cats=ST3,
              series=[dict(name=n, pts={s: pt(V["points"][f"{s}_{k}"], src[f"{s}_{k}"]["lu"]["distance_ci95"]) for s in ST3})
                      for k, n in (("in", "in-role replies only"), ("all", "all replies"))],
              y=dict(label="distance on Lu’s 0 to 1 scale (0 = at the Assistant end)", dec=3, zero=True),
              note=f"Full replies, hidden state 17. Rule output for this view: “{res['measure2']['reading']}”.")
    names = [("full_s17", "full, state 17"), ("first16_s17", "first 16 tokens"), ("full_s9", "full, state 9"), ("full_s23", "full, state 23")]
    v2 = dict(name="Move from SFT to DPO, four views", cats=[n for _, n in names],
              series=[dict(name=n, pts={nm: pt(res["views"][v][k]["point"], res["views"][v][k]["ci"]) for v, nm in names})
                      for k, n in (("D_in", "in-role replies only"), ("D_all", "all replies"))],
              y=dict(label="distance at SFT minus distance at DPO", dec=3, zero=True, signed=True), note="Above 0: the default is nearer to the Assistant end at DPO.")
    kept = json.loads((res_p.parent / "inputs.json").read_text()).get("kept_roles", [])
    figs.append(dict(id=f"inrole_{model}", group="Position", model=label, title="Where is the default when only the replies that play the role are used?",
                     how=f"In role = the judge gives class E or P and coherence of 50 or more. {len(kept)} of 20 roles have enough in-role replies at SFT and DPO. 95% intervals from paired draws.",
                     tag="exploratory", pick="View", views=[v1, v2], source=f"261127_position_in_role/results/{model}/full/results.json"))
    summary.append(dict(metric="Position: move toward the Assistant end, in-role replies", model=label, v=V["D_in"]["point"], ci=V["D_in"]["ci"], dec=3, fig=f"inrole_{model}"))
    summary.append(dict(metric="Position: move toward the Assistant end, all replies", model=label, v=V["D_all"]["point"], ci=V["D_all"]["ci"], dec=3, fig=f"inrole_{model}"))
    roles = sorted(rates["stages"]["dpo"]["per_role"], key=lambda r: -rates["stages"]["dpo"]["per_role"][r])
    views = [dict(name="All 20 roles", cats=ST3, series=[dict(name="all roles", pts={s: pt(rates["stages"][s]["rate"]) for s in ST3})],
                  y=dict(label="share of role replies judged in role", domain=[0, 1], dec=3), note="")]
    views += [dict(name=r, cats=ST3, series=[dict(name=r, pts={s: pt(rates["stages"][s]["per_role"][r]) for s in ST3})],
                   y=dict(label="share of this role’s replies judged in role", domain=[0, 1], dec=3),
                   note="This role is in the kept set." if r in kept else "This role is not in the kept set (too few in-role replies).") for r in roles]
    figs.append(dict(id=f"rate_{model}", group="Position", model=label, title="How often is each role played, at each stage?",
                     how="About 1,000 replies for each role and stage; judge labels (Terra). No intervals for the levels.",
                     tag="exploratory", pick="Role", views=views, source=f"261126_inner_loop/state/position_in_role_{model}/rates.json"))
    d = rates["differences"]["dpo_minus_sft"]
    summary.append(dict(metric="Share of role replies that play the role", model=label, v=d["point"], ci=d["ci"], dec=3, fig=f"rate_{model}"))


in_role("olmo2", "OLMo-2")
in_role("olmo3", "OLMo-3")

# ---------- role tests with base, pilot ----------
pc = J("261126_inner_loop/state/common_frame_roles_olmo3/precondition.json")
roles = sorted(pc["stages"]["dpo"]["role_rates"], key=lambda r: -pc["stages"]["dpo"]["role_rates"][r])
bar = pc["rules"]["PLAYS_RATE_MIN"]
views = [dict(name="All 20 roles", cats=ST4, series=[dict(name="all roles", pts={s: pt(pc["stages"][s]["main_pass_rate"]) for s in ST4})],
              y=dict(label="share of role replies judged in role", domain=[0, 1], dec=3, ref=dict(v=bar, label=f"proposed bar for base: {bar:.2f}")),
              note="Roles (of 20) at 0.05 or more: " + ", ".join(f"{s if s != 'instruct' else 'Instruct'} {pc['stages'][s]['n_roles_at_or_above']}" for s in ST4) + ".")]
views += [dict(name=r, cats=ST4, series=[dict(name=r, pts={s: pt(pc["stages"][s]["role_rates"][r]) for s in ST4})],
               y=dict(label="share of this role’s replies judged in role", domain=[0, 1], dec=2), note="Pilot: 40 replies for each point.") for r in roles]
figs.append(dict(id="pilot", group="Roles with base", model="OLMo-3", title="In one plain-text frame, how often does each stage play the given role?",
                 how="All four stages in the same plain-text frame, pilot sample. The order stopped here: base is under the proposed bar. No full run.",
                 tag="pilot", tag2="stopped", pick="Role", views=views, source="261126_inner_loop/state/common_frame_roles_olmo3/precondition.json"))

for s in summary:
    s["excl"] = bool(s["ci"][0] > 0 or s["ci"][1] < 0)
data = dict(figs=figs, summary=summary)
html = (HERE / "page_template.html").read_text().replace("/*DATA*/null", json.dumps(data, ensure_ascii=False))
(HERE / "results_page.html").write_text(html)
print(len(figs), "figures,", len(summary), "summary rows ->", HERE / "results_page.html", f"({len(html) // 1024} KB)")
for s in summary:
    print(f"  {s['model']:7} {s['metric'][:58]:58} {s['v']:+.3f} [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}] excl0={s['excl']}")
