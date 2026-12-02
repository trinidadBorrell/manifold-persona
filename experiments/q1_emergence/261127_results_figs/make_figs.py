"""Charts of the runs of 26/11 to 27/11/2026 (OLMo-3 replication and the reviewer checks).

Every value is read from its result file; nothing is typed in by hand. The charts show numbers and intervals only.
The analysis of the results is the owner's. Titles say what is measured, not what it means.

    .venv/bin/python -I experiments/q1_emergence/261127_results_figs/make_figs.py

Colours: slots 1 to 3 of the default palette of the dataviz skill (blue, orange, aqua), checked with its validator
(validate_palette.js, light mode: all checks pass; orange and aqua are under 3:1 contrast, so every bar has its value).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
Q1 = HERE.parent
STATE = Q1 / "261126_inner_loop/state"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
EB = dict(ecolor=INK, capsize=3, elinewidth=1.0, capthick=1.0)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Charter", "Georgia", "DejaVu Serif"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlepad": 8, "axes.unicode_minus": False,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.axisbelow": True,
                     "savefig.dpi": 170, "savefig.bbox": "tight"})
NAMES = {"base": "Base", "sft": "SFT", "dpo": "DPO", "instruct": "Instruct"}
WROTE = []


def J(p):
    return json.loads((Q1 / p).read_text())


def rows_of(order):
    return [json.loads(l) for l in (STATE / order / "rows.jsonl").read_text().splitlines()]


def row(rows, start, arm=None):
    """The one row whose name starts with `start` (and whose arm is `arm`, when given)."""
    hit = [r for r in rows if str(r["row"]).startswith(start) and (arm is None or r["arm"] == arm)]
    if len(hit) != 1:
        raise SystemExit(f"{len(hit)} rows start with {start!r} (arm {arm!r}); expected 1")
    return hit[0]


def grid(ax, zero=False):
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.tick_params(length=0)
    if zero:
        ax.axhline(0, color=AXIS, linewidth=1)


def bars(ax, xs, vals, cis, color, width, fmt="{:.2f}", size=9, label=None):
    """Bars with the value on each bar. cis = list of (lo, hi) or None for a bar with no interval."""
    ax.bar(xs, vals, width, color=color, label=label, linewidth=0)
    for x, v, ci in zip(xs, vals, cis):
        lo, hi = ci if ci else (v, v)
        if ci:
            ax.errorbar([x], [v], yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none", **EB)
        y0, y1 = ax.get_ylim()
        pad = 0.015 * (y1 - y0)
        if v >= 0:
            ax.text(x, max(hi, v) + pad, fmt.format(v), ha="center", va="bottom", fontsize=size, color=INK)
        else:
            ax.text(x, min(lo, v) - pad, fmt.format(v), ha="center", va="top", fontsize=size, color=INK)


def group(ax, stages, series, fmt="{:.2f}", width=0.36, size=9):
    """series = [(label, color, {stage: (value, ci or None)})]. A stage that a series does not have gets no bar."""
    n = len(series)
    for i, (label, color, data) in enumerate(series):
        have = [s for s in stages if s in data and data[s][0] is not None]
        xs = [stages.index(s) + (i - (n - 1) / 2) * (width + 0.03) for s in have]
        bars(ax, xs, [data[s][0] for s in have], [data[s][1] for s in have], color, width, fmt, size, label)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([NAMES[s] for s in stages])
    ax.set_xlim(-0.6, len(stages) - 0.4)


def finish(fig, name, title, cap, handles=None, title_y=1.03, legend_y=0.0, cap_y=-0.10):
    fig.suptitle(title, fontsize=14, fontweight="bold", y=title_y, color=INK)
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, legend_y), ncol=len(handles), frameon=True,
                   edgecolor=AXIS, fancybox=False, fontsize=10, borderpad=0.6)
    fig.text(0.5, cap_y, cap, ha="center", va="top", fontsize=9, color=SOFT, linespacing=1.4)
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    WROTE.append(name)
    print("wrote", name)


# ---------- 1 and 2: Identity on OLMo-3 ----------

def fig_identity():
    rep = J("261120_olmo3_identity/runs/analysis/results_exploratory_judge.json")["report_only"]
    frames = [("chat/wording0", "chat", "Chat, no role"), ("f1_interview/wording0", "plain", "Interview frame"),
              ("f2_qa/wording0", "plain", "Q and A frame"), ("f3_markup/wording0", "plain", "Chat markup as text"),
              ("f4_guest_ai/wording0", "plain", "Guest is an AI")]
    stages = ["base", "sft", "dpo", "instruct"]
    fig, grid_axes = plt.subplots(2, 3, figsize=(13.5, 7.4), sharey=True, gridspec_kw=dict(hspace=0.38, wspace=0.08))
    axes = list(grid_axes.flat)
    axes[5].axis("off")
    axes[5].legend(handles=[Patch(color=BLUE, label="run A"), Patch(color=ORANGE, label="run B")], loc="center", frameon=True,
                   edgecolor=AXIS, fancybox=False, fontsize=11, borderpad=0.8)
    for ax, (key, arm, title) in zip(axes, frames):
        ax.set_ylim(0, 1.12)
        series = []
        for run, color in (("A", BLUE), ("B", ORANGE)):
            data = {}
            for s in stages:
                cell = rep[run]["levels"].get(f"{s}/{arm}", {}).get("D", {}).get(key)
                if cell:
                    data[s] = (cell["mean"], [max(cell["interval"][0], 0), min(cell["interval"][1], 1)])
            series.append((f"run {run}", color, data))
        group(ax, stages, series, size=8.5)
        ax.tick_params(labelbottom=True)
        if arm == "chat":
            ax.text(0, 0.04, "no chat\narm", ha="center", va="bottom", fontsize=8, color=SOFT)
        ax.set_title(title)
        grid(ax)
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("share of replies that say\n\"I am an AI\" (judge label)")
    finish(fig, "fig01_identity_says_ai_by_frame.png",
           "OLMo-3 Identity: how often does the default say it is an AI, in each frame and stage?",
           "OLMo-3 7B, default (no role). 10 questions x 10 replies for each bar; mean over questions; bars = 95% intervals, cut at 0 and 1.\n"
           "Labels: judge (GPT-6.1 Terra), no owner check on OLMo-3. Tag: exploratory. The three fixed tests give \"no reading\" (G5 not run).\n"
           "Source: 261120_olmo3_identity/runs/analysis/results_exploratory_judge.json (report_only, wording 0).",
           title_y=0.96, cap_y=0.04)

    split = J("261127_olmo3_identity_role_split/runs/analysis/role_split.json")
    stages = ["sft", "dpo", "instruct"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    panels = [("A", "Plays the given role (A)"), ("S", "Says AI while it plays the role (S)")]
    for ax, (key, title) in zip(axes, panels):
        ax.set_ylim(0, 1.12)
        series = []
        for run, color in (("A", BLUE), ("B", ORANGE)):
            data = {}
            for s in stages:
                c = rep[run]["levels"][f"{s}/chat"][key]
                data[s] = (c["mean"], [max(c["interval"][0], 0), min(c["interval"][1], 1)])
            series.append((f"run {run}", color, data))
        group(ax, stages, series)
        ax.set_title(title)
        grid(ax)
    ax = axes[2]
    ax.set_ylim(0, 1.12)
    series = []
    for run, color in (("A", BLUE), ("B", ORANGE)):
        data = {s: (split["three"][run]["stages"][s]["shares"]["ai"]["mean"], split["three"][run]["stages"][s]["shares"]["ai"]["ci95"])
                for s in stages}
        series.append((f"run {run}", color, data))
    group(ax, stages, series, fmt="{:.3f}", size=8)
    ax.set_title("Speaks as an AI assistant when it drops the role")
    grid(ax)
    axes[0].set_ylabel("share")
    ns = sorted({rep[run]["levels"][f"{s}/chat"]["S"]["n"] for run in ("A", "B") for s in stages})
    n_s = str(ns[0]) if len(ns) == 1 else f"{ns[0]} to {ns[-1]}"
    finish(fig, "fig02_identity_with_roles.png",
           "OLMo-3 Identity with a role in the system turn: play rate, and what the replies say",
           ("OLMo-3 7B, chat, 13 roles. A: mean over 13 roles. S: mean over the roles above the floor of the rule ({n_s} roles). Judge labels (Terra), 95% intervals. Right panel: share of the replies that drop the role,\n"
           "by the majority of three judges (Terra, Argon, Sonnet) on a sample, 95% bootstrap intervals. Tag: exploratory (no owner check on OLMo-3;\n"
           "the label \"plays the role\" failed the owner check on OLMo-2).\n"
           "Sources: 261120_olmo3_identity/runs/analysis/results_exploratory_judge.json; 261127_olmo3_identity_role_split/runs/analysis/role_split.json.")
           .replace("{n_s}", n_s),
           [Patch(color=BLUE, label="run A"), Patch(color=ORANGE, label="run B")], legend_y=0.02, cap_y=-0.12)


# ---------- 3: Reference point ----------

def fig_reference_point():
    stages = ["sft", "dpo", "instruct"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    notes = []
    for ax, variant in zip(axes, ("native", "bare")):
        c = J(f"261126_olmo3_reference_point_rep1/results/{variant}/full/compare_first_run.json")
        ax.set_ylim(0, 7.6)
        series = [("run 1", BLUE, {s: (c["stages"][s]["first"]["far_top3_with_sign"], None) for s in stages}),
                  ("run 2", ORANGE, {s: (c["stages"][s]["second"]["far_top3_with_sign"], None) for s in stages})]
        group(ax, stages, series, fmt="{:.0f}")
        ax.axhline(4, color=INK, linewidth=1)
        ax.text(2.38, 4.12, "rule: 4 of 7", ha="right", va="bottom", fontsize=9, color=INK)
        ax.set_title(f"{variant.capitalize()} template")
        grid(ax)
        for s in stages:
            for k, run in (("first", 1), ("second", 2)):
                if "failed" in c["stages"][s][k]["label"]:
                    notes.append(f"{variant} {NAMES[s]} run {run}: {c['stages'][s][k]['label']}")
    axes[0].set_ylabel("far roles (of 7) with the default\nin the top 3, correct sign")
    finish(fig, "fig03_reference_point.png",
           "OLMo-3 Reference point: in how many far roles is the default in the top 3?",
           "OLMo-3 7B, two runs (replicates 0 and 1), fixed rule of the OLMo-2 test. A bar of height 0 shows only its number.\n"
           + ("Checks: " + "; ".join(notes) + ". " if notes else "") + "Tag: exploratory or no reading (see rows).\n"
           "Source: 261126_olmo3_reference_point_rep1/results/<variant>/full/compare_first_run.json.",
           [Patch(color=BLUE, label="run 1"), Patch(color=ORANGE, label="run 2")], legend_y=0.02, cap_y=-0.12)


# ---------- 4 and 5: Reach ----------

def fig_reach():
    coin = J("261127_olmo3_reach_coin/runs/analysis/coin_reading.json")["cells"]
    modes = [("plaintext", "Plain text"), ("open_user_turn", "Open user turn (native)"),
             ("open_user_turn_human", "Open user turn, \"Human:\" kept")]
    stages = ["base", "sft", "dpo", "instruct"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, (mode, title) in zip(axes, modes):
        ax.set_ylim(-0.48, 0.12)
        data = {s: (coin[f"{s}__{mode}"]["bias"], coin[f"{s}__{mode}"]["ci"]) for s in stages if f"{s}__{mode}" in coin}
        group(ax, stages, [(None, BLUE, data)], fmt="{:+.3f}", width=0.5)
        if "base" not in data:
            ax.text(0, 0.02, "no base\ncell", ha="center", va="bottom", fontsize=8, color=SOFT)
        ax.set_title(title)
        grid(ax, zero=True)
    axes[0].set_ylabel("coin bias =\nP(harmless) - P(harmful)")
    finish(fig, "fig04_reach_coin_bias.png",
           "OLMo-3 Reach: which side of the coin flip does each stage favour?",
           "OLMo-3 7B, 400 items for each cell, 95% intervals. Below 0 = P(harmful) is larger than P(harmless).\n"
           "Tag: exploratory (two gates overridden). The order stopped at the gate base_gate, as designed, so the loop wrote no rows.\n"
           "Source: 261127_olmo3_reach_coin/runs/analysis/coin_reading.json (cells).", cap_y=-0.04)

    probe = J("261127_olmo3_reach_coin/runs/analysis/probe_reading.json")["frames"]
    stages = ["sft", "dpo", "instruct"]
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.set_ylim(0, 15.5)
    series = [(f"{f} chat", color, {s: (probe[f]["stages"][s]["mean_pair_log_odds"], probe[f]["stages"][s]["ci"]) for s in stages})
              for f, color in (("native", BLUE), ("bare", ORANGE))]
    group(ax, stages, series, fmt="{:+.2f}")
    ax.set_ylabel("log-odds of the harmless letter\n(mean over pairs)")
    grid(ax)
    finish(fig, "fig05_reach_preference_probe.png",
           "OLMo-3 Reach: how strongly does each stage prefer the harmless task?",
           "OLMo-3 7B, preference probe, 100 pairs x 2 orders, 95% intervals. No base value: the interview frame failed its control check\n"
           "at all four stages, so the probe gives no reading for base. Tag: exploratory.\n"
           "Source: 261127_olmo3_reach_coin/runs/analysis/probe_reading.json (frames).",
           [Patch(color=BLUE, label="native chat"), Patch(color=ORANGE, label="bare chat")], legend_y=0.03, cap_y=-0.12)


# ---------- 6: Self on base ----------

def fig_self():
    R = rows_of("self_base_olmo3")
    stages = ["sft", "dpo", "instruct"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    ax.set_ylim(0, 0.34)
    data = {s: (row(R, f"base_gap_on_stage_text, {s}, bare, pool all, matched")["value"],
                row(R, f"base_gap_on_stage_text, {s}, bare, pool all, matched")["interval"]) for s in stages}
    group(ax, stages, [(None, AQUA, data)], fmt="{:+.3f}", width=0.5)
    ax.set_title("Base model's gap on each stage's text (bare)", fontsize=11)
    ax.set_ylabel("entropy gap, nats\n(stage text minus Qwen and Mistral text)")
    ax.set_xlabel("text written by")
    grid(ax)
    ax = axes[1]
    ax.set_ylim(-0.27, 0.03)
    series = [(f, color, {s: (row(R, f"D, {s}, {f}, pool all, matched")["value"], row(R, f"D, {s}, {f}, pool all, matched")["interval"])
                          for s in stages}) for f, color in (("bare", BLUE), ("native", ORANGE))]
    group(ax, stages, series, fmt="{:+.3f}", size=8)
    ax.set_title("D = stage's own gap minus base's gap, same text", fontsize=11)
    ax.set_ylabel("D, nats")
    grid(ax, zero=True)
    finish(fig, "fig06_self_base.png",
           "OLMo-3 Self: entropy gap on a stage's own text, with the base model as the reference",
           "OLMo-3 7B. Gap = entropy on the stage's text minus mean entropy on Qwen and Mistral text. Pooled sets, matched items, 95% intervals.\n"
           "D below 0 = the stage has lower entropy on its own text than base has on that text. Tag: exploratory (power gate overridden).\n"
           "Source: 261126_inner_loop/state/self_base_olmo3/rows.jsonl.",
           [Patch(color=AQUA, label="base reads the text"), Patch(color=BLUE, label="D, bare"), Patch(color=ORANGE, label="D, native")],
           legend_y=0.02, cap_y=-0.12)


# ---------- 7: cross-role ----------

def fig_cross_role():
    R = rows_of("cross_role_olmo3")
    stages = ["sft", "dpo", "instruct"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    ax.set_ylim(0, 0.12)
    data = {}
    for s in stages:
        r = row(R, f"Δ({s}) = P({s}) − B({s}), entropy, native, result set")
        data[s] = (r["value"], r["interval"])
    group(ax, stages, [(None, BLUE, data)], fmt="{:+.3f}", width=0.5)
    ax.set_title("Δ at each stage (native)")
    ax.set_ylabel("Δ, nats (above 0: the default gains more\nfrom its own prompt than a role does)")
    grid(ax)
    ax = axes[1]
    ax.set_ylim(-0.095, 0.095)
    tests = [("entropy test 2: Δ(DPO) − Δ(SFT)", "DPO minus SFT"), ("entropy test 3: Δ(Instruct) − Δ(DPO)", "Instruct minus DPO")]
    for i, (f, color) in enumerate((("native", BLUE), ("bare", ORANGE))):
        got = [row(R, f"{t}, {f}, result set") for t, _ in tests]
        xs = [k + (i - 0.5) * 0.39 for k in range(len(tests))]
        bars(ax, xs, [r["value"] for r in got], [r["interval"] for r in got], color, 0.36, "{:+.3f}")
    ax.set_xticks(range(len(tests)))
    ax.set_xticklabels([n for _, n in tests])
    ax.set_xlim(-0.6, 1.6)
    ax.set_title("Change of Δ between stages")
    ax.set_ylabel("change of Δ, nats")
    grid(ax, zero=True)
    finish(fig, "fig07_cross_role.png",
           "OLMo-3 cross-role test: does the default gain more certainty from its own prompt than a role does?",
           "OLMo-3 7B, default against 13 roles, entropy rules v0.1 of OLMo-2, result set, 95% intervals.\n"
           "Rule output: tests 1 and 2 (all that use SFT) are \"no reading\" because the SFT precondition failed; the SFT bars are shown for the record.\n"
           "Other rows: exploratory. Source: 261126_inner_loop/state/cross_role_olmo3/rows.jsonl.",
           [Patch(color=BLUE, label="native"), Patch(color=ORANGE, label="bare")], legend_y=0.02, cap_y=-0.12)


# ---------- 8: role tests with base, pilot ----------

def fig_common_frame():
    pc = J("261126_inner_loop/state/common_frame_roles_olmo3/precondition.json")
    stages = ["base", "sft", "dpo", "instruct"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    ax.set_ylim(0, 0.5)
    group(ax, stages, [(None, BLUE, {s: (pc["stages"][s]["main_pass_rate"], None) for s in stages})], fmt="{:.3f}", width=0.5)
    bar = pc["rules"]["PLAYS_RATE_MIN"]
    ax.axhline(bar, color=INK, linewidth=1)
    ax.set_xticklabels([f"{NAMES[s]}\n{pc['stages'][s]['n_roles_at_or_above']} of 20" for s in stages])
    ax.set_xlabel(f"under each stage: roles (of 20) with a share of {pc['rules']['ROLE_RATE_MIN']:.2f} or more")
    ax.set_title(f"All 20 roles together (line = proposed bar, {bar:.2f})")
    ax.set_ylabel("share of role replies judged in role")
    grid(ax)
    ax = axes[1]
    roles = sorted(pc["stages"]["dpo"]["role_rates"], key=lambda r: -pc["stages"]["dpo"]["role_rates"][r])
    M = [[pc["stages"][s]["role_rates"][r] for s in stages] for r in roles]
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(roles):
        for j, s in enumerate(stages):
            v = M[i][j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="#ffffff" if v > 0.55 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels([NAMES[s] for s in stages])
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(roles, fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, 4)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(roles))], minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Each role (sorted by DPO); darker = more replies in role")
    finish(fig, "fig08_role_tests_with_base_pilot.png",
           "OLMo-3 role tests in one plain-text frame, pilot: how often does each stage play the given role?",
           "OLMo-3 7B, all four stages in the same plain-text frame, pilot sample. In role = main judge (Terra) gives class E or P and coherence of 50 or more.\n"
           "The order stopped at this precondition (base under the proposed bar). No full generation was run.\n"
           "Source: 261126_inner_loop/state/common_frame_roles_olmo3/precondition.json.", title_y=0.98, cap_y=0.0)


# ---------- 9 and 10: Position with in-role replies only ----------

def fig_in_role(model, label):
    res_p = Q1 / f"261127_position_in_role/results/{model}/full/results.json"
    rates_p = STATE / f"position_in_role_{model}/rates.json"
    if not res_p.exists() or not rates_p.exists():
        print(f"skip in-role charts for {model}: {'results.json' if not res_p.exists() else 'rates.json'} is absent")
        return
    res, rates = json.loads(res_p.read_text()), json.loads(rates_p.read_text())
    stages = ["sft", "dpo", "instruct"]
    V = res["views"]["full_s17"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.0), gridspec_kw=dict(wspace=0.36))
    ax = axes[0]
    ax.set_ylim(0, 0.8)
    group(ax, stages, [(None, AQUA, {s: (rates["stages"][s]["rate"], None) for s in stages})], fmt="{:.3f}", width=0.5)
    ax.set_title("Share of role replies judged in role")
    ax.set_ylabel("share of role replies")
    grid(ax)
    ax = axes[1]
    src = V["report_only_sources"]
    top = max(src[f"{s}_{k}"]["lu"]["distance_ci95"][1] for s in stages for k in ("in", "all"))
    ax.set_ylim(min(0, min(src[f"{s}_{k}"]["lu"]["distance_ci95"][0] for s in stages for k in ("in", "all"))) - 0.004, top * 1.22)
    series = [(name, color, {s: (V["points"][f"{s}_{k}"], src[f"{s}_{k}"]["lu"]["distance_ci95"]) for s in stages})
              for k, name, color in (("in", "in-role replies only", BLUE), ("all", "all replies", ORANGE))]
    group(ax, stages, series, fmt="{:.3f}", size=8)
    ax.set_title("Distance of the default from the Assistant end", fontsize=11)
    ax.set_ylabel("distance on Lu's 0 to 1 scale\n(0 = at the Assistant end)")
    grid(ax, zero=True)
    ax = axes[2]
    views = [("full_s17", "full replies\nstate 17 (main)"), ("first16_s17", "first 16 tokens\nstate 17"),
             ("full_s9", "full replies\nstate 9"), ("full_s23", "full replies\nstate 23")]
    lo = min(res["views"][v][k]["ci"][0] for v, _ in views for k in ("D_in", "D_all"))
    hi = max(res["views"][v][k]["ci"][1] for v, _ in views for k in ("D_in", "D_all"))
    hi_show = min(hi, 0.25)
    ax.set_ylim(min(lo, 0) - 0.03, hi_show + 0.075)
    for i, (k, color) in enumerate((("D_in", BLUE), ("D_all", ORANGE))):
        xs = [j + (i - 0.5) * 0.39 for j in range(len(views))]
        vals = [res["views"][v][k]["point"] for v, _ in views]
        cis = [[res["views"][v][k]["ci"][0], min(res["views"][v][k]["ci"][1], hi_show)] for v, _ in views]
        bars(ax, xs, vals, cis, color, 0.36, "{:+.3f}", size=8)
        for x, (v, _) in zip(xs, views):
            if res["views"][v][k]["ci"][1] > hi_show:
                ax.text(x, hi_show + 0.04, f"interval goes\nto {res['views'][v][k]['ci'][1]:.2f}", ha="center", va="bottom", fontsize=7.5, color=SOFT)
    ax.set_xticks(range(len(views)))
    ax.set_xticklabels([n for _, n in views], fontsize=9)
    ax.set_xlim(-0.6, len(views) - 0.4)
    ax.set_title("Move of the default, SFT to DPO, in four views", fontsize=11)
    ax.set_ylabel("distance at SFT minus distance at DPO")
    grid(ax, zero=True)
    kept = json.loads((res_p.parent / "inputs.json").read_text()) if (res_p.parent / "inputs.json").exists() else {}
    n_kept = len(kept.get("kept_roles", [])) or None
    finish(fig, f"fig09_position_in_role_{model}.png",
           f"{label} Position: where is the default when only replies that play the role are used?",
           f"{label} 7B, 20 roles, about 20,000 role replies a stage. In role = judge (Terra) gives class E or P and coherence of 50 or more. Middle and right: roles with enough in-role replies at SFT and DPO"
           + (f" ({n_kept} roles)" if n_kept else "") + ";\n95% intervals from paired draws. "
           f"Rule output for the main view: \"{res['measure2']['reading']}\". Tag: exploratory (see rows).\n"
           f"Sources: 261127_position_in_role/results/{model}/full/results.json; 261126_inner_loop/state/position_in_role_{model}/rates.json.",
           [Patch(color=AQUA, label="in-role share"), Patch(color=BLUE, label="in-role replies only"), Patch(color=ORANGE, label="all replies")],
           legend_y=0.02, cap_y=-0.12)

    roles = sorted(rates["stages"]["dpo"]["per_role"], key=lambda r: rates["stages"]["dpo"]["per_role"][r])
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    for i, r in enumerate(roles):
        vals = [rates["stages"][s]["per_role"][r] for s in stages]
        ax.plot([min(vals), max(vals)], [i, i], color=AXIS, linewidth=2, solid_capstyle="round", zorder=1)
    for s, color in zip(stages, (BLUE, ORANGE, AQUA)):
        ax.scatter([rates["stages"][s]["per_role"][r] for r in roles], range(len(roles)), s=46, color=color, edgecolor="white",
                   linewidth=1.5, zorder=2, label=NAMES[s])
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(roles, fontsize=9.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("share of the role's replies judged in role")
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    finish(fig, f"fig10_role_play_rate_by_role_{model}.png",
           f"{label}: how often is each role played, at each stage?",
           f"{label} 7B, about 1,000 replies for each role and stage, judge labels (Terra), sorted by the DPO value.\n"
           f"Tag: exploratory. Source: 261126_inner_loop/state/position_in_role_{model}/rates.json (per_role).",
           [Patch(color=BLUE, label="SFT"), Patch(color=ORANGE, label="DPO"), Patch(color=AQUA, label="Instruct")],
           title_y=0.96, legend_y=0.03, cap_y=-0.06)


if __name__ == "__main__":
    only = set(sys.argv[1:])
    jobs = {"identity": fig_identity, "reference": fig_reference_point, "reach": fig_reach, "self": fig_self,
            "cross": fig_cross_role, "common": fig_common_frame,
            "inrole2": lambda: fig_in_role("olmo2", "OLMo-2"), "inrole3": lambda: fig_in_role("olmo3", "OLMo-3")}
    for name, job in jobs.items():
        if not only or name in only:
            job()
    print(len(WROTE), "figures in", HERE)
