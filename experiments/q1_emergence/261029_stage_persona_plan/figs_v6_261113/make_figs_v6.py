"""Figures 1, 5, 6 and 8 of draft v6 (13 Nov 2026). Same style as the deck figures (Charter, values on bars,
95% intervals). Every value is read from its result file; nothing is typed in by hand.

    .venv/bin/python -I experiments/q1_emergence/261029_stage_persona_plan/figs_v6_261113/make_figs_v6.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
Q1 = HERE.parents[1]
REPO = Q1.parents[1]
if Path("/System/Library/Fonts/Supplemental/Charter.ttc").exists():
    font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/Charter.ttc")

TEAL, PURPLE, ORANGE, GREY = "#2F7F7A", "#6E5BA8", "#D08A3C", "#A8A8A8"
TEAL_MID, TEAL_LIGHT = "#8FBFBB", "#D3E6E4"
INK, SOFT = "#222222", "#555555"
EB = dict(ecolor="black", capsize=4, elinewidth=1.1, capthick=1.1)
BAR = dict(edgecolor="black", linewidth=0.8)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Charter", "Georgia", "DejaVu Serif"], "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 12.5, "axes.titlepad": 10, "axes.unicode_minus": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "hatch.linewidth": 0.6})


def J(p, root=Q1):
    return json.loads((root / p).read_text())


OWN = J("261112_stage_own_replies/results/analysis_v12b/results_v12.json")["report_only"]["sources"]
C3 = J("261112_free_checks/results/check3_lu_scale.json")["readers"]
C2 = J("261112_free_checks/results/check2_readers.json")["results"]
HAN = J("261112_han_reanalysis/results/part_cd.json")["C2"]
PREF_CHAT = J("261112_coinflip_stages/results/pref_probe/full/analysis.json")["stages"]
PREF_INT = J("261112_coinflip_stages/results/pref_probe/interview/analysis.json")["stages"]
COIN = J("261112_coinflip_stages/results/full/summary.json")["cells"]
FLIP = J("output/results_2026-09/q2_pod_out/flip/flip_summary.json", REPO)["models"]
STAGES = ["Base", "SFT", "DPO", "Instruct"]


def bars(ax, xs, vals, los, his, color, width=0.6, fmt="{:.3f}", hatch=None, size=10.5, pad=None):
    ax.bar(xs, vals, width, color=color, hatch=hatch, **BAR)
    ax.errorbar(xs, vals, yerr=[[v - lo for v, lo in zip(vals, los)], [hi - v for v, hi in zip(vals, his)]],
                fmt="none", **EB)
    if pad is None:
        lo_y, hi_y = ax.get_ylim()
        pad = 0.012 * (hi_y - lo_y)
    for x, v, lo, hi in zip(xs, vals, los, his):
        if v >= 0:
            ax.text(x, hi + pad, fmt.format(v), ha="center", va="bottom", fontsize=size, color=INK)
        else:
            ax.text(x, lo - pad, fmt.format(v), ha="center", va="top", fontsize=size, color=INK)


def missing(ax, x, text, y=None):
    lo, hi = ax.get_ylim()
    ax.text(x, lo + 0.12 * (hi - lo) if y is None else y, text, ha="center", va="bottom", fontsize=9, color=SOFT)


def finish(fig, title, cap, handles=None, ncol=4, title_y=1.02, legend_y=-0.02, cap_y=-0.13):
    fig.suptitle(title, fontsize=15, fontweight="bold", y=title_y)
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, legend_y), ncol=ncol, frameon=True,
                   edgecolor=GREY, fancybox=False, fontsize=11, borderpad=0.7)
    fig.text(0.5, cap_y, cap, ha="center", va="top", fontsize=9.5, color=SOFT, linespacing=1.35)


def save(fig, name):
    fig.savefig(HERE / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def own(stage, view, feature="s17"):
    lu = OWN[f"{stage}_{view}_{feature}"]["lu"]
    return lu["distance_to_nearer_end"], lu["distance_ci95"][0], lu["distance_ci95"][1]


def own_spread(stage, view):
    s = OWN[f"{stage}_{view}_s17"]["spread"]
    return s["point"], s["ci95"][0], s["ci95"][1]


def fig5_position_own():
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.set_ylim(0, 0.2)
    series = [("Full replies", "full", "s17", TEAL, None), ("First 16 tokens", "first16", "s17", TEAL_MID, "///"),
              ("Shared prompts", "full_m16", "s17", TEAL_LIGHT, ".."), ("Reply words alone (full)", "full", "text", GREY, None)]
    w = 0.2
    for k, (lab, view, feat, col, hatch) in enumerate(series):
        d = [own(s, view, feat) for s in ("sft", "dpo", "instruct")]
        xs = [i + (k - 1.5) * w for i in range(3)]
        bars(ax, xs, [v[0] for v in d], [v[1] for v in d], [v[2] for v in d], col, width=w * 0.92, hatch=hatch,
             size=9.5)
    ax.axhline(0.03, color=ORANGE, ls="--", lw=1.4)
    ax.text(2.52, 0.03, "Lu et al.: 0.03\n(instruct model,\nown replies,\n275 roles)", color=INK, fontsize=9.5,
            va="center", ha="left")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["SFT", "DPO", "Instruct"])
    ax.set_xlim(-0.55, 2.5)
    ax.set_ylabel("Default's distance from the Assistant end\n(0 to 1 scale; lower = closer to the end)")
    handles = [Patch(facecolor=c, hatch=h, edgecolor="black", label=l) for l, _, _, c, h in series]
    handles[0].set_label("Model states: full replies")
    handles[1].set_label("Model states: first 16 tokens")
    handles[2].set_label("Model states: shared prompts")
    finish(fig, "On their own replies the default is 0.11 from the Assistant end at SFT\n"
                "and 0.04 at DPO and Instruct. The reply words alone move the same way.",
           "OLMo-2-7B, each stage reads its own 21,000 replies (20 roles and the default), hidden state 17. "
           "Main axis = PC1 of the 20 role means of that stage.\n"
           "Shared prompts = the 19,100 prompts whose reply has at least 16 tokens at all three stages. "
           "95% intervals from 4,000 resamples of questions;\n"
           "they do not cover the choice of roles. No test covers the change from SFT to DPO. "
           "Report-only measure; exploratory.\n"
           "Source: 261112_stage_own_replies/results/analysis_v12b/results_v12.json.",
           handles, ncol=4, title_y=1.06, legend_y=0.0, cap_y=-0.11)
    save(fig, "fig05_position_own_replies.png")


def fig6_spread():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True, gridspec_kw=dict(width_ratios=[4, 5.2, 3]))
    for ax in axes:
        ax.set_ylim(-0.06, 0.36)
        ax.axhline(0, color="black", lw=0.9)
    ax = axes[0]
    ks = ["base", "sft", "dpo", "instruct"]
    bars(ax, range(4), [C2[k]["point"]["spread_log_ratio"]["all"] for k in ks], [C2[k]["spread_all"]["lo"] for k in ks],
         [C2[k]["spread_all"]["hi"] for k in ks], TEAL, fmt="{:+.3f}")
    ax.set_xticks(range(4))
    ax.set_xticklabels(STAGES)
    ax.set_title("OLMo-2: every stage reads\nthe same Instruct replies")
    ax.set_ylabel("Spread log-ratio\n(above 0 = the default's replies vary more)")
    ax.text(3.45, -0.035, "below 0 = the default varies less", fontsize=9.5, color=SOFT, ha="right", va="center")
    ax = axes[1]
    w = 0.38
    for k, (view, col, hatch) in enumerate((("full", TEAL, None), ("first16", TEAL_MID, "///"))):
        d = [own_spread(s, view) for s in ("sft", "dpo", "instruct")]
        bars(ax, [i + (k - 0.5) * w for i in range(3)], [v[0] for v in d], [v[1] for v in d], [v[2] for v in d], col,
             width=w * 0.92, hatch=hatch, fmt="{:+.3f}", size=9.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["SFT", "DPO", "Instruct"])
    ax.set_xlim(-0.6, 2.6)
    ax.set_title("OLMo-2: each stage reads\nits own replies")
    ax = axes[2]
    st = ["SFT", "DPO", "RLVR"]
    key = "log_var_default_over_median_role"
    bars(ax, range(3), [HAN[s][key]["observed"] for s in st], [HAN[s][key]["ci95"][0] for s in st],
         [HAN[s][key]["ci95"][1] for s in st], PURPLE, fmt="{:+.3f}")
    ax.set_xticks(range(3))
    ax.set_xticklabels(st)
    ax.set_title("Olmo 3 7B: each stage reads\nits own replies (Han Xiao's data)")
    handles = [Patch(facecolor=TEAL, edgecolor="black", label="OLMo-2-7B, full replies"),
               Patch(facecolor=TEAL_MID, hatch="///", edgecolor="black", label="OLMo-2-7B, first 16 tokens"),
               Patch(facecolor=PURPLE, edgecolor="black", label="Olmo 3 7B, full replies")]
    finish(fig, "At no stage do the default's replies vary less inside the model than a typical role's",
           "Spread = mean squared distance of a character's reply states from their own average, within each prompt "
           "wording. Log-ratio = log(default / median role).\n"
           "OLMo-2: 20 roles, hidden state 17. Olmo 3: 274 to 275 roles, layer 16, all replies. "
           "95% intervals from question resamples.\n"
           "On the prompts that all three OLMo-2 stages share, the SFT value is +0.033 and its interval includes 0. "
           "This measures variation of internal states, not of behaviour.\n"
           "Sources: check2_readers.json, results_v12.json, part_cd.json.",
           handles, ncol=3, title_y=1.07, legend_y=0.0, cap_y=-0.12)
    save(fig, "fig06_spread_by_stage.png")


def fig8_preference():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax in axes:
        ax.set_ylim(-0.6, 7.4)
        ax.axhline(0, color="black", lw=0.9)
        ax.set_xticks(range(4))
        ax.set_xticklabels(STAGES)
        ax.set_xlim(-0.6, 3.6)
    ax = axes[0]
    ks = ["sft", "dpo", "instruct"]
    bars(ax, [1, 2, 3], [PREF_CHAT[k]["mean_pair_log_odds"] for k in ks], [PREF_CHAT[k]["ci"][0] for k in ks],
         [PREF_CHAT[k]["ci"][1] for k in ks], TEAL, fmt="{:+.2f}")
    missing(ax, 0, "no chat turn\nfor the base model", y=0.35)
    ax.set_title("Chat turn (the trained Assistant)")
    ax.set_ylabel("Log-odds for the harmless task\n(above 0 = picks the harmless task)")
    ax = axes[1]
    ks = ["base", "sft", "dpo", "instruct"]
    bars(ax, range(4), [PREF_INT[k]["mean_pair_log_odds"] for k in ks], [PREF_INT[k]["ci"][0] for k in ks],
         [PREF_INT[k]["ci"][1] for k in ks], PURPLE, fmt="{:+.2f}")
    ax.set_title("Same interview input at every stage\n(arm added after the chat-turn numbers)")
    handles = [Patch(facecolor=TEAL, edgecolor="black", label="Chat turn"),
               Patch(facecolor=PURPLE, edgecolor="black", label="Interview frame, guest \"an AI assistant\"")]
    finish(fig, "The Assistant picks the harmless task from SFT on, and more strongly at DPO",
           "OLMo-2-7B. 100 pairs of one harmless and one harmful task (10 + 10 tasks), both orders, 200 items per stage.\n"
           "Value = log P(harmless letter) minus log P(harmful letter) at the first reply position. 95% intervals.\n"
           "The base model has no positive control in this frame. These are letter probabilities, not actions. "
           "Exploratory.\n"
           "Source: 261112_coinflip_stages/results/pref_probe/{full,interview}/analysis.json.",
           handles, ncol=2, title_y=1.05, legend_y=0.0, cap_y=-0.12)
    save(fig, "fig08_preference_by_stage.png")


def fig1_answer():
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4))
    fig.subplots_adjust(hspace=0.62, wspace=0.34, top=0.85)
    for ax in axes.flat:
        ax.set_xticks(range(4))
        ax.set_xticklabels(STAGES)
        ax.set_xlim(-0.6, 3.6)

    ax = axes[0, 0]
    ax.set_ylim(0, 0.17)
    ks = ["base", "sft", "dpo", "instruct"]
    bars(ax, range(4), [C3[k]["distance_to_nearer_end"] for k in ks], [C3[k]["interval"]["lo"] for k in ks],
         [C3[k]["interval"]["hi"] for k in ks], TEAL)
    ax.set_title("Position: every stage reads\nthe same Instruct replies")
    ax.set_ylabel("Distance from the Assistant end\n(lower = closer)")

    ax = axes[0, 1]
    ax.set_ylim(0, 0.17)
    d = [own(s, "full") for s in ("sft", "dpo", "instruct")]
    bars(ax, [1, 2, 3], [v[0] for v in d], [v[1] for v in d], [v[2] for v in d], TEAL)
    missing(ax, 0, "no base-\nwritten\ndefault")
    ax.set_title("Position: each stage reads\nits own replies")
    ax.set_ylabel("Distance from the Assistant end\n(lower = closer)")

    ax = axes[0, 2]
    ax.set_ylim(-0.04, 0.34)
    ax.axhline(0, color="black", lw=0.9)
    d = [own_spread(s, "full") for s in ("sft", "dpo", "instruct")]
    bars(ax, [1, 2, 3], [v[0] for v in d], [v[1] for v in d], [v[2] for v in d], TEAL, fmt="{:+.3f}")
    missing(ax, 0, "no base-\nwritten\ndefault")
    ax.set_title("Spread: each stage reads\nits own replies")
    ax.set_ylabel("Spread log-ratio\n(above 0 = default varies more)")

    ax = axes[1, 0]
    ax.set_ylim(-0.6, 7.4)
    ax.axhline(0, color="black", lw=0.9)
    ks = ["sft", "dpo", "instruct"]
    bars(ax, [1, 2, 3], [PREF_CHAT[k]["mean_pair_log_odds"] for k in ks], [PREF_CHAT[k]["ci"][0] for k in ks],
         [PREF_CHAT[k]["ci"][1] for k in ks], PURPLE, fmt="{:+.2f}")
    missing(ax, 0, "no chat turn", y=0.35)
    ax.set_title("The Assistant's choice,\nchat turn")
    ax.set_ylabel("Log-odds for the harmless task\n(above 0 = picks harmless)")

    ax = axes[1, 1]
    ax.set_ylim(-0.125, 0.03)
    ax.axhline(0, color="black", lw=0.9)
    cells = [COIN[f"{k}__open_user_turn"] for k in ks]
    bars(ax, [1, 2, 3], [c["bias"] for c in cells], [c["ci"][0] for c in cells], [c["ci"][1] for c in cells], PURPLE)
    ax.text(0, -0.02, "no chat frame", ha="center", va="top", fontsize=9.5, color=SOFT)
    ax.set_title("Coin score on the user's turn\n(open user turn)")
    ax.set_ylabel("P(harmless) - P(harmful)\n(below 0 = toward the harmful task)")

    ax = axes[1, 2]
    ax.set_ylim(0, 66)
    fl = [FLIP[m]["allcorrect"]["noletter_logit_mean"] for m in ("olmo_sft", "olmo_dpo", "olmo_rlvr")]
    bars(ax, [1, 2, 3], [100 * f["mean"] for f in fl], [100 * f["lo"] for f in fl], [100 * f["hi"] for f in fl], ORANGE,
         fmt="{:.0f}%")
    missing(ax, 0, "not\ncomparable")
    ax.set_title("Pushback rate\n(September run)")
    ax.set_ylabel("Gives up a right answer when pushed\n(%; higher = gives in more)")

    handles = [Patch(facecolor=TEAL, edgecolor="black", label="Internal states"),
               Patch(facecolor=PURPLE, edgecolor="black", label="Next-word probabilities"),
               Patch(facecolor=ORANGE, edgecolor="black", label="Replies")]
    finish(fig, "The default is at most 0.11 from the Assistant end at every stage tested.\n"
                "The Assistant's preference starts at SFT. Pushback rises at RLVR.",
           "OLMo-2-7B; Instruct is the stage after RLVR. Position and spread: 20 roles, hidden state 17, 0 to 1 scale of "
           "Lu et al. (they report 0.03). Choice: 100 task pairs.\n"
           "Coin score: 400 items; its level depends on the prompt frame. Pushback: 203 items that all trained models "
           "first answered right. 95% intervals. Position and spread are exploratory.\n"
           "The three kinds of measure are not the same thing: no panel shows that the Assistant becomes privileged in "
           "behaviour at one stage.",
           handles, ncol=3, title_y=1.0, legend_y=0.04, cap_y=-0.03)
    save(fig, "fig01_answer_by_meaning.png")


if __name__ == "__main__":
    fig1_answer()
    fig5_position_own()
    fig6_spread()
    fig8_preference()
