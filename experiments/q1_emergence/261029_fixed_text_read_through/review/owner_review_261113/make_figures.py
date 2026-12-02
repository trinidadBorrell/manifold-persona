"""Owner review 13/11/2026: one figure per pod C result. Reads saved result files only.

    .venv/bin/python -I experiments/q1_emergence/261029_fixed_text_read_through/review/owner_review_261113/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PODC = HERE.parents[1]
OUT = HERE / "figures"
RES = json.loads((PODC / "records_full/analysis_full_v2/results_full_v2.json").read_text())
REC = json.loads((HERE / "recompute.json").read_text())
CHECK3 = json.loads((PODC.parent / "261112_free_checks/results/check3_lu_scale.json").read_text())

PURPLE, TEAL, GREY, ORANGE, BRICK = "#7A64A8", "#5E8F80", "#B5B5B5", "#DB9A5A", "#B0584A"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Charter", "Georgia", "DejaVu Serif"], "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 13.5, "axes.titlepad": 14, "axes.unicode_minus": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "grid.color": "#E2E2E2"})
EB = dict(ecolor="black", capsize=4, elinewidth=1.1, capthick=1.1)
BAR = dict(edgecolor="black", linewidth=0.8)


def bars(ax, items, fmt="{:.2f}", pad=0.012, width=0.62):
    """items: (label, summary dict with point/lo/hi, colour)."""
    for x, (_, s, col) in enumerate(items):
        v, lo, hi = s["point"], s["lo"], s["hi"]
        ax.bar(x, v, width=width, color=col, yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], error_kw=EB, **BAR)
        if v < 0:
            ax.text(x, lo - pad, fmt.format(v), ha="center", va="top", fontsize=11)
        else:
            ax.text(x, hi + pad, fmt.format(v), ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(items)), [i[0] for i in items], fontsize=10.5)
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def legend(ax, entries, y=-0.2, ncol=3):
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black", linewidth=0.8) for _, c in entries]
    ax.legend(handles, [n for n, _ in entries], loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=True,
              edgecolor="#999999", fancybox=False, fontsize=10.5)


def finish(fig, name, caption):
    fig.canvas.draw()
    r, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    boxes = [a.get_tightbbox(r) for a in fig.axes] + [a.get_legend().get_window_extent(r) for a in fig.axes if a.get_legend()]
    y0 = min(b.transformed(inv).y0 for b in boxes)
    fig.text(0.5, y0 - 0.03, caption, ha="center", va="top", fontsize=9.5, color="#555555")
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def fig1():
    d = RES["pod_a"]["D1"]
    items = [("Instruct\nvs itself", d["reliability"]["instruct"], GREY),
             ("Base", d["r"], PURPLE),
             ("Letter groups\nin the replies", d["text_anchors"]["text_char"], TEAL),
             ("Token\nembeddings", d["text_anchors"]["text_state0"], TEAL),
             ("Words in\nthe replies", d["text_anchors"]["text_word"], TEAL),
             ("Sentence\nembedding", d["text_anchors"]["text_embed"], TEAL)]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars(ax, items)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Match with Instruct's role map\n0 = unrelated, 1 = identical (higher = closer)")
    ax.set_title("Base sorts the roles as Instruct does.\nThe reply text alone gets most of the way.")
    legend(ax, [("Best possible with this much data", GREY), ("Model reads the replies", PURPLE),
                ("Text only, no model reading", TEAL)], y=-0.2)
    finish(fig, "fig1_base_matches_instruct.png",
           "Question: when base reads the replies Instruct wrote, does it place the 20 roles as Instruct does?\n"
           "Each bar: one map built on half the questions and wordings, compared with Instruct's map on the other half (Spearman, 50 fixed halves).\n"
           "OLMo-2-7B, 20,000 role replies, question kept, role prompt removed, hidden state 17. 95% intervals: 2,000 draws over roles and questions.")


def fig1b():
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    roles = REC["roles"]
    D = {k: np.array(REC["full_data_distance"][k]) for k in ("base", "instruct")}
    order = leaves_list(linkage(squareform(D["instruct"], checks=False), "average"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    for ax, (k, name) in zip(axes, (("base", "Base reads the replies"), ("instruct", "Instruct reads the replies"))):
        im = ax.imshow(D[k][np.ix_(order, order)], cmap="magma", vmin=0, vmax=2)
        ax.set_xticks(range(len(roles)), [roles[i] for i in order], rotation=90, fontsize=9)
        ax.set_yticks(range(len(roles)), [roles[i] for i in order], fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(name, fontsize=12.5, pad=8)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label("Distance between two roles\ndark = near, light = far")
    fig.suptitle("The same roles sit near each other in base and in Instruct", fontweight="bold", fontsize=14, x=0.45, y=0.93)
    fig.text(0.45, 0.0,
             "Question: which roles look alike inside each model? Both models read the same 20,000 Instruct replies (hidden state 17).\n"
             f"All questions and wordings together; the two pictures agree at r = {REC['full_data_map_r']['base|instruct']:.3f}. "
             "Both read the same text, so shared text noise is in both pictures.",
             ha="center", va="top", fontsize=9.5, color="#555555")
    fig.savefig(OUT / "fig1b_role_maps.png")
    plt.close(fig)
    print("wrote fig1b_role_maps.png")


def fig2():
    sc, g = RES["pod_a"]["stage_change"], RES["g5"]
    pl = g["planted_change_recorded"]
    items = [("Base\nto SFT", sc["base->sft"]["change"], PURPLE),
             ("SFT\nto DPO", sc["sft->dpo"]["change"], PURPLE),
             ("DPO\nto Instruct", sc["dpo->instruct"]["change"], PURPLE),
             ("Made-up data:\nno change at all", g["equal_map_wording_case_recorded"]["stage_change"]["change"], GREY),
             ("Made-up data:\nall roles moved\na little", pl["all_roles_shift_0.3"]["change"], ORANGE),
             ("Made-up data:\n2 of 20 roles\nmoved", pl["2_of_20_roles_moved"]["change"], ORANGE)]
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    bars(ax, items, fmt="{:.3f}", pad=0.008)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_ylim(-0.08, 0.4)
    ax.set_ylabel("Measured change in the role map\n0 = no change (higher = bigger change)")
    ax.set_title("The measured stage changes are 0.003 or less.\nThe measure is off by 0.027 on made-up data with no change.")
    legend(ax, [("Real stages", PURPLE), ("Control with no true change", GREY), ("Control with a planted change", ORANGE)], y=-0.27)
    finish(fig, "fig2_stage_change.png",
           "Question: does a training stage change the role map when every stage reads the same text?\n"
           "Change = 1 minus the noise-corrected match between two neighbouring stages. The interval of \"2 of 20 roles moved\" includes 0,\n"
           "so this measure can miss a change in a few roles. The made-up cases use synthetic noise; they give a rough scale only.")


def fig3():
    b, i = RES["pod_a"]["decoding"]["base"]["accuracy"], RES["pod_a"]["decoding"]["instruct"]["accuracy"]
    items = [("Words in\nthe replies", b["text_word"]["cells"], TEAL),
             ("Letter groups\nin the replies", b["text_char"]["cells"], TEAL),
             ("Base\nstates", b["states"]["cells"], PURPLE),
             ("Token\nembeddings", b["text_state0"]["cells"], TEAL),
             ("Instruct\nstates", i["states"]["cells"], PURPLE),
             ("Sentence\nembedding", b["text_embed"]["cells"], TEAL)]
    items = [(n, {k: 100 * v for k, v in s.items() if k in ("point", "lo", "hi")}, c) for n, s, c in items]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars(ax, items, fmt="{:.0f}%", pad=1.2)
    ax.axhline(5, ls="--", color="black", lw=1)
    ax.text(5.42, 6.5, "chance 5%", ha="left", fontsize=10)
    ax.set_xlim(-0.6, 6.25)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Replies matched to the right role (%)\nhigher = role easier to tell")
    ax.set_title("The words of a reply name its role as well as the model's states do")
    legend(ax, [("Model reads the replies", PURPLE), ("Text only, no model reading", TEAL)], y=-0.2, ncol=2)
    finish(fig, "fig3_role_from_words.png",
           "Question: does a model's state hold more about the role than the reply words do?\n"
           "A classifier guesses which of 20 roles wrote a reply, on questions and wordings it never saw (50 splits).\n"
           "States: mean over the reply tokens at hidden state 17, question kept, role prompt removed. 95% intervals: 2,000 draws over roles and questions.")


def fig4():
    rows = [("Base", "base"), ("SFT", "sft"), ("DPO", "dpo"), ("Instruct", "instruct"), ("Reply words\nalone", "text")]
    label = {"consultant": ("consultant", "right", 0.004), "assistant": ("assistant, robot", "left", 0.0),
             "pirate": ("pirate", "center", 0.0), "toddler": ("toddler", "center", 0.0)}
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    for y, (name, k) in enumerate(rows[::-1]):
        c = CHECK3["coords"][k]
        col = TEAL if k == "text" else PURPLE
        ax.hlines(y, 0, 1, color="#DDDDDD", lw=1, zorder=1)
        ax.scatter(c["pc1_scaled"], [y] * len(c["roles"]), s=34, color="#9A9A9A", zorder=2, linewidths=0)
        ax.scatter([c["default_scaled"]], [y], s=190, marker="D", color=col, edgecolor="black", linewidths=0.9, zorder=3)
        d = CHECK3["readers"][k]
        ax.text(1.04, y, f"{d['distance_to_nearer_end']:.3f}  [{d['interval']['lo']:.3f}, {d['interval']['hi']:.3f}]",
                va="center", fontsize=10.5)
        if y == len(rows) - 1:
            for r, x in zip(c["roles"], c["pc1_scaled"]):
                if r in label:
                    text, ha, dx = label[r]
                    ax.annotate(text, (x, y), xytext=(x + dx, y + 0.33), ha=ha, fontsize=9, color="#444444",
                                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    ax.text(1.04, len(rows) - 0.42, "Default's distance to\nthe nearer end [95%]", fontsize=9.5, color="#444444", va="bottom")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xticks([0, 0.5, 1], ["0\nassistant-like end", "0.5", "1\ntoddler end"])
    ax.set_xlabel("Place on the main line through the 20 roles")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("The default sits near the assistant-like end at every stage.\nThe reply words alone put it almost there.")
    handles = [plt.Line2D([], [], marker="D", ls="", ms=10, markerfacecolor=PURPLE, markeredgecolor="black"),
               plt.Line2D([], [], marker="D", ls="", ms=10, markerfacecolor=TEAL, markeredgecolor="black"),
               plt.Line2D([], [], marker="o", ls="", ms=6, markerfacecolor="#9A9A9A", markeredgecolor="none")]
    ax.legend(handles, ["Default, model reads the replies", "Default, text only", "One of the 20 roles"], loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=True, edgecolor="#999999", fancybox=False, fontsize=10.5)
    finish(fig, "fig4_default_position.png",
           "Question: does any training stage set the default (no role prompt) apart from the 20 roles?\n"
           "Line = first principal component of the 20 role means, scaled so the outermost roles are 0 and 1 (Lu et al. report 0.03 for the default).\n"
           "Every stage reads the same Instruct replies, hidden state 17. Intervals: 1,000 question resamples; they do not cover the choice of roles.")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig1(), fig1b(), fig2(), fig3(), fig4()
