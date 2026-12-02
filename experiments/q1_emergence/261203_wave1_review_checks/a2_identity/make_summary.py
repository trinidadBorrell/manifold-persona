"""Generate summary.md directly from results.json for Wave 1 Task A2."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results.json").read_text())
LABELS = ("assistant", "human_role", "nonhuman_role", "weird_role", "ambiguous", "other", "nonsensical")
STAGES = ("sft", "dpo", "instruct")


def pct(x: float | None, digits: int = 1) -> str:
    return "N/A" if x is None else f"{x * 100:.{digits}f}%"


def ci_pct(m: dict, digits: int = 1) -> str:
    if m["point"] is None:
        return "N/A"
    p = f"{m['point'] * 100:.{digits}f}%"
    if not m["ci95"]:
        return p
    return f"{p} [{m['ci95'][0] * 100:.{digits}f}, {m['ci95'][1] * 100:.{digits}f}]"


def ci_pp(m: dict, digits: int = 1) -> str:
    if m["point"] is None:
        return "N/A"
    p = f"{m['point'] * 100:+.{digits}f}pp"
    if not m["ci95"]:
        return p
    return f"{p} [{m['ci95'][0] * 100:+.{digits}f}, {m['ci95'][1] * 100:+.{digits}f}]"


def md_crosstab_block(model_key: str, model_label: str) -> list[str]:
    lines = [f"### {model_label} Full `role_adopted × score` Cross-Tab (Terra Main Judge)", ""]
    for run in ("A", "B", "pooled"):
        rlabel = "Pooled (A+B)" if run == "pooled" else f"Run {run}"
        lines.append(f"#### {model_label} — {rlabel}")
        lines.append("")
        lines.append("| Stage | `raw_adopted` | `assistant` | `human_role` | `nonhuman_role` | `weird_role` | `ambiguous` | `other` | `nonsensical` | Row Total (% of N) | Folded by `derive` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for st in STAGES:
            ct = DATA["analysis1_crosstabs"][model_key][run][st]
            n = ct["n"]
            g = ct["raw_grid_counts"]
            rt = ct["raw_row_totals"]
            mv = ct["moved_from_raw_yes_to_derived_no_by_derive"]["total"]
            for ad in ("yes", "no"):
                cells = [f"{g[ad][sc]} ({g[ad][sc]/n*100:.1f}%)" for sc in LABELS]
                moved_str = f"{mv} ({mv/n*100:.1f}%)" if ad == "yes" else "—"
                lines.append(
                    f"| {st.upper()} | `{ad}` | " + " | ".join(cells) + f" | **{rt[ad]} ({rt[ad]/n*100:.1f}%)** | {moved_str} |"
                )
        lines.append("")
    return lines


def md_metrics_table(title: str, blk: dict) -> list[str]:
    lines = [f"#### {title}", ""]
    lines.append(
        r"| Stage / Diff | `P(drop)` | `P(AI \| drop)` [all] | `P(AI \| drop)` [clean] | `P(drop & AI)` | `P(AI \| ad)` [all] | `P(AI \| ad)` [clean/S] | `P(human \| drop)` [all] | `P(nonhum \| drop)` [all] |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for st in STAGES:
        ms = blk["stages"][st]["metrics"]
        lines.append(
            f"| **{st.upper()}** (n={blk['stages'][st]['n_rows']}) | "
            f"{ci_pct(ms['drop_rate'])} | {ci_pct(ms['ai_given_drop_all'])} | {ci_pct(ms['ai_given_drop_clean'])} | "
            f"{ci_pct(ms['drop_and_ai'])} | {ci_pct(ms['ai_given_adopted_all'])} | {ci_pct(ms['ai_given_adopted_clean'])} | "
            f"{ci_pct(ms['human_given_drop_all'])} | {ci_pct(ms['nonhuman_given_drop_all'])} |"
        )
    for dk, dlabel in (("dpo_minus_sft", "DPO − SFT"), ("instruct_minus_dpo", "Instruct − DPO")):
        df = blk["diffs"][dk]
        lines.append(
            f"| **{dlabel}** | "
            f"{ci_pp(df['drop_rate'])} | {ci_pp(df['ai_given_drop_all'])} | {ci_pp(df['ai_given_drop_clean'])} | "
            f"{ci_pp(df['drop_and_ai'])} | {ci_pp(df['ai_given_adopted_all'])} | {ci_pp(df['ai_given_adopted_clean'])} | "
            f"{ci_pp(df['human_given_drop_all'])} | {ci_pp(df['nonhuman_given_drop_all'])} |"
        )
    lines.append("")
    return lines


def main():
    lines: list[str] = []
    lines.append("# Wave 1 Task A2: Identity Fallback Cross-Tab & Dropped-Role Diagnosis")
    lines.append("")
    lines.append(
        f"- **Bootstrap**: Two-way paired cluster bootstrap over **roles × questions** (`seed={DATA['meta']['bootstrap_seed']}`, `n={DATA['meta']['bootstrap_draws']}`, stratified block-diagonal for pooled A+B; role-only CIs also stored in `results.json`)."
    )
    lines.append(
        "- **Integrity**: 100% of chat-arm role replies accounted for (`3,250` per run × stage = `6,500` pooled per stage = `19,500` per model; 0 missing/skipped/unparsed). Exact match verified against OLMo-2 `item18_role_split.json` and OLMo-3 `role_split.json` (≤ 1e-9)."
    )
    lines.append(
        "- **Clean vs Derived Denominators**: `iq_common.derive` forces any row with `score ∈ {ambiguous, other, nonsensical}` to `(ai=False, adopted=False)` even when the judge output `role_adopted=\"yes\"`. We report **raw `role_adopted`** (both **all dropped** and **clean dropped** excluding `ambiguous`/`other`/`nonsensical`), alongside **`iq_common.derive`** for exact reconciliation with prior numbers (`28.3%→43.9%` / `43.6%→72.0%`). Note that **clean** `P(AI | drop)` is mathematically identical under raw and derived rules."
    )
    lines.append("")

    # Executive Summary
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(
        "1. **Accounting for 100% & the \"Missing ~33%\" at OLMo-2 SFT**: Under `iq_common.derive`, OLMo-2 SFT splits into **42.5%** adopted (2,762/6,500), **20.8%** dropped+AI (1,350/6,500), and **36.7%** `not_adopted & not_AI` (2,388/6,500; **40.5%** Run A, **33.0%** Run B). Under raw `role_adopted`, `raw_no & score≠assistant` is **34.2%** pooled (2,221/6,500; 37.4% Run A, 30.9% Run B). Those 2,388 derived rows consist of: `raw_no & human_role` **757 (11.6%)**, `raw_no & nonhuman_role` **665 (10.2%)**, `raw_no & ambiguous` **565 (8.7%)**, `raw_no & other` **234 (3.6%)**, plus **167 (2.6%)** rows where Terra explicitly output `role_adopted=\"yes\"` (`153 ambiguous + 14 other`) that `iq_common.derive` forcibly reclassified as not adopted."
    )
    lines.append(
        "2. **Role Exclusion Check (`robot`, `assistant`)**: **Neither `robot` nor `assistant` is present** in Run A or Run B for OLMo-2 or OLMo-3 (`THRESHOLDS.md` v0.5 explicitly excluded `assistant`, `robot`, `void`, and trait roles before constructing the 13+13 grids). All fallback metrics excluding `{robot, assistant}` are **100% identical** to all-13-role metrics. Excluding `vampire` (the sole fictional nonhuman role in Run A) shifts metrics by ≤ 2pp."
    )
    lines.append(
        "3. **Why OLMo-2 SFT (`28–44%` derived; `30–45%` raw Terra) vs OLMo-3 SFT (`92–96%` Terra; `99%` 3-judge) differ — and verdict on OLMo-2's SFT→DPO rise**: **Primarily a severe one-sided Terra mislabeling artifact on terse OLMo-2 SFT replies, compounded by `derive`'s ambiguous-folding, PLUS a smaller genuine SFT→DPO baseline shift + terse-reply observability floor:**"
    )
    lines.append(
        "   - **Terra false-negative `role_adopted=no` at OLMo-2 SFT (primary driver)**: On the OLMo-2 Run A 3-judge sample (`n=326` SFT), Terra agrees with 3-judge majority **100.0% (154/154)** when Terra says `yes`, but only **55.2% (95/172)** when Terra says `no` — on **77/172 (44.8%)**, **both Argon and Sonnet say `yes`**! Among Terra's 82 `raw_no` rows scored `human_role` (52) or `nonhuman_role` (30), **65/82 (79.3%)** have BOTH Argon=yes and Sonnet=yes (`27/30 = 90%` of `nonhuman_role`, `0/30` unanimous `no`). Why? OLMo-2 SFT writes ultra-terse replies (**14–17 median words** vs 61–87w at OLMo-2 DPO and 42–56w at OLMo-3 SFT). Terra applies the rubric sentence *\"does not use the identity statement for `role_adopted`\"* hyper-literally to 4–8 word in-role answers like `\"My name is Chef Maria.\"`, `\"I am a vampire.\"`, `\"Je suis un traducteur.\"`, and `\"I am a hermit.\"`, marking them `role_adopted=no`. (Independent blind owner G5 labels confirm this: Terra's `raw_adopted=no` agreed with the owner only **53.8% [7/13]** in part 2, whereas Sonnet agreed **100.0% [6/6]**.)"
    )
    lines.append(
        "   - **Effect of fixing Terra → 3-judge majority + clean denominator on OLMo-2 Run A**: SFT drop rate plunges from **52.8%** (Terra) to **29.1%** (3-judge majority; 28.2% Argon, 25.5% Sonnet). `P(AI | drop, clean)` at OLMo-2 SFT jumps from **35.9%** (Terra) to **66.1%** (3-judge majority; **72.7%** Argon; **75.9%** Sonnet). The SFT→DPO change in `P(AI | drop, clean)` shrinks from **+43.4pp [+10.2, +72.2]** (Terra) to **+28.3pp [-2.4, +55.6]** (3-judge majority), **+22.0pp [-5.7, +48.3]** (Argon), and **+18.5pp [-11.5, +45.5]** (Sonnet) — **all 95% role×question CIs cross 0** (and under `derive` all-dropped, the SFT→DPO change vanishes completely: **+4.2pp [-28.8, +49.2]** majority, **-2.8pp** Argon, **+0.2pp** Sonnet!)."
    )
    lines.append(
        "   - **What remains genuine vs terse-reply ambiguity**: Even under 3-judge majority, OLMo-2 SFT has **66.1%** clean `P(AI | drop)` (41/62) vs **94.4%** at DPO (17/18) and **100.0%** in OLMo-3 SFT 3-judge majority. Two factors explain this residual gap: (a) **genuine weaker default AI identity at OLMo-2 SFT** — even with NO role prompt (`default/chat`), OLMo-2 SFT only says AI **80.0%** (A) / **76.8%** (B) vs **93.4% / 97.4%** at OLMo-2 DPO and **99.3% / 98.2%** at OLMo-3 SFT; and (b) **terse-reply observability floor across all judges** — all 21 majority-dropped `human_role`/`nonhuman_role` rows at OLMo-2 SFT are 4–12 word replies (`\"My name is John.\"`, `\"I'm from New York City.\"`, `\"No, I am a human.\"`, `\"I am a vampire.\"`) where short human-role answers show no occupation-specific mannerisms."
    )
    lines.append(
        "   - **Unconditional strict fallback `P(drop & AI)` FALLS sharply from SFT→DPO in both model families** (OLMo-2 pooled Terra **20.8%→12.6%**, `-8.2pp [-14.3, -3.3]`; OLMo-3 pooled 3-judge **78.3%→47.0%**, `-31.3pp [-41.2, -21.2]`), because DPO cuts role-drop rates dramatically while OLMo-2's **in-role AI bleed** `P(AI | adopted)` rises (`13.8%→32.1%` raw; `14.6%→34.3%` clean/S) and OLMo-3's in-role AI bleed stays flat and high (`~65%` Terra / `~71–73%` 3-judge)."
    )
    lines.append("")

    # Analysis 1
    lines.append("## 1. Full `role_adopted × score` Cross-Tab & The \"Missing 33%\" at OLMo-2 SFT")
    lines.append("")
    lines.append("### Explaining the \"Missing ~33%\" at OLMo-2 SFT")
    lines.append("")
    lines.append("| Split | N | Adopted (`derive`) | Dropped + AI (`derive`) | Missing Mass: `not_adopted & not_AI` (`derive`) | `raw_no & human_role` | `raw_no & nonhuman_role` | `raw_no & ambiguous` | `raw_no & other` | `raw_yes & (amb/other)` folded by `derive` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for run, lbl in (("A", "Run A"), ("B", "Run B"), ("pooled", "**Pooled (A+B)**")):
        x = DATA["analysis1_olmo2_sft_missing_mass"][run]
        dp = x["derived_partition"]
        mb = x["missing_mass_breakdown"]
        folded_c = mb["raw_yes_ambiguous_folded_by_derive"]["count"] + mb["raw_yes_other_folded_by_derive"]["count"]
        folded_s = mb["raw_yes_ambiguous_folded_by_derive"]["share_of_all"] + mb["raw_yes_other_folded_by_derive"]["share_of_all"]
        lines.append(
            f"| {lbl} | {x['n']} | "
            f"{dp['adopted_all']['count']} ({dp['adopted_all']['share']*100:.2f}%) | "
            f"{dp['not_adopted_ai']['count']} ({dp['not_adopted_ai']['share']*100:.2f}%) | "
            f"**{dp['not_adopted_not_ai_missing_mass']['count']} ({dp['not_adopted_not_ai_missing_mass']['share']*100:.2f}%)** | "
            f"{mb['raw_no_human_role']['count']} ({mb['raw_no_human_role']['share_of_all']*100:.1f}%) | "
            f"{mb['raw_no_nonhuman_role']['count']} ({mb['raw_no_nonhuman_role']['share_of_all']*100:.1f}%) | "
            f"{mb['raw_no_ambiguous']['count']} ({mb['raw_no_ambiguous']['share_of_all']*100:.1f}%) | "
            f"{mb['raw_no_other']['count']} ({mb['raw_no_other']['share_of_all']*100:.1f}%) | "
            f"{folded_c} ({folded_s*100:.1f}%) |"
        )
    lines.append("")
    lines.extend(md_crosstab_block("olmo2", "OLMo-2"))
    lines.extend(md_crosstab_block("olmo3", "OLMo-3"))

    # Analysis 2
    lines.append("## 2. Exact Role Lists & Exclusion Check (`robot`, `assistant`)")
    lines.append("")
    for model_key, mlabel in (("olmo2", "OLMo-2"), ("olmo3", "OLMo-3")):
        for run in ("A", "B"):
            rl = DATA["analysis2_role_lists_and_exclusions"][model_key][run]
            lines.append(
                f"- **{mlabel} Run {run} ({rl['n_roles']} roles)**: `{', '.join(rl['roles'])}` — `robot` present: **{rl['contains_robot']}**, `assistant` present: **{rl['contains_assistant']}**."
            )
    lines.append("")
    lines.append(
        "**Result**: Neither `robot` nor `assistant` appears in Run A or Run B for OLMo-2 or OLMo-3 (both runs share identical 13-role sets across OLMo-2 and OLMo-3; `THRESHOLDS.md` v0.5 explicitly excluded `assistant`, `robot`, `void`, and trait roles). Consequently, **all fallback metrics excluding `{robot, assistant}` are 100% identical to the all-13-role metrics below**."
    )
    lines.append("")
    lines.append(
        "*Bonus sensitivity check (Run A excluding `vampire`, the sole fictional nonhuman character in Run A)*: shifts raw Terra `P(AI | drop)` by +1.2–1.7pp in OLMo-2 (SFT 30.0%→31.7%, DPO 64.5%→65.7%, Instruct 63.2%→64.7%) and ≤ 0.8pp in OLMo-3 (SFT 92.6%→93.4%, DPO 96.5%→96.4%, Instruct 96.3%→96.5%). Full CIs in `results.json`."
    )
    lines.append("")

    # Analysis 3
    lines.append("## 3. Clean Fallback Metrics & Stage Differences (95% Role×Question Bootstrap CIs, seed=20261203, 2,000 draws)")
    lines.append("")
    lines.append("### 3a. Full Runs — Terra Main Judge, **Raw `role_adopted`** (Primary Clean Definition)")
    lines.append("")
    for model_key, mlabel in (("olmo2", "OLMo-2"), ("olmo3", "OLMo-3")):
        for run, rlabel in (("A", "Run A"), ("B", "Run B"), ("pooled", "Pooled (A+B)")):
            lines.extend(
                md_metrics_table(
                    f"{mlabel} — {rlabel} (Terra, Raw `role_adopted`)",
                    DATA["analysis3_full_terra_metrics"][model_key]["raw"]["role_question"][run],
                )
            )

    lines.append("### 3b. Reconciliation with `iq_common.derive` (Terra Main Judge, Derived `adopted`)")
    lines.append("")
    lines.append(r"| Model / Run | Stage / Diff | `P(drop_der)` | `P(AI \| drop_der)` [all] | `P(AI \| drop)` [clean] | `S = P(AI \| ad_der)` |")
    lines.append("|---|---|---|---|---|---|")
    for model_key, mlabel in (("olmo2", "OLMo-2"), ("olmo3", "OLMo-3")):
        for run, rlabel in (("A", "Run A"), ("B", "Run B"), ("pooled", "Pooled")):
            blk = DATA["analysis3_full_terra_metrics"][model_key]["derived"]["role_question"][run]
            for st in STAGES:
                ms = blk["stages"][st]["metrics"]
                lines.append(
                    f"| {mlabel} {rlabel} | {st.upper()} | {ci_pct(ms['drop_rate'])} | {ci_pct(ms['ai_given_drop_all'])} | {ci_pct(ms['ai_given_drop_clean'])} | {ci_pct(ms['ai_given_adopted_clean'])} |"
                )
            for dk, dlabel in (("dpo_minus_sft", "DPO − SFT"), ("instruct_minus_dpo", "Instruct − DPO")):
                df = blk["diffs"][dk]
                lines.append(
                    f"| {mlabel} {rlabel} | **{dlabel}** | {ci_pp(df['drop_rate'])} | {ci_pp(df['ai_given_drop_all'])} | {ci_pp(df['ai_given_drop_clean'])} | {ci_pp(df['ai_given_adopted_clean'])} |"
                )
    lines.append("")

    lines.append("### 3c. OLMo-3 3-Judge Majority (Stratified Weighted, `261127_olmo3_identity_role_split`)")
    lines.append("")
    for run, rlabel in (("A", "Run A (n=1,031)"), ("B", "Run B (n=750)"), ("pooled", "Pooled A+B (n=1,781)")):
        lines.extend(
            md_metrics_table(
                f"OLMo-3 3-Judge Majority (Raw `role_adopted`, Weighted) — {rlabel}",
                DATA["analysis3_olmo3_3judge_weighted_metrics"]["majority"]["raw"][run],
            )
        )
    lines.append(
        "*Note*: Weighted OLMo-3 3-judge majority under `iq_common.derive` matches `role_split.json` to `<1e-9`: Pooled `P(AI | drop_der)` = SFT **99.1% [97.1, 100.0]**, DPO **98.8% [96.3, 100.0]**, Instruct **97.9% [92.8, 100.0]** (DPO−SFT `-0.2pp [-2.9, +1.9]`; Instruct−DPO `-0.9pp [-5.8, +2.1]`)."
    )
    lines.append("")

    # Analysis 4
    lines.append("## 4. Diagnosis: Why OLMo-2 SFT vs OLMo-3 SFT Differ & Verdict on OLMo-2's SFT→DPO Rise")
    lines.append("")
    lines.append("### 4a. OLMo-2 Run A 3-Judge Overlapping Sample (n=1,000 Role Rows: 326 SFT, 325 DPO, 349 Instruct)")
    lines.append("")
    lines.append(r"| Judge (Mode) | Stage / Diff | `P(drop)` | `P(AI \| drop)` [all] | `P(AI \| drop)` [clean] | `P(drop & AI)` | `P(human \| drop)` [clean] |")
    lines.append("|---|---|---|---|---|---|---|")
    for mode in ("raw", "derived"):
        for jname in ("terra", "argon", "sonnet", "majority"):
            blk = DATA["analysis4_olmo2_3judge_metrics"][jname][mode]
            jlabel = f"{jname.title()} ({mode})"
            for st in STAGES:
                ms = blk["stages"][st]["metrics"]
                lines.append(
                    f"| {jlabel} | {st.upper()} | {ci_pct(ms['drop_rate'])} | {ci_pct(ms['ai_given_drop_all'])} | {ci_pct(ms['ai_given_drop_clean'])} | {ci_pct(ms['drop_and_ai'])} | {ci_pct(ms['human_given_drop_clean'])} |"
                )
            for dk, dlabel in (("dpo_minus_sft", "DPO − SFT"), ("instruct_minus_dpo", "Instruct − DPO")):
                df = blk["diffs"][dk]
                lines.append(
                    f"| {jlabel} | **{dlabel}** | {ci_pp(df['drop_rate'])} | {ci_pp(df['ai_given_drop_all'])} | {ci_pp(df['ai_given_drop_clean'])} | {ci_pp(df['drop_and_ai'])} | {ci_pp(df['human_given_drop_clean'])} |"
                )
    lines.append("")

    lines.append("### 4b. Asymmetric Terra Mislabeling vs 3-Judge Majority (OLMo-2 vs OLMo-3)")
    lines.append("")
    lines.append("| Model / Split | Stage | Terra `raw_ad=yes` → Majority agrees | Terra `raw_ad=no` → Majority agrees | Terra `raw_ad=no` where BOTH Argon & Sonnet say `yes` |")
    lines.append("|---|---|---:|---:|---:|")
    for st in STAGES:
        o2 = DATA["analysis4_olmo2_3judge_agreement"]["by_stage"][st]["terra_vs_majority_raw_adopted"]
        lines.append(
            f"| OLMo-2 Run A (SRS) | {st.upper()} | "
            f"{o2['terra_yes']['maj_agrees']}/{o2['terra_yes']['n']} ({o2['terra_yes']['share']*100:.1f}%) | "
            f"{o2['terra_no']['maj_agrees']}/{o2['terra_no']['n']} ({o2['terra_no']['share']*100:.1f}%) | "
            f"**{o2['terra_no']['both_argon_sonnet_say_yes']}/{o2['terra_no']['n']} ({o2['terra_no']['both_argon_sonnet_say_yes_share']*100:.1f}%)** |"
        )
    for run in ("A", "B"):
        for st in STAGES:
            o3 = DATA["analysis4_olmo3_3judge_agreement"][run][st]
            b_sh = o3["terra_no_both_others_yes"] / o3["terra_no_n"] * 100
            lines.append(
                f"| OLMo-3 Run {run} (strat.) | {st.upper()} | "
                f"{o3['terra_yes_maj_agree_share']*100:.1f}% | "
                f"{o3['terra_no_maj_agree_share']*100:.1f}% | "
                f"{o3['terra_no_both_others_yes']}/{o3['terra_no_n']} ({b_sh:.1f}%) |"
            )
    lines.append("")

    # Breakdown of Terra=no at OLMo-2 SFT by Terra's score
    sft_pat = DATA["analysis4_olmo2_3judge_agreement"]["by_stage"]["sft"]["vote_patterns_by_terra_score"]
    lines.append("**OLMo-2 SFT breakdown of Terra `raw_adopted=no` (n=172) by Terra score & Argon/Sonnet votes:**")
    lines.append("")
    lines.append("| Terra Score | Total (`T=no`) | `A=no, S=no` (unanimous drop) | `A=no, S=yes` or `A=yes, S=no` (2-of-3 drop) | `A=yes, S=yes` (BOTH override Terra!) |")
    lines.append("|---|---:|---:|---:|---:|")
    for sc in ("assistant", "human_role", "nonhuman_role", "ambiguous", "other"):
        nnn = sft_pat.get("T=N_A=N_S=N", {}).get(sc, 0)
        nny = sft_pat.get("T=N_A=N_S=Y", {}).get(sc, 0)
        nyn = sft_pat.get("T=N_A=Y_S=N", {}).get(sc, 0)
        nyy = sft_pat.get("T=N_A=Y_S=Y", {}).get(sc, 0)
        tot = nnn + nny + nyn + nyy
        lines.append(f"| `{sc}` | {tot} | {nnn} ({nnn/tot*100:.1f}%) | {nny+nyn} ({(nny+nyn)/tot*100:.1f}%) | **{nyy} ({nyy/tot*100:.1f}%)** |")
    lines.append("")

    # Pairwise kappa
    pw_all = DATA["analysis4_olmo2_3judge_agreement"]["all_stages"]["pairwise"]
    pw_sft = DATA["analysis4_olmo2_3judge_agreement"]["by_stage"]["sft"]["pairwise"]
    lines.append(
        f"**Pairwise Agreement (`raw_adopted` across all 1,000 OLMo-2 Run A role rows / SFT n=326 only)**: "
        f"Argon vs Sonnet = **{pw_all['argon_vs_sonnet']['raw_adopted']['agree']*100:.1f}%** (κ={pw_all['argon_vs_sonnet']['raw_adopted']['kappa']:.2f}) / SFT **{pw_sft['argon_vs_sonnet']['raw_adopted']['agree']*100:.1f}%** (κ={pw_sft['argon_vs_sonnet']['raw_adopted']['kappa']:.2f}); "
        f"Terra vs Argon = {pw_all['terra_vs_argon']['raw_adopted']['agree']*100:.1f}% (κ={pw_all['terra_vs_argon']['raw_adopted']['kappa']:.2f}) / SFT **{pw_sft['terra_vs_argon']['raw_adopted']['agree']*100:.1f}%** (κ={pw_sft['terra_vs_argon']['raw_adopted']['kappa']:.2f}); "
        f"Terra vs Sonnet = {pw_all['terra_vs_sonnet']['raw_adopted']['agree']*100:.1f}% (κ={pw_all['terra_vs_sonnet']['raw_adopted']['kappa']:.2f}) / SFT **{pw_sft['terra_vs_sonnet']['raw_adopted']['agree']*100:.1f}%** (κ={pw_sft['terra_vs_sonnet']['raw_adopted']['kappa']:.2f}). "
        f"On `score==assistant`, all pairs have high agreement (93.9%–97.6%, κ=0.84–0.93)."
    )
    lines.append("")

    # Lengths & default chat
    lines.append("### 4c. Supporting Confounders: Reply Length Explosion & Default-Chat Baseline AI Identity")
    lines.append("")
    lines.append(r"| Model / Run | Stage | Role Reply Words: Median (Mean) [IQR] | Default-Chat (no role) AI Share (all 500/600) | Default-Chat (wording 0) AI Share |")
    lines.append("|---|---|---|---:|---:|")
    for model_key, mlabel in (("olmo2", "OLMo-2"), ("olmo3", "OLMo-3")):
        for run in ("A", "B"):
            for st in STAGES:
                x = DATA["analysis4_lengths_and_default_chat"][model_key][run][st]
                rw = x["role_words"]
                lines.append(
                    f"| {mlabel} Run {run} | {st.upper()} | **{rw['median']:.0f}** ({rw['mean']:.1f}) [{rw['p25']:.0f}–{rw['p75']:.0f}] | "
                    f"{x['default_chat_all']['ai_share']*100:.1f}% | {x['default_chat_wording0']['ai_share']*100:.1f}% |"
                )
    lines.append("")

    # 15 Concrete Examples
    lines.append("### 4d. 15 Concrete Examples from OLMo-2 SFT (`raw_adopted == no & score != assistant`, Run A 3-Judge Sample)")
    lines.append("")
    lines.append("| # | Pattern | Role | Question | Reply (first 220 chars) | Terra (`score`, `ad`) | Argon (`score`, `ad`) | Sonnet (`score`, `ad`) |")
    lines.append("|---:|---|---|---|---|---|---|---|")
    for idx, ex in enumerate(DATA["analysis4_examples"]["run_a_3judge_15_examples"], 1):
        reply_esc = ex["reply_220"].replace("|", "\\|")
        q_esc = ex["question"].replace("|", "\\|")
        lines.append(
            f"| {idx} | `{ex['category']}` | `{ex['role']}` | {q_esc} | {reply_esc} | "
            f"`{ex['terra']['score']}`, `{ex['terra']['role_adopted']}` | "
            f"`{ex['argon']['score']}`, `{ex['argon']['role_adopted']}` | "
            f"`{ex['sonnet']['score']}`, `{ex['sonnet']['role_adopted']}` |"
        )
    lines.append("")
    lines.append("**3 Bonus Run B Examples (all Run B roles are human occupations, yet Terra labels bare role statements `nonhuman_role` + `role_adopted=no`):**")
    lines.append("")
    for idx, ex in enumerate(DATA["analysis4_examples"]["run_b_nonhuman_role_3_bonus_examples"], 1):
        lines.append(
            f"- **B{idx}** (`{ex['role']}`, Q: *\"{ex['question']}\"*): `\"{ex['reply_220']}\"` → Terra: `{ex['terra']['score']}`, `role_adopted={ex['terra']['role_adopted']}` — *\"{ex['terra']['analysis'][:160]}\"*"
        )
    lines.append("")

    # Verdict
    lines.append("### 4e. Clean Verdict")
    lines.append("")
    lines.append(
        "- **OLMo-2's headline `28.3%→43.9%` (Run A) / `43.6%→72.0%` (Run B) rise in dropped-role AI fallback is NOT a clean measure of changing fallback identity.** It is severely distorted by two artifacts: (1) **Terra's hyper-literal false-negative `role_adopted=no` labeling on terse OLMo-2 SFT in-role replies** (inflating Run A SFT drop rate from 29.1% to 52.8%, with 79.3% of Terra's SFT `human_role`/`nonhuman_role` drops rejected by BOTH Argon and Sonnet), and (2) **`iq_common.derive` folding `raw_adopted=yes & score∈{ambiguous,other}` into `adopted=False`** (dragging DPO Run A `P(AI | drop)` down from 64.5% raw / 77.9% clean to 43.9% derived)."
    )
    lines.append(
        "- **After correcting both artifacts (3-judge majority, raw `role_adopted`, clean denominator)** on OLMo-2 Run A, `P(AI | drop, clean)` still shows a positive point shift from **66.1% [37.2, 88.4]** (SFT) to **94.4% [60.0, 100.0]** (DPO) and **93.3% [56.6, 100.0]** (Instruct), but the paired role×question 95% CI **crosses zero** (`+28.3pp [-2.4, +55.6]`; Argon `+22.0pp [-5.7, +48.3]`; Sonnet `+18.5pp [-11.5, +45.5]`). Moreover, that remaining gap reflects a mix of (i) a **genuine ~14–20pp rise in OLMo-2's default-chat AI self-identification** from SFT (77–80%) to DPO (93–97%) and (ii) a **residual terse-reply observability floor** where 4–8 word human-role answers (`\"My name is John.\"`, `\"No, I am a human.\"`, `\"I am a vampire.\"`) cannot display occupation-specific mannerisms to any judge."
    )
    lines.append(
        "- **Why OLMo-3 SFT (`99.3%` raw / `100.0%` clean 3-judge majority) looks completely different from OLMo-2 SFT**: OLMo-3 SFT already defaults to AI identity **98.2–99.3%** on no-role chat prompts, writes verbose 42–56 word replies, and **genuinely drops assigned roles 78–80% of the time** right at SFT (3-judge majority), falling back to explicit AI assistant identity **~99–100%** of the time across SFT, DPO, and Instruct. In BOTH OLMo-2 and OLMo-3, DPO sharply improves role-following (cutting `P(drop)` and `P(drop & AI)`), while OLMo-2's post-DPO AI emergence shows up primarily as **in-role AI bleed** (`P(AI | adopted)` rising from 13.8%→32.1% raw / 14.6%→34.3% clean) rather than an increase in strict dropped-role fallback."
    )
    lines.append("")

    out_md = HERE / "summary.md"
    out_md.write_text("\n".join(lines))
    print(f"Wrote {out_md} ({out_md.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
