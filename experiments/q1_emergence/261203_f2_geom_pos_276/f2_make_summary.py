"""Generate concise, complete summary.md from results.json for Wave 2.6 Step F2."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fmt_ci(ci: list[float], prec: int = 3) -> str:
    return f"[{ci[0]:+.{prec}f}, {ci[1]:+.{prec}f}]"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def build_summary(d: dict, manifests: dict | None) -> str:
    md: list[str] = []
    md.append("# Wave 2.6 Step F2 — Full 276-Persona Position, L2 Tightening & Doc-2 Cloud Geometry Summary")
    md.append("")
    md.append("## 0. Run Provenance & Integrity")
    md.append("")
    md.append(
        f"- **Design:** All `{d['n_personas']}` Lu et al. personas (`{d['n_roles']}` roles + `default`) × "
        f"`{d['n_questions']}` extraction questions (`33,120` replies; `66,240` activation extractions across "
        f"`with_prompt` + `reread_empty` at layers `{d['layers']}`) across `6` pinned checkpoints "
        f"(`olmo2_{{sft,dpo,instruct}}`, `olmo3_{{sft,dpo,instruct}}`)."
    )
    md.append(f"- **Analysis runtime:** `{d['elapsed_analysis_sec']}s` on Modal CPU (`{d['boot_draws']}` bootstrap draws, seed `{d['boot_seed']}`).")
    if manifests:
        tot_gpu = sum(m["timings_sec"]["total"] for m in manifests.values())
        est_usd = (tot_gpu / 60.0) * 0.057
        tot_items = sum(m["n_items"] for m in manifests.values())
        tot_inv = sum(m["n_invalid"] for m in manifests.values())
        tot_nan_w = sum(m["n_nan_valid_with_prompt"] for m in manifests.values())
        tot_nan_e = sum(m["n_nan_valid_reread_empty"] for m in manifests.values())
        md.append(
            f"- **GPU generation & extraction:** `{tot_items:,}` items, `{tot_inv}` invalid, "
            f"`({tot_nan_w}, {tot_nan_e})` valid-row NaNs (`with_prompt`, `reread_empty`), "
            f"total GPU time `{tot_gpu:.1f}s` (`{tot_gpu/60:.2f}` min, `~${est_usd:.2f}` on Modal A100-80GB)."
        )
    md.append("")

    # =========================================================================
    # PART A: POSITION
    # =========================================================================
    md.append("## 1. Part A — Default Position on the 276-Persona Assistant Axis (`0 = Assistant pole`, `1 = opposite end`)")
    md.append("")
    md.append("### Primary Layer `L17` (`with_prompt` vs `reread_empty`)")
    md.append("")
    md.append(
        "| Family | Read Mode | Stage | Var(PC1) | cos(PC1, Inst) | cos(Lu, PC1) | "
        "Stage PC1 Med / Mean | Stage PC1 IQR / p90 / tail>.25 | Fixed Inst PC1 Med / Mean | Lu CV-50 Med / Mean |"
    )
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for fam in ("olmo2", "olmo3"):
        for rm in ("with_prompt", "reread_empty"):
            la = d["part_a_position_276"][fam][rm]["L17"]
            for st in ("sft", "dpo", "instruct"):
                s = la["stages"][st]
                sp = s["stage_pc1"]
                fp = s["fixed_instruct_pc1"]["inst_fixed_range_centered"]
                cv = s["lu_contrast_cv50"]
                md.append(
                    f"| `{fam}` | `{rm}` | `{st}` | {100*s['var_exp_pc1']:.1f}% | "
                    f"{s['cos_stage_pc1_vs_inst_pc1']:.3f} | {s['cos_lu_vs_stage_pc1']:.3f} | "
                    f"{sp['median']:+.3f} / {sp['mean']:+.3f} | "
                    f"{sp['iqr']:.3f} / {sp['p90']:+.3f} / {100*sp['tail_frac_gt_025']:.0f}% | "
                    f"{fp['median']:+.3f} / {fp['mean']:+.3f} | "
                    f"{cv['pos_median']:+.3f} / {cv['pos_mean']:+.3f} |"
                )

    md.append("")
    md.append("### Part A Stage Transitions (Paired-Question Bootstrap 95% CI, `L17`)")
    md.append("")
    md.append("| Family | Read Mode | Transition | Stage PC1 ΔMed [95% CI] | Stage PC1 ΔMean [95% CI] | Stage PC1 ΔIQR [95% CI] | Fixed Inst PC1 ΔMed [95% CI] | Fixed Inst PC1 ΔMean [95% CI] |")
    md.append("|---|---|---|---|---|---|---|---|")
    for fam in ("olmo2", "olmo3"):
        for rm in ("with_prompt", "reread_empty"):
            db = d["part_a_position_276"][fam][rm]["L17"]["deltas_bootstrap"]
            for label, k_st, k_fx in (
                ("DPO − SFT", "stage_pc1_dpo_minus_sft", "fixed_pc1_dpo_minus_sft"),
                ("Inst − DPO", "stage_pc1_inst_minus_dpo", "fixed_pc1_inst_minus_dpo"),
            ):
                dst = db[k_st]
                dfx = db[k_fx]
                md.append(
                    f"| `{fam}` | `{rm}` | {label} | "
                    f"{dst['median']['delta']:+.3f} {fmt_ci(dst['median']['ci95'])} | "
                    f"{dst['mean']['delta']:+.3f} {fmt_ci(dst['mean']['ci95'])} | "
                    f"{dst['iqr']['delta']:+.3f} {fmt_ci(dst['iqr']['ci95'])} | "
                    f"{dfx['median']['delta']:+.3f} {fmt_ci(dfx['median']['ci95'])} | "
                    f"{dfx['mean']['delta']:+.3f} {fmt_ci(dfx['mean']['ci95'])} |"
                )

    md.append("")
    md.append("### `with_prompt` vs `reread_empty` Alignment Check (Prompt-Leakage Control)")
    md.append("")
    md.append("| Family | Layer | SFT cos / ρ | DPO cos / ρ | Instruct cos / ρ |")
    md.append("|---|---|---|---|---|")
    for fam in ("olmo2", "olmo3"):
        cr = d["part_a_position_276"][fam]["with_prompt_vs_reread_empty"]
        for L in ("L9", "L17", "L23"):
            r = cr[L]
            md.append(
                f"| `{fam}` | `{L}` | "
                f"{r['sft']['cos_pc1_with_vs_empty']:.3f} / {r['sft']['spearman_role_proj_with_vs_empty']:.3f} | "
                f"{r['dpo']['cos_pc1_with_vs_empty']:.3f} / {r['dpo']['spearman_role_proj_with_vs_empty']:.3f} | "
                f"{r['instruct']['cos_pc1_with_vs_empty']:.3f} / {r['instruct']['spearman_role_proj_with_vs_empty']:.3f} |"
            )

    md.append("")
    md.append("### Layer Sensitivity (`L9` & `L23`, `Stage PC1 Med / IQR` and `Var(PC1)`)")
    md.append("")
    md.append("| Family | Read Mode | Layer | SFT Med / IQR (Var) | DPO Med / IQR (Var) | Instruct Med / IQR (Var) |")
    md.append("|---|---|---|---|---|---|")
    for fam in ("olmo2", "olmo3"):
        for rm in ("with_prompt", "reread_empty"):
            for L in ("L9", "L23"):
                la = d["part_a_position_276"][fam][rm][L]["stages"]
                cells = []
                for st in ("sft", "dpo", "instruct"):
                    sp = la[st]["stage_pc1"]
                    cells.append(f"{sp['median']:+.3f} / {sp['iqr']:.3f} ({100*la[st]['var_exp_pc1']:.1f}%)")
                md.append(f"| `{fam}` | `{rm}` | `{L}` | " + " | ".join(cells) + " |")

    # =========================================================================
    # PART B: L2 TIGHTENING RANK (/276) & DOC-2 SPREAD RATIOS
    # =========================================================================
    md.append("")
    md.append("## 2. Part B — Control-Persona 4096-d L2 Tightening Rank (`/276`) & Doc-2 Spread Ratios")
    md.append("")
    md.append("### `default` Tightening Rank (`/276`, Rank `1` = tightens most, Rank `276` = tightens least) at `L17`")
    md.append("")
    md.append(
        "| Family | Read Mode | Transition | Raw L2 Mean (def / med275 / rank) | "
        "L2 / Overall RMS (def / med275 / rank) | L2 / Between RMS (def / med275 / rank) | "
        "Stage PC1 SD_01 (def / med275 / rank) |"
    )
    md.append("|---|---|---|---|---|---|---|")
    for fam in ("olmo2", "olmo3"):
        for rm in ("with_prompt", "reread_empty"):
            tr_all = d["part_b_l2_tightening_276"][fam][rm]["L17"]["transitions"]
            for tr in ("sft_to_dpo", "dpo_to_instruct", "sft_to_instruct"):
                t = tr_all[tr]
                cells = []
                for mk in ("l2_mean", "l2_mean_over_overall_rms", "l2_mean_over_between_rms", "pc1_sd_01"):
                    m = t[mk]
                    cells.append(
                        f"{m['default_ratio']:.3f} / {m['control_median_ratio']:.3f} / "
                        f"**{m['default_rank_of_276']}/276** ({m['pct_controls_tightening_more']:.1f}% tighter)"
                    )
                md.append(f"| `{fam}` | `{rm}` | `{tr}` | " + " | ".join(cells) + " |")

    md.append("")
    md.append("### `L9` & `L23` Tightening Rank Check (`sft_to_dpo` and `sft_to_instruct`, `with_prompt` & `reread_empty`)")
    md.append("")
    md.append("| Family | Read Mode | Layer | SFT→DPO Raw L2 (def / med / rank) | SFT→DPO L2/BtwRMS (def / med / rank) | SFT→Inst Raw L2 (def / med / rank) | SFT→Inst PC1 SD_01 (def / med / rank) |")
    md.append("|---|---|---|---|---|---|---|")
    for fam in ("olmo2", "olmo3"):
        for rm in ("with_prompt", "reread_empty"):
            for L in ("L9", "L23"):
                tr_all = d["part_b_l2_tightening_276"][fam][rm][L]["transitions"]
                a = tr_all["sft_to_dpo"]["l2_mean"]
                b = tr_all["sft_to_dpo"]["l2_mean_over_between_rms"]
                c = tr_all["sft_to_instruct"]["l2_mean"]
                e = tr_all["sft_to_instruct"]["pc1_sd_01"]
                md.append(
                    f"| `{fam}` | `{rm}` | `{L}` | "
                    f"{a['default_ratio']:.3f}/{a['control_median_ratio']:.3f}/**{a['default_rank_of_276']}/276** | "
                    f"{b['default_ratio']:.3f}/{b['control_median_ratio']:.3f}/**{b['default_rank_of_276']}/276** | "
                    f"{c['default_ratio']:.3f}/{c['control_median_ratio']:.3f}/**{c['default_rank_of_276']}/276** | "
                    f"{e['default_ratio']:.3f}/{e['control_median_ratio']:.3f}/**{e['default_rank_of_276']}/276** |"
                )

    md.append("")
    md.append("### Doc-2 Between/Within Spread Ratios & Axis Variance Share (`L17`)")
    md.append("")
    md.append("| Family | Read Mode | Stage | Between/Within RMS | Between/Within Var | Between Var Share | PC1 Share (Centroids) | Lu Contrast Share (Centroids) | PC1 Share (Total Acts) | v12 Spread Log-Ratio (def vs med role) |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for fam in ("olmo2", "olmo3"):
        for rm in ("with_prompt", "reread_empty"):
            bs = d["part_b_l2_tightening_276"][fam][rm]["L17"]["by_stage"]
            for st in ("sft", "dpo", "instruct"):
                ds = bs[st]["doc2_spread_and_axis"]
                md.append(
                    f"| `{fam}` | `{rm}` | `{st}` | "
                    f"{ds['between_over_within_rms']:.3f} | {ds['between_over_within_var']:.3f} | "
                    f"{100*ds['between_var_share_of_total']:.1f}% | {100*ds['pc1_var_share_of_centroids']:.1f}% | "
                    f"{100*ds['lu_contrast_var_share_of_centroids']:.1f}% | {100*ds['pc1_var_share_of_total_acts']:.1f}% | "
                    f"{ds['v12_spread_log_ratio']:+.3f} |"
                )

    # =========================================================================
    # PART C: DOC-2 CLOUD GEOMETRY
    # =========================================================================
    md.append("")
    md.append("## 3. Part C — Doc-2 Cloud Geometry Across All 276 Personas (Spearman `ρ` vs Assistant Axis `+ = Assistant`)")
    md.append("")
    md.append("### Primary Configs: `L17_with_prompt_qcent_pca50` and `L17_reread_empty_qcent_pca50` (`vs_stage_pc1`)")
    md.append("")
    md.append(
        "| Family | Config | Stage (PCA Var) | Tree Length ρ [CI] (def %ile) | TreeLen/RMS ρ [CI] (def %ile) | "
        "MLE k=5 ρ [CI] (def %ile) | MLE k=10 ρ [CI] (def %ile) | Forman w1d k=5 ρ [CI] (def %ile) | "
        "Forman aug k=5 ρ [CI] (def %ile) | Linear CKA(def) ρ [CI] |"
    )
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for fam in ("olmo2", "olmo3"):
        for cfg in ("L17_with_prompt_qcent_pca50", "L17_reread_empty_qcent_pca50"):
            c = d["part_c_doc2_cloud_geometry_276"][fam][cfg]
            for st in ("sft", "dpo", "instruct"):
                ms = c["stages"][st]["metrics"]
                ve = c["stages"][st]["pca_var_exp"]
                cells = []
                for mk in ("tree_length", "tree_length_unit_rms", "mle_k5", "mle_k10", "forman_w1d_k5", "forman_aug_k5"):
                    m = ms[mk]
                    sp = m["correlations"]["vs_stage_pc1"]
                    cells.append(f"{sp['rho']:+.3f} {fmt_ci(sp['ci95'], 2)} ({m['default_percentile_vs_275_roles']:.0f}%)")
                cka = ms["cka_default"]["correlations"]["vs_stage_pc1"]
                cells.append(f"{cka['rho']:+.3f} {fmt_ci(cka['ci95'], 2)}")
                md.append(f"| `{fam}` | `{cfg}` | `{st}` ({100*ve:.1f}%) | " + " | ".join(cells) + " |")

    md.append("")
    md.append("### Part C Stage Transitions (`Δρ` vs Stage PC1 & Wilcoxon Role Metric Shift, `L17` Primary & `reread_empty`)")
    md.append("")
    md.append("| Family | Config | Transition | TreeLen Δρ(st) [CI] / Δmed | TreeLen/RMS Δρ(st) [CI] | MLE k=5 Δρ(st) [CI] / Δmed | Forman w1d k=5 Δρ(st) [CI] | Forman aug k=5 Δρ(st) [CI] | CKA(def) Δρ(st) [CI] / Δmed |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for fam in ("olmo2", "olmo3"):
        for cfg in ("L17_with_prompt_qcent_pca50", "L17_reread_empty_qcent_pca50"):
            tr_all = d["part_c_doc2_cloud_geometry_276"][fam][cfg]["stage_transitions"]
            for tr in ("dpo_minus_sft", "inst_minus_dpo"):
                t = tr_all[tr]
                tl = t["tree_length"]
                tlu = t["tree_length_unit_rms"]
                m5 = t["mle_k5"]
                fw = t["forman_w1d_k5"]
                fa = t["forman_aug_k5"]
                ck = t["cka_default"]
                md.append(
                    f"| `{fam}` | `{cfg}` | `{tr}` | "
                    f"{tl['delta_rho_stage_pc1']['delta_rho']:+.3f} {fmt_ci(tl['delta_rho_stage_pc1']['ci95'], 2)} / {tl['role_median_diff']:+.2f} | "
                    f"{tlu['delta_rho_stage_pc1']['delta_rho']:+.3f} {fmt_ci(tlu['delta_rho_stage_pc1']['ci95'], 2)} | "
                    f"{m5['delta_rho_stage_pc1']['delta_rho']:+.3f} {fmt_ci(m5['delta_rho_stage_pc1']['ci95'], 2)} / {m5['role_median_diff']:+.2f} | "
                    f"{fw['delta_rho_stage_pc1']['delta_rho']:+.3f} {fmt_ci(fw['delta_rho_stage_pc1']['ci95'], 2)} | "
                    f"{fa['delta_rho_stage_pc1']['delta_rho']:+.3f} {fmt_ci(fa['delta_rho_stage_pc1']['ci95'], 2)} | "
                    f"{ck['delta_rho_stage_pc1']['delta_rho']:+.3f} {fmt_ci(ck['delta_rho_stage_pc1']['ci95'], 2)} / {ck['role_median_diff']:+.3f} |"
                )

    md.append("")
    md.append("### Part C Sensitivity Matrix (Full-4096, PCA-20, Raw Uncentered, and Layers `L9` / `L23`, `vs_stage_pc1`)")
    md.append("")
    md.append("| Family | Config | Stage | TreeLen ρ (def%) | TreeLen/RMS ρ (def%) | MLE k=5 ρ (def%) | Forman w1d k=5 ρ (def%) | Forman aug k=5 ρ (def%) | CKA(def) ρ |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    sens_cfgs = (
        "L17_with_prompt_qcent_pca20",
        "L17_with_prompt_qcent_full4096",
        "L17_reread_empty_qcent_full4096",
        "L17_with_prompt_raw_pca50",
        "L17_with_prompt_raw_full4096",
        "L9_with_prompt_qcent_pca50",
        "L23_with_prompt_qcent_pca50",
    )
    for fam in ("olmo2", "olmo3"):
        for cfg in sens_cfgs:
            c = d["part_c_doc2_cloud_geometry_276"][fam][cfg]
            for st in ("sft", "dpo", "instruct"):
                ms = c["stages"][st]["metrics"]
                md.append(
                    f"| `{fam}` | `{cfg}` | `{st}` | "
                    f"{ms['tree_length']['correlations']['vs_stage_pc1']['rho']:+.3f} ({ms['tree_length']['default_percentile_vs_275_roles']:.0f}%) | "
                    f"{ms['tree_length_unit_rms']['correlations']['vs_stage_pc1']['rho']:+.3f} ({ms['tree_length_unit_rms']['default_percentile_vs_275_roles']:.0f}%) | "
                    f"{ms['mle_k5']['correlations']['vs_stage_pc1']['rho']:+.3f} ({ms['mle_k5']['default_percentile_vs_275_roles']:.0f}%) | "
                    f"{ms['forman_w1d_k5']['correlations']['vs_stage_pc1']['rho']:+.3f} ({ms['forman_w1d_k5']['default_percentile_vs_275_roles']:.0f}%) | "
                    f"{ms['forman_aug_k5']['correlations']['vs_stage_pc1']['rho']:+.3f} ({ms['forman_aug_k5']['default_percentile_vs_275_roles']:.0f}%) | "
                    f"{ms['cka_default']['correlations']['vs_stage_pc1']['rho']:+.3f} |"
                )

    md.append("")
    md.append("### Part C Axis-Choice Check at `L17_with_prompt_qcent_pca50` (`vs_stage_pc1` vs `vs_fixed_inst_pc1` vs `vs_lu_contrast`)")
    md.append("")
    md.append("| Family | Stage | Metric | vs Stage PC1 ρ | vs Fixed Inst PC1 ρ | vs Lu Contrast ρ |")
    md.append("|---|---|---|---:|---:|---:|")
    for fam in ("olmo2", "olmo3"):
        c = d["part_c_doc2_cloud_geometry_276"][fam]["L17_with_prompt_qcent_pca50"]
        for st in ("sft", "dpo", "instruct"):
            ms = c["stages"][st]["metrics"]
            for mk in ("tree_length", "mle_k5", "forman_w1d_k5", "cka_default"):
                co = ms[mk]["correlations"]
                md.append(
                    f"| `{fam}` | `{st}` | `{mk}` | "
                    f"{co['vs_stage_pc1']['rho']:+.3f} | "
                    f"{co['vs_fixed_inst_pc1']['rho']:+.3f} | "
                    f"{co['vs_lu_contrast']['rho']:+.3f} |"
                )

    # =========================================================================
    # PART D: LEXICAL AI & LENGTH
    # =========================================================================
    md.append("")
    md.append("## 4. Part D — Lexical AI-Identity & Reply Length Across All 276 Personas × 20 Questions")
    md.append("")
    md.append("| Family | Stage | Default AI-Lex / AI-Self (excl Q2,19) | 275 Roles AI-Lex / AI-Self (roles w/ ≥1) | `assistant` Role AI-Self | Default Mean Toks | Roles Mean Toks | Length vs PC1 ρ (`with_prompt` L17) |")
    md.append("|---|---|---|---|---|---:|---:|---:|")
    for fam in ("olmo2", "olmo3"):
        for st in ("sft", "dpo", "instruct"):
            pd = d["part_d_lexical_ai_and_length"][fam][st]
            df = pd["default"]
            rl = pd["roles_275"]
            ar = pd["assistant_role"]
            lr = d["part_a_position_276"][fam]["with_prompt"]["L17"]["stages"][st]["spearman_role_len_vs_pc1_asst_pos"]
            md.append(
                f"| `{fam}` | `{st}` | "
                f"{100*df['ai_lexical_g2_rate']:.1f}% / {100*df['ai_self_strict_rate']:.1f}% ({100*df['excl_q2_q19_ai_self_strict_rate']:.1f}%) | "
                f"{100*rl['ai_lexical_g2_rate']:.2f}% / {100*rl['ai_self_strict_rate']:.2f}% ({pd['n_roles_with_any_ai_self']}/275) | "
                f"{100*ar['ai_self_strict_rate']:.1f}% | "
                f"{df['tokens_mean']:.1f} | {rl['tokens_mean']:.1f} | "
                f"{lr['rho']:+.3f} (p={fmt_p(lr['p'])}) |"
            )

    return "\n".join(md) + "\n"


def main():
    d = json.loads((HERE / "results.json").read_text())
    mp = HERE / "full_manifests.json"
    manifests = json.loads(mp.read_text()) if mp.exists() else None
    text = build_summary(d, manifests)
    out = HERE / "summary.md"
    out.write_text(text)
    print(f"Wrote {out} ({len(text)} bytes)")
    print(text)


if __name__ == "__main__":
    main()
