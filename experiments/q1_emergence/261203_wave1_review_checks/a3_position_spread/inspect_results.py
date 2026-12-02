import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "results.json").read_text())


def section_a3a():
    print("================ A3a: LAYER SWEEP + MEDIAN/IQR (VANISHING-TAIL TEST) ================")
    for m in ("olmo2", "olmo3"):
        md = data["models"][m]
        max_diff = max(c["diff"] for c in md["gate_r1"]["checks"])
        print(f"\n*** {m.upper()} (kept={md['n_kept_roles']}: {md['kept_roles']}) | Gate R1: {md['gate_r1']['n_checks']} checks, all_passed={md['gate_r1']['all_passed']}, max_diff={max_diff:.2e} ***")
        for sub in ("all_20", "in_kept"):
            sd = md["subsets"][sub]
            print(f"\n--- {m.upper()} [{sub}] Highlighted Layers (9, 17, 18, 19, 23, 27-31) ---")
            print(f"{'L':>2s} {'stage':>8s} | {'mean':>6s} {'med':>6s} {'m-md':>6s} {'IQR':>6s} {'p10':>6s} {'p90':>6s} {'skew':>6s} {'>.25':>6s} {'<0':>5s} | {'pc1%':>5s} {'pc2%':>5s} {'r17':>5s} {'r2_17':>5s} {'pc2_m':>6s}")
            for L in (9, 17, 18, 19, 23, 27, 28, 29, 30, 31):
                for st in ("sft", "dpo", "instruct"):
                    r = sd["a3a_layer_sweep"][st][L]
                    print(f"{L:2d} {st:>8s} | {r['mean']:6.3f} {r['median']:6.3f} {r['mean_minus_median']:+6.3f} {r['iqr']:6.3f} {r['p10']:6.3f} {r['p90']:6.3f} {r['skew']:+6.2f} {r['tail_frac_gt_025']:6.3f} {r['frac_lt_0']:5.3f} | {100*r['var_exp_pc1']:5.1f} {100*r['var_exp_pc2']:5.1f} {r['r_pc1_ref17']:5.3f} {r['r_pc2_ref17']:5.3f} {r['pc2_default_mean']:6.3f}")
            print(f"\n--- {m.upper()} [{sub}] Paired Bootstrap DPO - SFT (95% CI) ---")
            for L in ("9", "17", "23"):
                d = sd["a3a_paired_bootstrap"][L]["diffs"]["dpo_minus_sft"]
                parts = []
                for k in ("mean", "median", "iqr", "p10", "p90", "tail_frac_gt_025"):
                    x = d[k]
                    star = "*" if x["excludes_zero"] else " "
                    parts.append(f"{k}={x['point']:+.3f}[{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]{star}")
                print(f"  L{L:>2s}: " + "  ".join(parts))
            print(f"\n--- {m.upper()} [{sub}] Default Wording Breakdown at L17 (mean / med / tail>.25) ---")
            for st in ("sft", "dpo", "instruct"):
                wb = sd["a3a_wording_breakdown"][st]["17"]
                wstr = " | ".join(f"w{w}:{wb[w]['mean']:.3f}/{wb[w]['median']:.3f}/{wb[w]['tail_frac_gt_025']:.2f}" for w in sorted(wb))
                print(f"  {st:>8s}: {wstr}")


def section_a3b():
    print("\n================ A3b: ALL 33 LAYERS SWEEP & LAYER 18->19 CLIFF (PC1 SWAP TEST) ================")
    for m in ("olmo2", "olmo3"):
        md = data["models"][m]
        for sub in ("all_20", "in_kept"):
            sd = md["subsets"][sub]
            print(f"\n*** {m.upper()} [{sub}] ALL 33 LAYERS (Instruct & DPO & SFT) ***")
            for st in ("sft", "dpo", "instruct"):
                sw = sd["a3a_layer_sweep"][st]
                diag = sd["a3b_layer_diagnostics"][st]
                adj = {x["L_from"]: x for x in diag["adjacent"]}
                anc = {x["layer"]: x for x in diag["anchor_L17"]}
                print(f"\n--- {m.upper()} [{sub}] {st.upper()} (swaps={[(s['L_from'], s['L_to']) for s in diag['swap_transitions']]}) ---")
                print(f"{'L':>2s} | {'mean':>6s} {'med':>6s} {'pc1%':>5s} {'pc2%':>5s} {'r17':>5s} {'r2_17':>5s} {'pc2_m':>6s} | {'c11':>5s} {'c12':>5s} {'c21':>5s} {'c22':>5s} | {'c17_1':>5s} {'c17_2':>5s} | {'p17_1':>5s} {'p17_2':>5s} | {'pole0':>11s} {'pole1':>11s}")
                for L in range(33):
                    r = sw[L]
                    a = adj.get(L, {})
                    an = anc[L]
                    c11 = f"{a['abs_cos_pc1_pc1']:.3f}" if a else "  -  "
                    c12 = f"{a['abs_cos_pc1_pc2']:.3f}" if a else "  -  "
                    c21 = f"{a['abs_cos_pc2_pc1']:.3f}" if a else "  -  "
                    c22 = f"{a['abs_cos_pc2_pc2']:.3f}" if a else "  -  "
                    print(f"{L:2d} | {r['mean']:6.3f} {r['median']:6.3f} {100*r['var_exp_pc1']:5.1f} {100*r['var_exp_pc2']:5.1f} {r['r_pc1_ref17']:5.3f} {r['r_pc2_ref17']:5.3f} {r['pc2_default_mean']:6.3f} | {c11} {c12} {c21} {c22} | {an['abs_cos_pc1_17_pc1_L']:5.3f} {an['abs_cos_pc1_17_pc2_L']:5.3f} | {an['abs_corr_prof_17_pc1_L']:5.3f} {an['abs_corr_prof_17_pc2_L']:5.3f} | {r['pole_0_role']:>11s} {r['pole_1_role']:>11s}")


def section_a3c():
    print("\n================ A3c: ONE FIXED AXIS ACROSS STAGES (LAYERS 9, 17, 23) ================")
    for m in ("olmo2", "olmo3"):
        md = data["models"][m]
        for sub in ("all_20", "in_kept"):
            sd = md["subsets"][sub]["a3c_fixed_axis"]
            print(f"\n*** {m.upper()} [{sub}] ***")
            for L in ("9", "17", "23"):
                ld = sd["layers"][L]
                al = ld["cross_stage_alignment"]
                p, c = al["pc1"], al["contrast"]
                print(f"\n  Layer {L}:")
                print(f"    PC1 |cos|:      SFT-DPO={p['abs_cos_sft_dpo']:.4f} (r_prof={p['corr_prof_sft_dpo']:.4f}), DPO-Inst={p['abs_cos_dpo_inst']:.4f} (r_prof={p['corr_prof_dpo_inst']:.4f}), SFT-Inst={p['abs_cos_sft_inst']:.4f} (r_prof={p['corr_prof_sft_inst']:.4f})")
                print(f"    Contrast |cos|: SFT-DPO={c['abs_cos_sft_dpo']:.4f}, DPO-Inst={c['abs_cos_dpo_inst']:.4f}, SFT-Inst={c['abs_cos_sft_inst']:.4f}")
                print(f"    {'stage':>8s} | {'cos(PC1,Ctr)':>12s} {'||Ctr||/BRms':>12s} | {'FxPC1_st(m/md)':>15s} {'FxPC1_iCtr(m/md)':>17s} {'FxPC1_iRaw(m/md)':>17s} | {'FxCtr_st(m/md/z)':>18s} {'FxCtr_iCtr(m/md)':>17s} | {'OwnCtr_full(m/z)':>17s} {'OwnCtr_CV50(m/md/z)':>20s}")
                for st in ("sft", "dpo", "instruct"):
                    s = ld["stages"][st]
                    fp_st = s["fixed_instruct_pc1"]["stage_role_range"]
                    fp_ic = s["fixed_instruct_pc1"]["inst_fixed_range_centered"]
                    fp_ir = s["fixed_instruct_pc1"]["inst_fixed_range_raw"]
                    fc_st = s["fixed_instruct_contrast"]["stage_role_range"]
                    fc_ic = s["fixed_instruct_contrast"]["inst_fixed_range_centered"]
                    oc_f = s["stage_specific_contrast_full"]
                    oc_cv = s["stage_specific_contrast_cv50"]
                    print(
                        f"    {st:>8s} | {s['cos_stage_pc1_with_stage_contrast']:+12.4f} {s['contrast_l2_over_between_role_rms']:12.3f} | "
                        f"{fp_st['mean']:6.3f}/{fp_st['median']:6.3f}   {fp_ic['mean']:6.3f}/{fp_ic['median']:6.3f}     {fp_ir['mean']:6.3f}/{fp_ir['median']:6.3f}     | "
                        f"{fc_st['mean']:+6.3f}/{fc_st['median']:+6.3f}/{fc_st['z_role_sd_mean']:+4.2f} {fc_ic['mean']:+6.3f}/{fc_ic['median']:+6.3f}     | "
                        f"{oc_f['mean']:+6.3f}/{oc_f['z_role_sd_mean']:+5.2f}     {oc_cv['pos_mean']:+6.3f}/{oc_cv['pos_median']:+6.3f}/{oc_cv['z_role_sd_mean']:+5.2f}"
                    )


def section_a3d():
    print("\n================ A3d: POLE POSITIONS (LAYERS 9, 17, 23) ================")
    for m in ("olmo2", "olmo3"):
        md = data["models"][m]
        for sub in ("all_20", "in_kept"):
            sd = md["subsets"][sub]["a3d_pole_positions"]
            print(f"\n*** {m.upper()} [{sub}] ***")
            print(f"  {'L':>2s} {'stage':>8s} | {'def_m':>6s} {'def_md':>6s} {'asst':>6s} {'cons':>6s} {'todd':>6s} | {'pole0 (0.0)':>18s} | {'pole0_2nd':>18s} | {'pole1_2nd':>18s} | {'pole1 (1.0)':>18s}")
            for L in ("9", "17", "23"):
                for st in ("sft", "dpo", "instruct"):
                    h = sd[L][st]["highlights"]
                    cons = f"{h['consultant']:6.3f}" if h["consultant"] is not None else "   N/A"
                    asst = f"{h['assistant']:6.3f}" if h["assistant"] is not None else "   N/A"
                    todd = f"{h['toddler']:6.3f}" if h["toddler"] is not None else "   N/A"
                    p0 = f"{h['pole_0_end']['role']}({h['pole_0_end']['pos']:.3f})"
                    p02 = f"{h['pole_0_runner_up']['role']}({h['pole_0_runner_up']['pos']:.3f})"
                    p12 = f"{h['pole_1_runner_up']['role']}({h['pole_1_runner_up']['pos']:.3f})"
                    p1 = f"{h['pole_1_end']['role']}({h['pole_1_end']['pos']:.3f})"
                    print(f"  {L:>2s} {st:>8s} | {h['default_mean']:6.3f} {h['default_median']:6.3f} {asst} {cons} {todd} | {p0:>18s} | {p02:>18s} | {p12:>18s} | {p1:>18s}")


def section_a1():
    print("\n================ A1-GEOMETRY: CONTROL PERSONA CLUSTER SPREAD (LAYERS 9, 17, 23) ================")
    key_metrics = [
        ("l2_mean", "L2 mean (raw)"),
        ("l2_median", "L2 median (raw)"),
        ("l2_mean_over_overall_rms", "L2 mean / overall RMS"),
        ("l2_mean_over_between_rms", "L2 mean / between-role RMS"),
        ("l2_median_over_between_rms", "L2 median / between-role RMS"),
        ("l2_within_wording_rms_over_between_rms", "WW-RMS / between-role RMS"),
        ("pc1_sd_role_sd", "PC1 SD (role-SD units)"),
        ("pc1_iqr_role_sd", "PC1 IQR (role-SD units)"),
        ("pc1_sd_01", "PC1 SD (0..1 units)"),
        ("pc1_iqr_01", "PC1 IQR (0..1 units)"),
        ("fixed_pc1_sd_01_inst", "Fixed PC1 SD (Inst 0..1)"),
        ("fixed_pc1_iqr_01_inst", "Fixed PC1 IQR (Inst 0..1)"),
    ]
    for m in ("olmo2", "olmo3"):
        md = data["models"][m]
        for sub in ("all_20", "in_kept"):
            print(f"\n*** {m.upper()} [{sub}] SFT -> DPO TIGHTENING RANK OF 'default' (Rank 1 = tightens MOST) ***")
            for L in ("9", "17", "23"):
                gd = md["subsets"][sub]["a1_geometry"][L]
                norms = {st: gd["stages"][st]["normalizers"] for st in ("sft", "dpo", "instruct")}
                print(f"\n  Layer {L} normalizers (SFT -> DPO -> Inst): "
                      f"overall_rms={norms['sft']['overall_rms']:.2f}->{norms['dpo']['overall_rms']:.2f}->{norms['instruct']['overall_rms']:.2f}, "
                      f"between_rms={norms['sft']['between_role_rms']:.2f}->{norms['dpo']['between_role_rms']:.2f}->{norms['instruct']['between_role_rms']:.2f}, "
                      f"pc1_span={norms['sft']['stage_pc1_span']:.2f}->{norms['dpo']['stage_pc1_span']:.2f}->{norms['instruct']['stage_pc1_span']:.2f}, "
                      f"v12_spr_logratio={gd['stages']['sft']['v12_spread_log_ratio']:+.3f}->{gd['stages']['dpo']['v12_spread_log_ratio']:+.3f}->{gd['stages']['instruct']['v12_spread_log_ratio']:+.3f}")
                print(f"    {'metric':<32s} | {'def_SFT':>7s} {'def_DPO':>7s} {'def_rat':>7s} {'ctrl_med':>8s} {'[min,max]':>15s} | {'rank(rat)':>9s} {'rank(dif)':>9s} {'#ctrl<def':>9s}")
                rk = gd["rankings"]["sft_to_dpo"]
                for mk, label in key_metrics:
                    r = rk[mk]
                    n = r["n_personas"]
                    rng = f"[{r['control_ratio_min']:.3f},{r['control_ratio_max']:.3f}]"
                    print(f"    {label:<32s} | {r['default_val_a']:7.3f} {r['default_val_b']:7.3f} {r['default_ratio']:7.3f} {r['control_ratio_median']:8.3f} {rng:>15s} | {r['default_rank_by_ratio']:>3d}/{n:<5d} {r['default_rank_by_diff']:>3d}/{n:<5d} {r['n_controls_tighten_more_by_ratio']:>4d}/{n-1:<4d}")
                if L == "17":
                    print(f"\n    Layer 17 FULL PERSONA TABLE (sorted by L2_mean/between_rms SFT->DPO ratio):")
                    rows_l2 = rk["l2_mean_over_between_rms"]["sorted_by_ratio"]
                    pc1_map = {x["persona"]: x for x in rk["pc1_sd_01"]["sorted_by_ratio"]}
                    iqr_map = {x["persona"]: x for x in rk["pc1_iqr_01"]["sorted_by_ratio"]}
                    raw_map = {x["persona"]: x for x in rk["l2_mean"]["sorted_by_ratio"]}
                    print(f"    {'rk':>2s} {'persona':<12s} | {'n_sft':>5s} {'n_dpo':>5s} | {'L2raw_rat':>9s} | {'L2/BR_sft':>9s} {'L2/BR_dpo':>9s} {'L2/BR_rat':>9s} | {'PC1sd01_s':>9s} {'PC1sd01_d':>9s} {'PC1sd_rat':>9s} | {'PC1iqr_rat':>10s}")
                    for i, row in enumerate(rows_l2, 1):
                        p = row["persona"]
                        ns = gd["stages"]["sft"]["per_persona"][p]["n_rows"]
                        nd = gd["stages"]["dpo"]["per_persona"][p]["n_rows"]
                        rr = raw_map[p]
                        p1 = pc1_map[p]
                        pq = iqr_map[p]
                        mark = " <--" if p == "default" else ""
                        print(f"    {i:2d} {p:<12s} | {ns:5d} {nd:5d} | {rr['ratio']:9.3f} | {row['val_a']:9.3f} {row['val_b']:9.3f} {row['ratio']:9.3f} | {p1['val_a']:9.3f} {p1['val_b']:9.3f} {p1['ratio']:9.3f} | {pq['ratio']:10.3f}{mark}")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "a3a"): section_a3a()
    if which in ("all", "a3b"): section_a3b()
    if which in ("all", "a3c"): section_a3c()
    if which in ("all", "a3d"): section_a3d()
    if which in ("all", "a1"):  section_a1()
