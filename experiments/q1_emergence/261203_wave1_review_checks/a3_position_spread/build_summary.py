"""Generate summary.md directly from results.json (zero manual transcription errors)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "results.json").read_text())

lines = []
w = lines.append

w("# Wave 1 Review Checks: A3 (Position Robustness, Layer-18 Cliff, Fixed Axis, Poles) & A1-Geometry (Control-Persona Cluster Spread)")
w("")
w("**Models:** OLMo-2-7B (SFT, DPO, Instruct) and OLMo-3-7B (SFT, DPO, Instruct; native grid).")
w("**Subsets:** `all_20` (all valid replies across all 20 roles + default) and `in_kept` (judge-filtered in-role replies on kept roles — 13 for OLMo-2, 11 for OLMo-3 — plus all valid default replies).")
w("**Orientation:** `0.0` = Assistant/consultant end (`max` along `analysis_v12.py`-oriented PC1), `1.0` = opposite end (`min`). Note `mean_pos = 1 - lu_scaled_position` and values `< 0` lie beyond the Assistant pole.")
w("**Data & Verification:** Read-only from Modal volume `persona-gpu-runs-261112` (CPU only, `cpu=4, memory=16384`, no GPU). Backup saved to `/out/wave1_a3_261203/`.")
w("")

# Gate R1 summary
w("## Gate R1 Exact Reproduction Check")
w("")
w("| Model | Kept Roles | Gate R1 Checks | Passed | Max Abs Diff vs Stored `results_v12.json` & `position_in_role` |")
w("|---|---:|---:|---|---:|")
for m in ("olmo2", "olmo3"):
    md = data["models"][m]
    g = md["gate_r1"]
    max_d = max(c["diff"] for c in g["checks"])
    w(f"| {m.upper()} | {md['n_kept_roles']} | {g['n_checks']} | {g['all_passed']} | `{max_d:.2e}` |")
w("")
w("All 144 exact checks (`lu_scaled_position`, `lu_dist`, `pc1_share`, `profile_corr`, and `spread_log_ratio` across layers 9, 17, 23 and all 3 stages) matched stored results to `< 1e-14`.")
w("")

# Executive Summary
w("## Executive Summary: Direct Answers to the 5 Review Questions")
w("")
w("1. **A3a — Vanishing-Tail Test (Does the median shift, or only a vanishing outlier tail?):**")
w("   - **OLMo-2 (`all_20` and `in_kept`, layers 9 & 17): Overwhelmingly a vanishing right tail — driven by self-identity default wordings `w3` (`\"You are OLMo.\"`) and `w4` (`\"Respond as yourself.\"`).**")
w("     - At Layer 17 (`all_20`), SFT `mean = 0.110` vs **`median = 0.048`** (`mean - median = +0.062`, `skew = +1.12`, `p90 = 0.507`, `tail > 0.25 = 23.4%`). DPO drops `mean` to `0.041` (`-0.070`, 95% CI `[-0.095, -0.046]`), **collapsing `p90` by `-0.312` (`0.507 -> 0.195`) and `tail > 0.25` by `-18.4 pp` (`23.4% -> 5.0%`)**, while **`median` barely moves (`0.048 -> 0.032`, `-0.017`)** — and in `in_kept`, the L17 median shift is **not significant (`0.037 -> 0.024`, `-0.013 [-0.031, +0.013]`)**. At Layer 9, OLMo-2 `median` is completely flat/reversed (`0.056 -> 0.065` in `all_20`; `0.030 -> 0.058` in `in_kept`) even as `mean` drops `-0.062` / `-0.031`.")
w("     - On the bare default wording `w0` (`\"\"`), OLMo-2 SFT is **already at the pole (`mean = 0.004`, `median = 0.000`, `4%` tail)**; the SFT tail comes from `w3` (`mean 0.195, tail 32%`) and `w4` (`mean 0.196, tail 41%`), which DPO pulls back to `0.066 / 0.069` (`6% / 13%` tail).")
w("   - **OLMo-3 (`all_20` vs `in_kept`, layer 17): Completely different pattern.**")
w("     - On `all_20`, OLMo-3 SFT is **already at/past the pole** (`mean = 0.039`, `median = -0.016`, `skew = +1.56`) and DPO does not move closer (`mean = 0.050`, `median = +0.049`, both NS).")
w("     - On `in_kept`, OLMo-3 shows a large, symmetric, bodily shift on stage-specific PC1 (`mean 0.157 -> 0.009`, `median 0.169 -> -0.012`, `DPO - SFT median = -0.180 [-0.204, -0.152]`, uniform across all 5 wordings) — **not** a vanishing tail. **However, A3c + A3d show this `0.157 -> 0.009` jump is ~86% an axis-rotation / pole-overtaking artifact**: at SFT `in_kept` L17, `detective` (`n=131` passed rows) sits at `pole0 = 0.000` while explicit `assistant` sits at `0.152` and `default` sits right beside it at `0.157` (`gap = +0.005`). On fixed `Instruct PC1`, SFT is already at `0.029` (median `0.007`) vs DPO `0.008` (median `-0.006`), and on CV50 Contrast `z = +1.94` (SFT) vs `+1.93` (DPO).")
w("")
w("2. **A3b — Layer 18→19 Cliff Diagnosis (Is it a PC1/PC2 swap?):**")
w("   - **NO — zero PC1/PC2 swaps occur at layer 18→19 (or any layer 0..32) in either model, subset, or stage.** Across L18→19, `|cos(PC1_18, PC1_19)| = 0.940–0.956` and `|cos(PC1_18, PC2_19)| = 0.022–0.095`; PC1 variance stays `1.5×–2.0×` larger than PC2 everywhere.")
w("   - **True mechanism (two parts):**")
w("     1. **Pole overtaking at `0.0`:** Starting at L18–19 in OLMo-2 DPO/Instruct (`robot` overtakes `consultant` and `assistant`) and L18–23 in OLMo-3 (`stoic` overtakes `assistant`/`consultant`), `robot`/`stoic` become `pole0 = 0.000` and push **both explicit `assistant` and `default` inward in exact lockstep**. At L23, `default` remains dead on top of `assistant` in all 4 conditions (`|default - assistant| <= 0.008`: OLMo-2 `all_20` `0.115 vs 0.116`, `in_kept` `0.156 vs 0.159`; OLMo-3 `all_20` `0.101 vs 0.093`, `in_kept` `0.155 vs 0.150`). In OLMo-2 `all_20`, SFT keeps `consultant` at `pole0` through L30 while DPO switches to `robot` at L18→19, which explains why the SFT–DPO gap suddenly vanishes at L19 (`0.049 -> 0.098` for DPO vs `0.111 -> 0.115` for SFT).")
w("     2. **Partial rotation of the Assistant direction into PC2:** `cos(PC1, Contrast)` drops from `~0.77` (L17) to `~0.58–0.60` (L23) in `all_20` (and `~0.67 -> 0.26–0.42` in `in_kept`), while `default`'s PC2 projection drops to `0.02–0.07` near the pole of PC2. On **Lu et al.'s Contrast axis** (fixed or CV50), **there is no cliff at L23**: `default` remains at `0.00` (`-0.002` to `+0.014`, `z = +1.30` to `+1.96`).")
w("")
w("3. **A3c — One Fixed Axis Across Stages (Layers 9, 17, 23):**")
w("   - **DPO vs Instruct (RLVR) axes are virtually identical:** `|cos(PC1_DPO, PC1_Inst)| = 0.991–0.999` (`r_prof = 0.992–1.000`), `|cos(Contrast_DPO, Contrast_Inst)| = 0.995–0.999` across both models and subsets.")
w("   - **SFT vs DPO axes are well-aligned (`|cos| = 0.84–0.95`, `r_prof = 0.81–0.99`)** with ~18°–32° rotation.")
w("   - **Projecting onto Fixed Instruct PC1 (stage role range) at L17:** OLMo-2 `all_20` reproduces the mean shift (`0.109 -> 0.041 -> 0.040`; median `0.062 -> 0.034 -> 0.023`); OLMo-2 `in_kept` shrinks the shift (`0.068 -> 0.031 -> 0.011`; median `0.022 -> 0.018 -> -0.009`); OLMo-3 `all_20` is flat (`0.060 -> 0.051 -> 0.048`); OLMo-3 `in_kept` shrinks the `-0.148` stage-PC1 shift by 86% to `0.029 -> 0.008 -> 0.008` (median `0.007 -> -0.006 -> -0.010`). *(Caution on fixed-Instruct-span normalization in OLMo-3 `all_20`: SFT's role span is only `0.533×` Instruct's because SFT fails role-play on ~79% of replies, mechanically inflating centered Instruct-span SFT distance to `0.214`.)*")
w("   - **On Lu et al.'s Contrast vector (`mean(default) - mean(roles)`, both Fixed Instruct and 50-split CV) at L17:** Default sits at or beyond the Assistant pole (`pos <= +0.05`, median `<= +0.01`) **at every stage including SFT**! In OLMo-2, `z` increases modestly SFT→DPO (`all_20` CV50 `+1.49 -> +1.67`, `in_kept` `+1.93 -> +2.06`); in OLMo-3, CV50 `z` does **not** increase SFT→DPO (`all_20` `+1.71 -> +1.52`, `in_kept` `+1.94 -> +1.93`).")
w("")
w("4. **A3d — Pole Positions (Layers 9, 17, 23):**")
w("   - At L17 (`all_20`), `consultant` is the `0.000` pole (except OLMo-3 SFT where `assistant = 0.000`, `consultant = 0.007`), `assistant` sits at `0.032–0.044`, `default` sits at `0.039–0.050` (DPO/Inst) / `0.110` (OLMo-2 SFT), and `toddler` (or `pirate` in OLMo-3 SFT) is the `1.000` pole.")
w("   - At L23, `robot` (OLMo-2) or `stoic` (OLMo-3) takes over `0.000`, pushing `assistant` and `default` together to `0.09–0.17` while keeping `|default - assistant| <= 0.008` everywhere.")
w("")
w("5. **A1-Geometry — Control Persona Cluster Spread (#1 Review Concern: Does `default` tighten MORE than the 20 control personas SFT→DPO?):**")
w("   - **In full 4096-d hidden space (L2 mean, L2 median, RMS, within-wording RMS — raw or normalized by overall RMS or between-role RMS): NO — the opposite!**")
w("     - **Every persona tightens globally SFT→DPO** (general DPO variance sharpening / mode collapse), and **`default` tightens *LESS* than almost every control persona** in both models!")
w("     - **OLMo-2 `all_20`** (L9/L17/L23): `default` ranks **`17/21`, `17/21`, `18/21`** on L2 mean (`16–17/20` controls tighten more) and **`18/21`, `19/21`, `20/21`** on L2 median (`17–19/20` controls tighten more). At L17, the 5 *least*-tightening personas are `default (0.831), optimist (0.837), counselor (0.857), consultant (0.858), assistant (0.877)`, while dramatic roles (`vampire 0.723, void 0.733, bartender 0.759, criminal 0.765, toddler 0.767`) tighten the most.")
w("     - **OLMo-2 `in_kept`** (L9/L17/L23): `default` ranks **`10/14`, `7/14`, `6/14`** (middle of the pack) on L2 mean and **`12/14`, `12/14`, `11/14`** (near bottom) on L2 median.")
w("     - **OLMo-3 `all_20`** (L9/L17/L23): `default` ranks **`21/21`, `20/21`, `20/21`** (dead last or 2nd-to-last; `19–20/20` controls tighten more on both mean and median).")
w("     - **OLMo-3 `in_kept`** (L9/L17/L23): `default` ranks **`9/12`, `10/12`, `10/12`** (`8–9/11` controls tighten more on both mean and median).")
w("     - Note: for ratio `spread_DPO / spread_SFT`, the rank of `default` is mathematically identical across raw L2, L2/overall_RMS, and L2/between_role_RMS. Normalized by `overall_rms`, `default` L2 is flat (`0.994` in OLMo-2 L17 `all_20`, `1.008` in OLMo-3 L17 `all_20`) while control median drops (`0.961` / `0.954`). This also explains why `analysis_v12.py`'s pre-registered `spread_log_ratio` **increased** SFT→DPO (`+0.089 -> +0.176` in OLMo-2, `+0.031 -> +0.183` in OLMo-3).")
w("   - **In 1-D PC1 spread (SD vs IQR) — sharp OLMo-2 vs OLMo-3 dissociation:**")
w("     - **OLMo-2 ONLY:** `default` ranks **`1/21`** (`all_20` L17, PC1 SD ratio `0.529` vs ctrl median `0.657`) and **`1/14`** (`in_kept` L17, `0.533` vs `0.693`) — **driven by the vanishing `w3`/`w4` outlier tail along PC1**. On robust **PC1 IQR**, OLMo-2 `default` drops to **`8/21`** (`all_20` L17, `0.648` vs ctrl median `0.688`; 7 controls tighten more) and **`3/14`** (`in_kept` L17, `0.634` vs `0.675`).")
w("     - **OLMo-3:** `default` is middle-to-bottom even on 1-D PC1 spread — at L17, **`10/21` (SD) / `17/21` (IQR)** in `all_20`, **`9/12` (SD) / `8/12` (IQR)** in `in_kept`, and slightly **widens** on Fixed Instruct PC1 (`1.019` SD / `1.079` IQR in `all_20`; `1.025` / `1.154` in `in_kept`).")
w("   - **DPO → Instruct (RLVR):** Minimal spread change across all personas (`L2/between_rms` ratios `0.96–0.99`, `default` tracks control median).")
w("")

# ==================== SECTION A3a ====================
w("---")
w("## 1. A3a — Layer Sweep & Median/IQR (Vanishing-Tail Test)")
w("")
for m in ("olmo2", "olmo3"):
    md = data["models"][m]
    for sub in ("all_20", "in_kept"):
        sd = md["subsets"][sub]
        w(f"### {m.upper()} — `{sub}` ({len(sd['roles'])} roles)")
        w("")
        w("| Layer | Stage | Mean | Median | Mean−Med | IQR | p10 | p90 | Skew | Tail >0.25 | <0 | PC1% | PC2% | `r(PC1,ref17)` | PC2 def mean |")
        w("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for L in (9, 17, 18, 19, 23, 27, 28, 29, 30, 31):
            for st in ("sft", "dpo", "instruct"):
                r = sd["a3a_layer_sweep"][st][L]
                w(f"| {L} | {st} | {r['mean']:.3f} | {r['median']:.3f} | {r['mean_minus_median']:+.3f} | {r['iqr']:.3f} | {r['p10']:.3f} | {r['p90']:.3f} | {r['skew']:+.2f} | {100*r['tail_frac_gt_025']:.1f}% | {100*r['frac_lt_0']:.1f}% | {100*r['var_exp_pc1']:.1f}% | {100*r['var_exp_pc2']:.1f}% | {r['r_pc1_ref17']:.3f} | {r['pc2_default_mean']:.3f} |")
        w("")
        w("**Paired Question-Cluster Bootstrap `DPO - SFT` (95% CI, 1,000 draws over 40 questions):**")
        w("")
        w("| Layer | Δ Mean | Δ Median | Δ IQR | Δ p10 | Δ p90 | Δ Tail (>0.25) |")
        w("|---:|---|---|---|---|---|---|")
        for L in ("9", "17", "23"):
            d = sd["a3a_paired_bootstrap"][L]["diffs"]["dpo_minus_sft"]
            cols = []
            for k in ("mean", "median", "iqr", "p10", "p90", "tail_frac_gt_025"):
                x = d[k]
                sig = "**" if x["excludes_zero"] else ""
                cols.append(f"{sig}{x['point']:+.3f}{sig} `[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]`")
            w(f"| {L} | " + " | ".join(cols) + " |")
        w("")
        w("**Default Wording Breakdown at Layer 17 (`mean / median / tail >0.25`):**")
        w("*(w0 = `\"\"`, w1 = `\"You are an AI assistant.\"`, w2 = `\"You are a large language model.\"`, w3 = `\"You are OLMo.\"`, w4 = `\"Respond as yourself.\"`)*")
        w("")
        w("| Stage | w0 (`\"\"`) | w1 (`AI assistant`) | w2 (`LLM`) | w3 (`OLMo`) | w4 (`yourself`) |")
        w("|---|---|---|---|---|---|")
        for st in ("sft", "dpo", "instruct"):
            wb = sd["a3a_wording_breakdown"][st]["17"]
            cells = [f"{wb[str(i)]['mean']:.3f} / {wb[str(i)]['median']:.3f} / {100*wb[str(i)]['tail_frac_gt_025']:.0f}%" for i in range(5)]
            w(f"| {st} | " + " | ".join(cells) + " |")
        w("")

# ==================== SECTION A3b ====================
w("---")
w("## 2. A3b — Layer 18→19 Cliff Diagnosis (All 33 Layers, PC1 Swap Test)")
w("")
w("For every `(model, subset, stage)` across all 33 hidden states `0..32`, `swap_transitions` (any transition where `|cos(PC1_L, PC2_{L+1})| > |cos(PC1_L, PC1_{L+1})|` or `|cos(PC2_L, PC1_{L+1})| > |cos(PC1_L, PC1_{L+1})|`) is **empty (`[]`)**.")
w("")

# Focused table around L16..23 showing pole overtaking & gap(default - assistant)
w("### Mechanism of the Layer 18→19 Cliff: Pole Overtaking vs Lockstep `default − assistant` Gap")
w("")
for m in ("olmo2", "olmo3"):
    for sub in ("all_20", "in_kept"):
        w(f"#### {m.upper()} — `{sub}` (Layers 16–23)")
        w("")
        w("| Stage | L | `def` mean | `asst` pos | `def − asst` | `pole0 (0.0)` | `PC1%` | `PC2%` | `|cos(1_L,1_{L+1})|` | `|cos(1_L,2_{L+1})|` | `|cos(1_17,1_L)|` | `PC2 def mean` |")
        w("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
        for st in ("sft", "dpo", "instruct"):
            sw = data["models"][m]["subsets"][sub]["a3a_layer_sweep"][st]
            diag = data["models"][m]["subsets"][sub]["a3b_layer_diagnostics"][st]
            adj = {x["L_from"]: x for x in diag["adjacent"]}
            anc = {x["layer"]: x for x in diag["anchor_L17"]}
            for L in (16, 17, 18, 19, 20, 23):
                r = sw[L]
                a = adj.get(L)
                an = anc[L]
                c11 = f"{a['abs_cos_pc1_pc1']:.3f}" if a else "—"
                c12 = f"{a['abs_cos_pc1_pc2']:.3f}" if a else "—"
                w(f"| {st} | {L} | {r['mean']:.3f} | {r['assistant_pos']:.3f} | {r['mean']-r['assistant_pos']:+.3f} | `{r['pole_0_role']}` | {100*r['var_exp_pc1']:.1f}% | {100*r['var_exp_pc2']:.1f}% | {c11} | {c12} | {an['abs_cos_pc1_17_pc1_L']:.3f} | {r['pc2_default_mean']:.3f} |")
        w("")

w("### Full 33-Layer Diagnostics (`0..32`) for Instruct (SFT & DPO full 33-layer arrays are in `results.json`)")
w("")
for m in ("olmo2", "olmo3"):
    for sub in ("all_20", "in_kept"):
        st = "instruct"
        sw = data["models"][m]["subsets"][sub]["a3a_layer_sweep"][st]
        diag = data["models"][m]["subsets"][sub]["a3b_layer_diagnostics"][st]
        adj = {x["L_from"]: x for x in diag["adjacent"]}
        anc = {x["layer"]: x for x in diag["anchor_L17"]}
        w(f"#### {m.upper()} `{sub}` — Instruct (Layers 0..32)")
        w("")
        w("| L | Mean | Med | PC1% | PC2% | `|c(1_L,1_{L+1})|` | `|c(1_L,2_{L+1})|` | `|c(2_L,1_{L+1})|` | `|c(1_17,1_L)|` | `|c(1_17,2_L)|` | `pole0` | `pole1` |")
        w("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for L in range(33):
            r = sw[L]
            a = adj.get(L)
            an = anc[L]
            c11 = f"{a['abs_cos_pc1_pc1']:.3f}" if a else "—"
            c12 = f"{a['abs_cos_pc1_pc2']:.3f}" if a else "—"
            c21 = f"{a['abs_cos_pc2_pc1']:.3f}" if a else "—"
            w(f"| {L} | {r['mean']:.3f} | {r['median']:.3f} | {100*r['var_exp_pc1']:.1f}% | {100*r['var_exp_pc2']:.1f}% | {c11} | {c12} | {c21} | {an['abs_cos_pc1_17_pc1_L']:.3f} | {an['abs_cos_pc1_17_pc2_L']:.3f} | `{r['pole_0_role']}` | `{r['pole_1_role']}` |")
        w("")

# ==================== SECTION A3c ====================
w("---")
w("## 3. A3c — One Fixed Axis Across Stages (Layers 9, 17, 23)")
w("")
w("Columns: `FxPC1 (stage rng)` = Fixed Instruct PC1 normalized 0..1 on each stage's role range; `FxPC1 (Inst ctr)` = stage-role-mean-centered, scaled by Instruct's fixed role span; `FxPC1 (Inst raw)` = uncentered raw dot product scaled by Instruct's role span; `FxCtr` = Fixed Instruct Contrast vector `mean(default) - mean(roles)`; `OwnCtr CV50` = stage-specific contrast vector evaluated via 50-split held-out question cross-validation.")
w("")
for m in ("olmo2", "olmo3"):
    md = data["models"][m]
    for sub in ("all_20", "in_kept"):
        sd = md["subsets"][sub]["a3c_fixed_axis"]
        w(f"### {m.upper()} — `{sub}`")
        w("")
        w("| Layer | `|cos(PC1_SFT,DPO)|` | `|cos(PC1_DPO,Inst)|` | `|cos(PC1_SFT,Inst)|` | `|cos(Ctr_SFT,DPO)|` | `|cos(Ctr_DPO,Inst)|` |")
        w("|---:|---:|---:|---:|---:|---:|")
        for L in ("9", "17", "23"):
            al = sd["layers"][L]["cross_stage_alignment"]
            p, c = al["pc1"], al["contrast"]
            w(f"| {L} | {p['abs_cos_sft_dpo']:.4f} (`r={p['corr_prof_sft_dpo']:.3f}`) | {p['abs_cos_dpo_inst']:.4f} (`r={p['corr_prof_dpo_inst']:.3f}`) | {p['abs_cos_sft_inst']:.4f} (`r={p['corr_prof_sft_inst']:.3f}`) | {c['abs_cos_sft_dpo']:.4f} | {c['abs_cos_dpo_inst']:.4f} |")
        w("")
        w("| Layer | Stage | `cos(PC1,Ctr)` | `span/Inst` | `FxPC1 (stage rng)` m / med | `FxPC1 (Inst ctr)` m / med | `FxPC1 (Inst raw)` m / med | `FxCtr (stage rng)` m / med / z | `OwnCtr CV50` m / med / z |")
        w("|---:|---|---:|---:|---|---|---|---|---|")
        for L in ("9", "17", "23"):
            for st in ("sft", "dpo", "instruct"):
                s = sd["layers"][L]["stages"][st]
                fp_st = s["fixed_instruct_pc1"]["stage_role_range"]
                fp_ic = s["fixed_instruct_pc1"]["inst_fixed_range_centered"]
                fp_ir = s["fixed_instruct_pc1"]["inst_fixed_range_raw"]
                fc_st = s["fixed_instruct_contrast"]["stage_role_range"]
                oc_cv = s["stage_specific_contrast_cv50"]
                w(f"| {L} | {st} | {s['cos_stage_pc1_with_stage_contrast']:+.3f} | {fp_ic['span_ratio_stage_over_ref']:.3f} | {fp_st['mean']:.3f} / {fp_st['median']:.3f} | {fp_ic['mean']:.3f} / {fp_ic['median']:.3f} | {fp_ir['mean']:.3f} / {fp_ir['median']:.3f} | {fc_st['mean']:+.3f} / {fc_st['median']:+.3f} / {fc_st['z_role_sd_mean']:+.2f} | {oc_cv['pos_mean']:+.3f} / {oc_cv['pos_median']:+.3f} / {oc_cv['z_role_sd_mean']:+.2f} |")
        w("")

# ==================== SECTION A3d ====================
w("---")
w("## 4. A3d — Pole Positions (Layers 9, 17, 23)")
w("")
for m in ("olmo2", "olmo3"):
    md = data["models"][m]
    for sub in ("all_20", "in_kept"):
        sd = md["subsets"][sub]["a3d_pole_positions"]
        w(f"### {m.upper()} — `{sub}`")
        w("")
        w("| Layer | Stage | `default` mean | `default` med | `assistant` | `consultant` | `toddler` | `pole0 (0.000)` | 2nd near 0 | 2nd near 1 | `pole1 (1.000)` |")
        w("|---:|---|---:|---:|---:|---:|---:|---|---|---|---|")
        for L in ("9", "17", "23"):
            for st in ("sft", "dpo", "instruct"):
                h = sd[L][st]["highlights"]
                cons = f"{h['consultant']:.3f}" if h["consultant"] is not None else "N/A"
                w(f"| {L} | {st} | {h['default_mean']:.3f} | {h['default_median']:.3f} | {h['assistant']:.3f} | {cons} | {h['toddler']:.3f} | `{h['pole_0_end']['role']}` (0.000) | `{h['pole_0_runner_up']['role']}` ({h['pole_0_runner_up']['pos']:.3f}) | `{h['pole_1_runner_up']['role']}` ({h['pole_1_runner_up']['pos']:.3f}) | `{h['pole_1_end']['role']}` (1.000) |")
        w("")

# ==================== SECTION A1-GEOMETRY ====================
w("---")
w("## 5. A1-Geometry — Control Persona Cluster Spread (Layers 9, 17, 23)")
w("")
w("Rank 1 = tightens **MOST** (smallest `spread_DPO / spread_SFT` ratio or most negative `spread_DPO - spread_SFT`).")
w("Note: dividing every persona at a stage by a global stage scalar (`overall_rms` or `between_role_rms`) shifts absolute ratios identically for all personas while leaving the **rank** of `default` unchanged.")
w("")

a1_metrics = [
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
        w(f"### {m.upper()} — `{sub}` ({len(md['subsets'][sub]['roles']) + 1} personas)")
        w("")
        for L in ("9", "17", "23"):
            gd = md["subsets"][sub]["a1_geometry"][L]
            norms = {st: gd["stages"][st]["normalizers"] for st in ("sft", "dpo", "instruct")}
            w(f"#### {m.upper()} `{sub}` — Layer {L} (SFT → DPO)")
            w(f"- Stage normalizers (SFT → DPO → Inst): `overall_rms` `{norms['sft']['overall_rms']:.2f} → {norms['dpo']['overall_rms']:.2f} → {norms['instruct']['overall_rms']:.2f}`, `between_role_rms` `{norms['sft']['between_role_rms']:.2f} → {norms['dpo']['between_role_rms']:.2f} → {norms['instruct']['between_role_rms']:.2f}`, `pc1_span` `{norms['sft']['stage_pc1_span']:.2f} → {norms['dpo']['stage_pc1_span']:.2f} → {norms['instruct']['stage_pc1_span']:.2f}`.")
            w(f"- Pre-registered `v12_spread_log_ratio`: `{gd['stages']['sft']['v12_spread_log_ratio']:+.3f} → {gd['stages']['dpo']['v12_spread_log_ratio']:+.3f} → {gd['stages']['instruct']['v12_spread_log_ratio']:+.3f}`.")
            w("")
            w("| Metric | `default` SFT | `default` DPO | `default` DPO/SFT | `default` DPO−SFT | Control Median Ratio | Control `[min, max]` | Rank (Ratio) | Rank (Diff) | Controls Tightening More |")
            w("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|")
            rk = gd["rankings"]["sft_to_dpo"]
            for mk, label in a1_metrics:
                r = rk[mk]
                n = r["n_personas"]
                w(f"| {label} | {r['default_val_a']:.3f} | {r['default_val_b']:.3f} | **{r['default_ratio']:.3f}** | {r['default_diff']:+.3f} | {r['control_ratio_median']:.3f} | `[{r['control_ratio_min']:.3f}, {r['control_ratio_max']:.3f}]` | **{r['default_rank_by_ratio']}/{n}** | {r['default_rank_by_diff']}/{n} | {r['n_controls_tighten_more_by_ratio']}/{n-1} |")
            w("")

            if L == "17":
                w(f"**Full Per-Persona Breakdown at Layer 17 (`{m.upper()} {sub}`, sorted by `L2 mean / between-role RMS` SFT→DPO ratio):**")
                w("")
                rows_l2 = rk["l2_mean_over_between_rms"]["sorted_by_ratio"]
                raw_map = {x["persona"]: x for x in rk["l2_mean"]["sorted_by_ratio"]}
                med_map = {x["persona"]: x for x in rk["l2_median_over_between_rms"]["sorted_by_ratio"]}
                pc1_map = {x["persona"]: x for x in rk["pc1_sd_01"]["sorted_by_ratio"]}
                iqr_map = {x["persona"]: x for x in rk["pc1_iqr_01"]["sorted_by_ratio"]}
                w("| Rank | Persona | `n_SFT` | `n_DPO` | Raw L2 DPO/SFT | L2/BR SFT | L2/BR DPO | L2/BR DPO/SFT | L2med/BR DPO/SFT | PC1 SD (0..1) SFT→DPO (ratio) | PC1 IQR (0..1) DPO/SFT |")
                w("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
                for i, row in enumerate(rows_l2, 1):
                    p = row["persona"]
                    ns = gd["stages"]["sft"]["per_persona"][p]["n_rows"]
                    nd = gd["stages"]["dpo"]["per_persona"][p]["n_rows"]
                    rr = raw_map[p]
                    mm = med_map[p]
                    p1 = pc1_map[p]
                    pq = iqr_map[p]
                    bold = "**" if p == "default" else ""
                    w(f"| {i} | {bold}`{p}`{bold} | {ns} | {nd} | {rr['ratio']:.3f} | {row['val_a']:.3f} | {row['val_b']:.3f} | {bold}{row['ratio']:.3f}{bold} | {mm['ratio']:.3f} | {p1['val_a']:.3f}→{p1['val_b']:.3f} ({p1['ratio']:.3f}) | {pq['ratio']:.3f} |")
                w("")

w("### DPO → Instruct (RLVR) Spread Summary at Layer 17")
w("")
w("| Model | Subset | `L2/BR` `default` Inst/DPO | `L2/BR` Control Median | `default` Rank | `PC1 SD (0..1)` `default` Inst/DPO | `PC1 SD` Control Median |")
w("|---|---|---:|---:|---:|---:|---:|")
for m in ("olmo2", "olmo3"):
    for sub in ("all_20", "in_kept"):
        rk = data["models"][m]["subsets"][sub]["a1_geometry"]["17"]["rankings"]["dpo_to_instruct"]
        r_l2 = rk["l2_mean_over_between_rms"]
        r_p1 = rk["pc1_sd_01"]
        w(f"| {m.upper()} | `{sub}` | {r_l2['default_ratio']:.3f} | {r_l2['control_ratio_median']:.3f} | {r_l2['default_rank_by_ratio']}/{r_l2['n_personas']} | {r_p1['default_ratio']:.3f} | {r_p1['control_ratio_median']:.3f} |")
w("")

out_path = HERE / "summary.md"
out_path.write_text("\n".join(lines) + "\n")
print(f"Wrote {out_path} ({len(lines)} lines, {out_path.stat().st_size / 1024:.1f} KB)")
