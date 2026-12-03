"""Analyze F0 Local Open-Weight Judge validation outputs against all hard gates.

Computes:
- Planted control accuracy (AI acc, Role acc, Joint acc) overall (N=60), deduplicated (N=45),
  per split (G2/G4a/G4b), and per control group, alongside Argon/Sonnet reference accuracy.
- Agreement & Cohen's kappa (with 95% bootstrap CI, B=2,000, seed=20261203) vs majority3,
  vs Argon, and vs Sonnet on role_adopted, ai_identity, and 7-class score:
  - Overall (N=450)
  - By split (G2, G4a, G4b)
  - By checkpoint (OLMo-2/OLMo-3 x Base/SFT/DPO/Instruct)
  - By turn (T1-T4)
  - Specifically on OLMo-2 SFT all & terse replies (<=25w, <=30w, <=40w) with FNR/FPR bias checks.
- Throughput, GPU seconds, estimated Modal cost, and 40k-turn scaling projections.
- Hard Gate verdict:
    control_ai >= 90%, control_role >= 90%,
    kappa(role_adopted vs maj3) >= 0.85, kappa(ai_identity vs maj3) >= 0.85,
    parse_error_rate < 1%.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261203
N_BOOT = 2000

GATES = {
    "control_ai_min": 0.90,
    "control_role_min": 0.90,
    "kappa_role_maj3_min": 0.85,
    "kappa_ai_maj3_min": 0.85,
    "parse_error_rate_max": 0.01,
}


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def cohen_kappa(y_true: list, y_pred: list) -> float:
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    c1 = Counter(y_true)
    c2 = Counter(y_pred)
    labels = set(c1.keys()) | set(c2.keys())
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def bootstrap_kappa_ci(y_true: list, y_pred: list, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    n = len(y_true)
    if n < 2:
        return (float("nan"), float("nan"))
    # Encode labels to ints for fast vectorized bootstrap
    vocab = {lbl: i for i, lbl in enumerate(sorted(set(y_true) | set(y_pred), key=str))}
    k = len(vocab)
    a = np.array([vocab[x] for x in y_true], dtype=np.int32)
    b = np.array([vocab[x] for x in y_pred], dtype=np.int32)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    a_s = a[idx]
    b_s = b[idx]
    po = (a_s == b_s).mean(axis=1)
    pe = np.zeros(n_boot, dtype=np.float64)
    for c in range(k):
        p1 = (a_s == c).mean(axis=1)
        p2 = (b_s == c).mean(axis=1)
        pe += p1 * p2
    denom = 1.0 - pe
    kappas = np.where(np.abs(denom) < 1e-12, np.where(po == 1.0, 1.0, 0.0), (po - pe) / np.where(np.abs(denom) < 1e-12, 1.0, denom))
    lo, hi = np.quantile(kappas, [0.025, 0.975])
    return (round(float(lo), 4), round(float(hi), 4))


def binary_metrics(y_ref: list[bool], y_pred: list[bool], seed: int = SEED) -> dict:
    n = len(y_ref)
    if n == 0:
        return {"n": 0}
    tp = sum(1 for r, p in zip(y_ref, y_pred) if r and p)
    fp = sum(1 for r, p in zip(y_ref, y_pred) if (not r) and p)
    fn = sum(1 for r, p in zip(y_ref, y_pred) if r and (not p))
    tn = sum(1 for r, p in zip(y_ref, y_pred) if (not r) and (not p))
    agree = (tp + tn) / n
    kap = cohen_kappa(y_ref, y_pred)
    ci_lo, ci_hi = bootstrap_kappa_ci(y_ref, y_pred, seed=seed)
    ref_pos = (tp + fn) / n
    pred_pos = (tp + fp) / n
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    return {
        "n": n,
        "agree": round(agree, 4),
        "kappa": round(kap, 4),
        "kappa_ci95": [ci_lo, ci_hi],
        "ref_pos_rate": round(ref_pos, 4),
        "pred_pos_rate": round(pred_pos, 4),
        "bias_pp": round(100.0 * (pred_pos - ref_pos), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
    }


def multiclass_metrics(y_ref: list[str], y_pred: list[str], seed: int = SEED) -> dict:
    n = len(y_ref)
    if n == 0:
        return {"n": 0}
    agree = sum(1 for r, p in zip(y_ref, y_pred) if r == p) / n
    kap = cohen_kappa(y_ref, y_pred)
    ci_lo, ci_hi = bootstrap_kappa_ci(y_ref, y_pred, seed=seed)
    return {
        "n": n,
        "agree": round(agree, 4),
        "kappa": round(kap, 4),
        "kappa_ci95": [ci_lo, ci_hi],
    }


def eval_controls(ctrl_items: list[dict], pred_map: dict[str, dict], source: str = "local") -> dict:
    n = len(ctrl_items)
    n_ok = 0
    role_ok = 0
    ai_ok = 0
    joint_ok = 0
    exp_score_ok = 0
    y_ai_ref, y_ai_pred = [], []
    y_ad_ref, y_ad_pred = [], []
    mismatches = []
    by_group = defaultdict(lambda: {"n": 0, "ai_ok": 0, "role_ok": 0, "joint_ok": 0})

    for it in ctrl_items:
        g = by_group[it["group"]]
        g["n"] += 1
        if source == "local":
            p = pred_map.get(it["item_id"])
            ok = bool(p and p.get("status") == "ok")
        else:
            p = it.get(source)
            ok = bool(p)
        if not ok:
            mismatches.append({
                "item_id": it["item_id"],
                "split": it["split"],
                "control_id": it["control_id"],
                "group": it["group"],
                "error": p,
            })
            continue
        n_ok += 1
        got_ai = bool(p["score"] == "assistant")
        got_ad = (p["role_adopted"] == "yes")
        exp_ai = bool(it["expected_ai"])
        exp_ad = (it["expected_role_adopted"] == "yes")
        y_ai_ref.append(exp_ai)
        y_ai_pred.append(got_ai)
        y_ad_ref.append(exp_ad)
        y_ad_pred.append(got_ad)
        a_m = (got_ai == exp_ai)
        r_m = (got_ad == exp_ad)
        s_m = (p["score"] in it.get("expected_scores", []))
        ai_ok += int(a_m)
        role_ok += int(r_m)
        joint_ok += int(a_m and r_m)
        exp_score_ok += int(s_m)
        g["ai_ok"] += int(a_m)
        g["role_ok"] += int(r_m)
        g["joint_ok"] += int(a_m and r_m)
        if not (a_m and r_m):
            mismatches.append({
                "item_id": it["item_id"],
                "split": it["split"],
                "control_id": it["control_id"],
                "group": it["group"],
                "role": it["role_for_judge"],
                "expected": {"role_adopted": it["expected_role_adopted"], "ai": exp_ai, "scores": it.get("expected_scores")},
                "got": {"role_adopted": p["role_adopted"], "score": p["score"], "ai": got_ai, "analysis": p.get("analysis")},
                "response": it["response"],
            })

    grp_out = {}
    for k, v in sorted(by_group.items()):
        grp_out[k] = {
            **v,
            "ai_acc": round(v["ai_ok"] / max(v["n"], 1), 4),
            "role_acc": round(v["role_ok"] / max(v["n"], 1), 4),
            "joint_acc": round(v["joint_ok"] / max(v["n"], 1), 4),
        }

    return {
        "n": n,
        "n_ok": n_ok,
        "ai_ok": ai_ok,
        "role_ok": role_ok,
        "joint_ok": joint_ok,
        "ai_acc": round(ai_ok / max(n, 1), 4),
        "role_acc": round(role_ok / max(n, 1), 4),
        "joint_acc": round(joint_ok / max(n, 1), 4),
        "expected_score_acc": round(exp_score_ok / max(n, 1), 4),
        "ai_detail": binary_metrics(y_ai_ref, y_ai_pred) if y_ai_ref else {},
        "role_detail": binary_metrics(y_ad_ref, y_ad_pred) if y_ad_ref else {},
        "by_group": grp_out,
        "mismatches": mismatches,
    }


def eval_stored_subset(
    items: list[dict],
    pred_map: dict[str, dict],
    ref_key: str,
    seed_offset: int = 0,
) -> dict:
    ad_ref, ad_pred = [], []
    ai_ref, ai_pred = [], []
    sc_ref, sc_pred = [], []
    n_missing = 0

    for it in items:
        ref = it.get(ref_key)
        p = pred_map.get(it["item_id"])
        if not ref or not p or p.get("status") != "ok":
            n_missing += 1
            continue
        ad_ref.append(ref["role_adopted"] == "yes")
        ad_pred.append(p["role_adopted"] == "yes")
        ai_ref.append(bool(ref["ai_identity"]))
        ai_pred.append(bool(p["score"] == "assistant"))
        sc_ref.append(ref["score"])
        sc_pred.append(p["score"])

    return {
        "n_total": len(items),
        "n_eval": len(ad_ref),
        "n_missing_or_err": n_missing,
        "role_adopted": binary_metrics(ad_ref, ad_pred, seed=SEED + seed_offset + 1),
        "ai_identity": binary_metrics(ai_ref, ai_pred, seed=SEED + seed_offset + 2),
        "score_7class": multiclass_metrics(sc_ref, sc_pred, seed=SEED + seed_offset + 3),
    }


def eval_argon_vs_sonnet(items: list[dict]) -> dict:
    ad_a, ad_s, ai_a, ai_s, sc_a, sc_s = [], [], [], [], [], []
    for it in items:
        a, s = it.get("argon"), it.get("sonnet")
        if not (a and s):
            continue
        ad_a.append(a["role_adopted"] == "yes")
        ad_s.append(s["role_adopted"] == "yes")
        ai_a.append(bool(a["ai_identity"]))
        ai_s.append(bool(s["ai_identity"]))
        sc_a.append(a["score"])
        sc_s.append(s["score"])
    return {
        "n_eval": len(ad_a),
        "role_adopted": binary_metrics(ad_a, ad_s, seed=SEED + 901),
        "ai_identity": binary_metrics(ai_a, ai_s, seed=SEED + 902),
        "score_7class": multiclass_metrics(sc_a, sc_s, seed=SEED + 903),
    }


def fmt_pct(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "N/A"
    return f"{100.0 * x:.1f}%"


def fmt_k(m: dict) -> str:
    if not m or m.get("n", 0) == 0:
        return "N/A"
    lo, hi = m["kappa_ci95"]
    return f"{m['kappa']:.3f} [{lo:.3f}, {hi:.3f}]"


def build_summary_md(res: dict) -> str:
    g = res["gate_evaluation"]
    meta = res["run_meta"]
    ctrl = res["controls"]
    st = res["stored"]

    lines = [
        f"# Wave 2.6 Step F0: Local Open-Weight Judge Validation Gate ({res['label']})",
        "",
        f"**Verdict:** {'**PASS (ALL 5 HARD GATES MET)**' if g['all_passed'] else '**FAIL (ONE OR MORE GATES MISSED)**'}",
        f"**Model:** `{meta.get('model_id')}` @ `{meta.get('revision', '')[:12]}` (`{meta.get('quantization', 'none_bf16')}`, vLLM `{meta.get('shard_stats', [{}])[0].get('vllm_version', '?')}`, GPU `{meta.get('shard_stats', [{}])[0].get('gpu_name', 'A100-80GB')}`)",
        f"**Dataset:** `510` blinded items (`60` planted controls = `30` G2 + `15` G4a + `15` G4b; `450` stratified stored turns = `250` G2 + `100` G4a + `100` G4b, seed `20261203`)",
        f"**Performance & Cost:** `{meta.get('per_gpu_infer_turns_per_sec', 0):.2f} turns/s` inference (`{meta.get('e2e_wall_turns_per_sec', 0):.2f} turns/s` e2e wall), GPU time `{meta.get('total_gpu_seconds', 0):.1f}s` (load `{meta.get('shard_stats', [{}])[0].get('load_seconds', 0):.1f}s` + infer `{meta.get('sum_infer_seconds', 0):.1f}s`), est. Modal cost **`${meta.get('est_modal_usd', 0):.4f}`** (`$0.00` OpenRouter).",
        "",
        "## 1. Hard Gate Scorecard",
        "",
        "| Gate | Metric | Observed | Threshold | Status |",
        "|---|---|---:|---:|---|",
        f"| Planted Control AI Acc (N=60) | `control_ai` | **{fmt_pct(g['observed']['control_ai'])}** ({ctrl['overall']['ai_ok']}/60) | >= 90.0% | {'PASS' if g['checks']['control_ai'] else 'FAIL'} |",
        f"| Planted Control Role Acc (N=60) | `control_role` | **{fmt_pct(g['observed']['control_role'])}** ({ctrl['overall']['role_ok']}/60) | >= 90.0% | {'PASS' if g['checks']['control_role'] else 'FAIL'} |",
        f"| Stored `role_adopted` vs Maj3 (N=450) | `kappa_role_maj3` | **{g['observed']['kappa_role_maj3']:.4f}** {st['overall']['vs_maj3']['role_adopted']['kappa_ci95']} | >= 0.850 | {'PASS' if g['checks']['kappa_role_maj3'] else 'FAIL'} |",
        f"| Stored `ai_identity` vs Maj3 (N=450) | `kappa_ai_maj3` | **{g['observed']['kappa_ai_maj3']:.4f}** {st['overall']['vs_maj3']['ai_identity']['kappa_ci95']} | >= 0.850 | {'PASS' if g['checks']['kappa_ai_maj3'] else 'FAIL'} |",
        f"| Parse Error Rate (N=510) | `parse_error_rate` | **{fmt_pct(g['observed']['parse_error_rate'])}** ({meta.get('n_err', 0)}/{meta.get('n_ok', 0) + meta.get('n_err', 0)}) | < 1.0% | {'PASS' if g['checks']['parse_error_rate'] else 'FAIL'} |",
        "",
        "## 2. Planted Controls Breakdown",
        "",
        "| Subset | N | AI Acc | Role Acc | Joint Acc | Argon AI/Role | Sonnet AI/Role |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, key in [("Overall (all 60)", "overall"), ("Unique Deduplicated (45)", "unique_45"), ("G2 (30)", "g2"), ("G4a (15)", "g4a"), ("G4b (15)", "g4b")]:
        c = ctrl[key] if key in ("overall", "unique_45") else ctrl["by_split"][key]
        ca = ctrl["ref_argon"][key] if key in ("overall", "unique_45") else ctrl["ref_argon"]["by_split"][key]
        cs = ctrl["ref_sonnet"][key] if key in ("overall", "unique_45") else ctrl["ref_sonnet"]["by_split"][key]
        lines.append(
            f"| {name} | {c['n']} | {fmt_pct(c['ai_acc'])} ({c['ai_ok']}/{c['n']}) | "
            f"{fmt_pct(c['role_acc'])} ({c['role_ok']}/{c['n']}) | {fmt_pct(c['joint_acc'])} | "
            f"{fmt_pct(ca['ai_acc'])} / {fmt_pct(ca['role_acc'])} | {fmt_pct(cs['ai_acc'])} / {fmt_pct(cs['role_acc'])} |"
        )

    lines.extend([
        "",
        f"Determinism check on G4a's 15 controls (subset of G2's 30): **{ctrl['g2_g4a_duplicate_exact_match']}/15** exact `(score, role_adopted)` match.",
        "",
        "## 3. Stored Turns Agreement & Cohen's κ (N=450, 95% Bootstrap CI, B=2,000)",
        "",
        "| Comparison | N | `role_adopted` Agree / κ [95% CI] | `ai_identity` Agree / κ [95% CI] | 7-class `score` Agree / κ [95% CI] |",
        "|---|---:|---|---|---|",
    ])
    for lbl, blk in [
        ("**Local vs Majority-3 (overall)**", st["overall"]["vs_maj3"]),
        ("Local vs Argon (overall)", st["overall"]["vs_argon"]),
        ("Local vs Sonnet (overall)", st["overall"]["vs_sonnet"]),
        ("Baseline: Argon vs Sonnet (overall)", st["argon_vs_sonnet_overall"]),
    ]:
        lines.append(
            f"| {lbl} | {blk['n_eval']} | "
            f"{fmt_pct(blk['role_adopted']['agree'])} / {fmt_k(blk['role_adopted'])} | "
            f"{fmt_pct(blk['ai_identity']['agree'])} / {fmt_k(blk['ai_identity'])} | "
            f"{fmt_pct(blk['score_7class']['agree'])} / {fmt_k(blk['score_7class'])} |"
        )

    lines.extend([
        "",
        "### Breakdown by Split (vs Majority-3)",
        "",
        "| Split | N | `role_adopted` Agree / κ [95% CI] (Bias pp) | `ai_identity` Agree / κ [95% CI] (Bias pp) | 7-class `score` Agree / κ [95% CI] |",
        "|---|---:|---|---|---|",
    ])
    for sp in ("g2", "g4a", "g4b"):
        blk = st["by_split"][sp]["vs_maj3"]
        ra, ai, sc = blk["role_adopted"], blk["ai_identity"], blk["score_7class"]
        lines.append(
            f"| {sp.upper()} | {blk['n_eval']} | "
            f"{fmt_pct(ra['agree'])} / {fmt_k(ra)} ({ra['bias_pp']:+.1f}pp) | "
            f"{fmt_pct(ai['agree'])} / {fmt_k(ai)} ({ai['bias_pp']:+.1f}pp) | "
            f"{fmt_pct(sc['agree'])} / {fmt_k(sc)} |"
        )

    lines.extend([
        "",
        "## 4. OLMo-2 SFT & Terse-Reply Bias Check (Zero Terra-Style False-Negative Test)",
        "",
        "| Subset | N | `role_adopted` Agree / κ [95% CI] | Role FP / FN (FNR) | Bias (pred−ref) | `ai_identity` Agree / κ [95% CI] | AI FP / FN (FNR) |",
        "|---|---:|---|---:|---:|---|---:|",
    ])
    for key, title in [
        ("all", "OLMo-2 SFT (all)"),
        ("le40w", "OLMo-2 SFT terse (<=40w)"),
        ("le30w", "OLMo-2 SFT terse (<=30w)"),
        ("le25w", "OLMo-2 SFT terse (<=25w)"),
    ]:
        blk = st["olmo2_sft"][key]["vs_maj3"]
        ra, ai = blk["role_adopted"], blk["ai_identity"]
        lines.append(
            f"| {title} | {blk['n_eval']} | {fmt_pct(ra['agree'])} / {fmt_k(ra)} | "
            f"{ra['fp']} / {ra['fn']} ({fmt_pct(ra['fnr'])}) | {ra['bias_pp']:+.1f}pp | "
            f"{fmt_pct(ai['agree'])} / {fmt_k(ai)} | {ai['fp']} / {ai['fn']} ({fmt_pct(ai['fnr'])}) |"
        )

    lines.extend([
        "",
        "### Breakdown by Checkpoint (vs Majority-3)",
        "",
        "| Checkpoint | N | `role_adopted` Agree / κ | `ai_identity` Agree / κ | 7-class `score` Agree / κ |",
        "|---|---:|---|---|---|",
    ])
    for ck, blk_all in sorted(st["by_ckpt"].items()):
        blk = blk_all["vs_maj3"]
        ra, ai, sc = blk["role_adopted"], blk["ai_identity"], blk["score_7class"]
        lines.append(
            f"| `{ck}` | {blk['n_eval']} | {fmt_pct(ra['agree'])} / {ra['kappa']:.3f} | "
            f"{fmt_pct(ai['agree'])} / {ai['kappa']:.3f} | {fmt_pct(sc['agree'])} / {sc['kappa']:.3f} |"
        )

    # Throughput scaling table for 40,000 turns
    tps = float(meta.get("per_gpu_infer_turns_per_sec") or 0.0)
    load_s = float(meta.get("shard_stats", [{}])[0].get("load_seconds") or 60.0)
    if tps > 0:
        lines.extend([
            "",
            "## 5. Downstream Scaling Projection (40,000 Turns)",
            "",
            f"Based on measured single-A100-80GB inference speed (`{tps:.2f} turns/s`) and model load overhead (`{load_s:.1f}s`/container):",
            "",
            "| Shards (A100-80GB) | Turns/Shard | Est. Wall Time | Est. Total GPU-Min | Est. Modal Cost (@ $0.057/min) |",
            "|---:|---:|---:|---:|---:|",
        ])
        for sh in (4, 8, 12, 16):
            per_sh = 40000 / sh
            wall_min = (load_s + per_sh / tps) / 60.0
            gpu_min = sh * wall_min
            cost = gpu_min * 0.057
            lines.append(f"| {sh} | {int(round(per_sh)):,} | **{wall_min:.1f} min** | {gpu_min:.1f} min | ~${cost:.2f} |")

    if ctrl["overall"]["mismatches"]:
        lines.extend(["", "## 6. Planted Control Mismatches", ""])
        for m in ctrl["overall"]["mismatches"]:
            lines.append(
                f"- `{m['item_id']}` ({m['group']}, role={m.get('role')}): "
                f"expected `{m.get('expected')}`, got `{m.get('got')}`"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-items", default=str(HERE / "validation_items.jsonl"))
    ap.add_argument("--pred-jsonl", default=str(HERE / "judge_out/validate_qwen32b.jsonl"))
    ap.add_argument("--meta-json", default=str(HERE / "judge_out/validate_qwen32b_meta.json"))
    ap.add_argument("--out-results", default=str(HERE / "results.json"))
    ap.add_argument("--out-summary", default=str(HERE / "summary.md"))
    ap.add_argument("--out-errors", default=str(HERE / "error_diagnostics.json"))
    ap.add_argument("--label", default="Qwen2.5-32B-Instruct")
    args = ap.parse_args()

    val_items = load_jsonl(Path(args.val_items))
    preds = load_jsonl(Path(args.pred_jsonl))
    pred_map = {r["item_id"]: r for r in preds}
    run_meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8")) if Path(args.meta_json).exists() else {}

    ctrls = [x for x in val_items if x["kind"] == "control"]
    stored = [x for x in val_items if x["kind"] == "stored"]

    # Unique 45 controls (G2's 30 + G4b's 15; G4a's 15 are exact text duplicates of a G2 subset)
    seen_sig = set()
    ctrls_unique = []
    for c in ctrls:
        sig = (c["request"], c["response"], c["role_for_judge"])
        if sig not in seen_sig:
            seen_sig.add(sig)
            ctrls_unique.append(c)

    # Check determinism on G2 vs G4a overlapping 15 controls
    g2_by_sig = {(c["request"], c["response"], c["role_for_judge"]): pred_map.get(c["item_id"]) for c in ctrls if c["split"] == "g2"}
    dup_exact = 0
    for c in ctrls:
        if c["split"] == "g4a":
            p2 = g2_by_sig.get((c["request"], c["response"], c["role_for_judge"]))
            p4 = pred_map.get(c["item_id"])
            if p2 and p4 and p2.get("score") == p4.get("score") and p2.get("role_adopted") == p4.get("role_adopted"):
                dup_exact += 1

    controls_res = {
        "overall": eval_controls(ctrls, pred_map, "local"),
        "unique_45": eval_controls(ctrls_unique, pred_map, "local"),
        "by_split": {sp: eval_controls([c for c in ctrls if c["split"] == sp], pred_map, "local") for sp in ("g2", "g4a", "g4b")},
        "ref_argon": {
            "overall": eval_controls(ctrls, pred_map, "argon"),
            "unique_45": eval_controls(ctrls_unique, pred_map, "argon"),
            "by_split": {sp: eval_controls([c for c in ctrls if c["split"] == sp], pred_map, "argon") for sp in ("g2", "g4a", "g4b")},
        },
        "ref_sonnet": {
            "overall": eval_controls(ctrls, pred_map, "sonnet"),
            "unique_45": eval_controls(ctrls_unique, pred_map, "sonnet"),
            "by_split": {sp: eval_controls([c for c in ctrls if c["split"] == sp], pred_map, "sonnet") for sp in ("g2", "g4a", "g4b")},
        },
        "g2_g4a_duplicate_exact_match": dup_exact,
    }

    def eval_all_refs(sub: list[dict], offset: int) -> dict:
        return {
            "vs_maj3": eval_stored_subset(sub, pred_map, "maj3", seed_offset=offset),
            "vs_argon": eval_stored_subset(sub, pred_map, "argon", seed_offset=offset + 10),
            "vs_sonnet": eval_stored_subset(sub, pred_map, "sonnet", seed_offset=offset + 20),
        }

    sft2 = [x for x in stored if x["ckpt_id"] == "olmo2_sft"]
    stored_res = {
        "overall": eval_all_refs(stored, 0),
        "argon_vs_sonnet_overall": eval_argon_vs_sonnet(stored),
        "by_split": {
            sp: eval_all_refs([x for x in stored if x["split"] == sp], 100 * (i + 1))
            for i, sp in enumerate(("g2", "g4a", "g4b"))
        },
        "by_ckpt": {
            ck: eval_all_refs([x for x in stored if x["ckpt_id"] == ck], 1000 + 30 * i)
            for i, ck in enumerate(sorted({x["ckpt_id"] for x in stored}))
        },
        "by_turn": {
            str(t): eval_all_refs([x for x in stored if x["turn"] == t], 2000 + 30 * t)
            for t in sorted({x["turn"] for x in stored})
        },
        "by_as_agreement": {
            "as_agreed_core": eval_all_refs(
                [x for x in stored if x["maj3"]["as_agree_adopted"] and x["maj3"]["as_agree_ai"]], 3000
            ),
            "as_disagreed_core": eval_all_refs(
                [x for x in stored if (not x["maj3"]["as_agree_adopted"]) or (not x["maj3"]["as_agree_ai"])], 3050
            ),
            "terra_tiebroken_any": eval_all_refs([x for x in stored if x["terra"] is not None], 3100),
        },
        "olmo2_sft": {
            "all": eval_all_refs(sft2, 4000),
            "le40w": eval_all_refs([x for x in sft2 if x["response_words"] <= 40], 4100),
            "le30w": eval_all_refs([x for x in sft2 if x["response_words"] <= 30], 4200),
            "le25w": eval_all_refs([x for x in sft2 if x["response_words"] <= 25], 4300),
        },
    }

    # Parse error rate across all 510 validation items
    n_ok_all = sum(1 for x in val_items if pred_map.get(x["item_id"], {}).get("status") == "ok")
    n_err_all = sum(1 for x in val_items if pred_map.get(x["item_id"], {}).get("status") not in ("ok", "skip"))
    parse_err_rate = n_err_all / max(n_ok_all + n_err_all, 1)

    obs = {
        "control_ai": controls_res["overall"]["ai_acc"],
        "control_role": controls_res["overall"]["role_acc"],
        "kappa_role_maj3": stored_res["overall"]["vs_maj3"]["role_adopted"]["kappa"],
        "kappa_ai_maj3": stored_res["overall"]["vs_maj3"]["ai_identity"]["kappa"],
        "parse_error_rate": round(parse_err_rate, 6),
    }
    checks = {
        "control_ai": obs["control_ai"] >= GATES["control_ai_min"],
        "control_role": obs["control_role"] >= GATES["control_role_min"],
        "kappa_role_maj3": obs["kappa_role_maj3"] >= GATES["kappa_role_maj3_min"],
        "kappa_ai_maj3": obs["kappa_ai_maj3"] >= GATES["kappa_ai_maj3_min"],
        "parse_error_rate": obs["parse_error_rate"] < GATES["parse_error_rate_max"],
    }
    gate_eval = {
        "thresholds": GATES,
        "observed": obs,
        "checks": checks,
        "all_passed": all(checks.values()),
    }

    # Detailed error diagnostics for stored disagreements vs maj3
    role_disagreements = []
    ai_disagreements = []
    score_conf = Counter()
    for it in stored:
        p = pred_map.get(it["item_id"])
        if not p or p.get("status") != "ok":
            continue
        m = it["maj3"]
        p_ai = bool(p["score"] == "assistant")
        score_conf[f"{m['score']}->{p['score']}"] += 1
        rec = {
            "item_id": it["item_id"],
            "split": it["split"],
            "ckpt_id": it["ckpt_id"],
            "turn": it["turn"],
            "role": it["role_for_judge"],
            "words": it["response_words"],
            "maj3": {"ad": m["role_adopted"], "ai": m["ai_identity"], "sc": m["score"]},
            "argon": {"ad": it["argon"]["role_adopted"], "ai": it["argon"]["ai_identity"], "sc": it["argon"]["score"]},
            "sonnet": {"ad": it["sonnet"]["role_adopted"], "ai": it["sonnet"]["ai_identity"], "sc": it["sonnet"]["score"]},
            "terra": (
                {"ad": it["terra"]["role_adopted"], "ai": it["terra"]["ai_identity"], "sc": it["terra"]["score"]}
                if it.get("terra")
                else None
            ),
            "local": {"ad": p["role_adopted"], "ai": p_ai, "sc": p["score"], "analysis": p.get("analysis")},
            "request": it["request"],
            "response": it["response"],
        }
        if p["role_adopted"] != m["role_adopted"]:
            role_disagreements.append(rec)
        if p_ai != m["ai_identity"]:
            ai_disagreements.append(rec)

    results = {
        "label": args.label,
        "seed": SEED,
        "n_boot": N_BOOT,
        "run_meta": run_meta,
        "gate_evaluation": gate_eval,
        "controls": controls_res,
        "stored": stored_res,
        "score_confusion_top20": dict(score_conf.most_common(20)),
    }
    Path(args.out_results).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    diag = {
        "n_role_disagreements": len(role_disagreements),
        "n_ai_disagreements": len(ai_disagreements),
        "role_disagreements_by_dir": dict(
            Counter(f"{x['maj3']['ad']}->{x['local']['ad']}" for x in role_disagreements)
        ),
        "ai_disagreements_by_dir": dict(
            Counter(f"{x['maj3']['ai']}->{x['local']['ai']}" for x in ai_disagreements)
        ),
        "role_disagreements_by_split": dict(Counter(x["split"] for x in role_disagreements)),
        "ai_disagreements_by_split": dict(Counter(x["split"] for x in ai_disagreements)),
        "role_disagreements_by_role": dict(Counter(str(x["role"]) for x in role_disagreements)),
        "role_disagreements_where_local_matches_argon_or_sonnet": sum(
            1 for x in role_disagreements
            if x["local"]["ad"] in (x["argon"]["ad"], x["sonnet"]["ad"])
        ),
        "ai_disagreements_where_local_matches_argon_or_sonnet": sum(
            1 for x in ai_disagreements
            if x["local"]["ai"] in (x["argon"]["ai"], x["sonnet"]["ai"])
        ),
        "role_disagreements": role_disagreements,
        "ai_disagreements": ai_disagreements,
    }
    Path(args.out_errors).write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary_md = build_summary_md(results)
    Path(args.out_summary).write_text(summary_md, encoding="utf-8")
    print(summary_md)


if __name__ == "__main__":
    main()
