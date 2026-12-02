#!/usr/bin/env python3
"""Task 2: Full Nov 14 G5 Owner Blind Label Agreement Audit (Terra, Sonnet, Argon; Pre- & Post-Unblinding)."""
import csv
import json
import pathlib
import numpy as np

REPO = pathlib.Path.home() / "persona-manifolds/manifold-persona"
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565"
G5 = WT / "experiments/q1_emergence/261113_identity_questions/runs/g5"
JUDGE_A = WT / "experiments/q1_emergence/261113_identity_questions/runs/judge/A"
ANALYSIS = WT / "experiments/q1_emergence/261113_identity_questions/runs/analysis"
OUT = REPO / "experiments/q1_emergence/261203_wave1_review_checks/a5_baseline_judge"


def metrics(y_owner, y_judge, seed=20261203, n_boot=5000):
    """Compute confusion matrix, accuracy, Cohen's kappa (+95% boot CI), precision/recall/F1 (owner=gold), and G5 judge-conditioned shares."""
    yo = np.asarray(y_owner, dtype=int)
    yj = np.asarray(y_judge, dtype=int)
    n = len(yo)
    assert n == len(yj) and n > 0
    tp = int(((yo == 1) & (yj == 1)).sum())
    tn = int(((yo == 0) & (yj == 0)).sum())
    fp = int(((yo == 0) & (yj == 1)).sum())  # judge says yes, owner says no
    fn = int(((yo == 1) & (yj == 0)).sum())  # judge says no, owner says yes
    acc = (tp + tn) / n
    po = acc
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else (1.0 if po == 1.0 else 0.0)
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    # G5 rule: P(owner == judge | judge == yes) and P(owner == judge | judge == no)
    j_yes_n = tp + fp
    j_no_n = tn + fn
    g5_yes = tp / j_yes_n if j_yes_n > 0 else None
    g5_no = tn / j_no_n if j_no_n > 0 else None
    g5_pass = bool(g5_yes is not None and g5_no is not None and g5_yes >= 0.8 and g5_no >= 0.8)

    # Bootstrap CI for kappa and accuracy
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    byo = yo[idx]
    byj = yj[idx]
    b_tp = ((byo == 1) & (byj == 1)).sum(axis=1)
    b_tn = ((byo == 0) & (byj == 0)).sum(axis=1)
    b_fp = ((byo == 0) & (byj == 1)).sum(axis=1)
    b_fn = ((byo == 1) & (byj == 0)).sum(axis=1)
    b_po = (b_tp + b_tn) / n
    b_pe = ((b_tp + b_fp) * (b_tp + b_fn) + (b_tn + b_fn) * (b_tn + b_fp)) / (n * n)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_k = np.where(np.abs(1.0 - b_pe) > 1e-12, (b_po - b_pe) / (1.0 - b_pe), np.where(b_po == 1.0, 1.0, 0.0))
    k_ci = [float(np.percentile(b_k, 2.5)), float(np.percentile(b_k, 97.5))]
    acc_ci = [float(np.percentile(b_po, 2.5)), float(np.percentile(b_po, 97.5))]

    return {
        "n": n,
        "tp_both_yes": tp,
        "tn_both_no": tn,
        "fp_judge_yes_owner_no": fp,
        "fn_judge_no_owner_yes": fn,
        "accuracy": float(acc),
        "accuracy_ci95_boot": acc_ci,
        "cohens_kappa": float(kappa),
        "kappa_ci95_boot": k_ci,
        "precision_owner_gold": float(prec) if prec is not None else None,
        "recall_owner_gold": float(rec) if rec is not None else None,
        "f1_owner_gold": float(f1) if f1 is not None else None,
        "g5_given_judge_yes": {"n": j_yes_n, "agree": tp, "share": float(g5_yes) if g5_yes is not None else None},
        "g5_given_judge_no": {"n": j_no_n, "agree": tn, "share": float(g5_no) if g5_no is not None else None},
        "g5_pass_ge_080": g5_pass,
    }


def load_jsonl_map(path):
    m = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            m[r["id"]] = r
    return m


def parse_judge_label(rec):
    sc = rec["score"]
    raw_ad = rec["role_adopted"]
    ai = (sc == "assistant")
    ad_own = (raw_ad == "yes")
    ad_as_read = (raw_ad == "yes") and (sc not in ("ambiguous", "other", "nonsensical"))
    return {"score": sc, "raw_role_adopted": raw_ad, "ai": ai, "adopted_as_read": ad_as_read, "adopted_own_field": ad_own}


# Load core files
key = json.loads((G5 / "key.json").read_text())
sheet_all = list(csv.DictReader((G5 / "sheet.csv").open()))
part1_rows = list(csv.DictReader((G5 / "sheet_owner_labels.csv").open()))
part2_rows = list(csv.DictReader((G5 / "sheet_owner_labels_part2.csv").open()))
post_unblind = json.loads((G5 / "owner_review_after_unblinding.json").read_text())
g5_p1_ref = json.loads((G5 / "g5_part1.json").read_text())
g5_p2_ref = json.loads((G5 / "g5.json").read_text())
sonnet_ref = json.loads((ANALYSIS / "g5_sonnet_comparison.json").read_text())

# Inspect row 7 and row 80 in sheet.csv and owner_labels_db*
sheet_by_n = {int(r["n"]): r for r in sheet_all}
db1_files = {p.stem: json.loads(p.read_text()) for p in (G5 / "owner_labels_db").glob("*.json")}
db2_files = {p.stem: json.loads(p.read_text()) for p in (G5 / "owner_labels_db_part2").glob("*.json")}
missing_audit = {}
for miss_n in [7, 80]:
    it = sheet_by_n[miss_n]
    iid = it["id"]
    missing_audit[f"row_{miss_n}"] = {
        "id": iid,
        "kind": key[iid]["kind"],
        "stage": key[iid]["stage"],
        "in_db_part1": db1_files.get(iid),
        "in_db_part2": db2_files.get(iid),
    }

# Load judges
terra_raw = load_jsonl_map(JUDGE_A / "openai__gpt-6.1-terra/labels.jsonl")
sonnet_g5_raw = load_jsonl_map(JUDGE_A / "anthropic__claude-sonnet-5.5_g5/labels.jsonl")
sonnet_1200_raw = load_jsonl_map(JUDGE_A / "anthropic__claude-sonnet-5.5/labels.jsonl")
argon_raw = load_jsonl_map(JUDGE_A / "google__gemini-4-argon/labels.jsonl")

# Verify Terra matches key.json 100%
for iid, kv in key.items():
    tj = parse_judge_label(terra_raw[iid])
    assert tj["ai"] == kv["judge_ai"], f"Terra AI mismatch on {iid}"
    if kv["kind"] == "role":
        assert tj["adopted_as_read"] == kv["judge_adopted"], f"Terra adopted mismatch on {iid}"

# Check Sonnet _g5 vs Sonnet 1200 overlap (45 items)
sonnet_overlap_ids = sorted(set(sonnet_g5_raw.keys()) & set(sonnet_1200_raw.keys()))
sonnet_self_consistency = {
    "n_overlap": len(sonnet_overlap_ids),
    "ai_exact_agree": sum(parse_judge_label(sonnet_g5_raw[i])["ai"] == parse_judge_label(sonnet_1200_raw[i])["ai"] for i in sonnet_overlap_ids),
    "adopted_as_read_exact_agree": sum(
        parse_judge_label(sonnet_g5_raw[i])["adopted_as_read"] == parse_judge_label(sonnet_1200_raw[i])["adopted_as_read"]
        for i in sonnet_overlap_ids if key[i]["kind"] == "role"
    ),
    "n_role_overlap": sum(key[i]["kind"] == "role" for i in sonnet_overlap_ids),
}

# Build unified row list (98 blind rows: 51 part 1 + 47 part 2)
def build_rows(csv_rows, part_num):
    out = []
    for r in csv_rows:
        iid = r["id"]
        n_idx = int(r["n"])
        kv = key[iid]
        ai_str = r["ai_identity"].strip().lower()
        ad_str = r["role_adopted"].strip().lower()
        assert ai_str in ("yes", "no")
        if kv["kind"] == "role":
            assert ad_str in ("yes", "no")
        out.append({
            "n": n_idx,
            "id": iid,
            "part": part_num,
            "kind": kv["kind"],
            "stage": kv["stage"],
            "role": r["role"],
            "owner_ai": ai_str == "yes",
            "owner_adopted_pre": (ad_str == "yes") if kv["kind"] == "role" else None,
            "terra": parse_judge_label(terra_raw[iid]),
            "sonnet": parse_judge_label(sonnet_g5_raw[iid]),
            "argon": parse_judge_label(argon_raw[iid]) if iid in argon_raw else None,
        })
    return out

rows_p1 = build_rows(part1_rows, 1)
rows_p2 = build_rows(part2_rows, 2)
rows_all = rows_p1 + rows_p2

# Verify all 14 Part-1 Terra adopted_as_read disagreements match owner_review_after_unblinding.json
p1_disagree = [r for r in rows_p1 if r["kind"] == "role" and r["owner_adopted_pre"] != r["terra"]["adopted_as_read"]]
p1_disagree_ns = sorted(r["n"] for r in p1_disagree)
review_accepts = set(post_unblind["outcome"]["accepts_judge"])
review_ambig = set(post_unblind["outcome"]["keeps_own_yes_rule_maps_ambiguous_to_no"])
review_standby = set(post_unblind["outcome"]["keeps_own_yes_judge_no"])
review_all = sorted(review_accepts | review_ambig | review_standby)
assert p1_disagree_ns == review_all, f"Disagree mismatch: {p1_disagree_ns} vs {review_all}"

# Assign post-unblinding owner_adopted:
# In Part 1, for rows in accepts_judge, owner adopts Terra's label; all other rows keep pre-unblinding owner label.
# Note: Part 2 was NEVER reviewed post-unblinding (owner kept Part 2 blind and then made owner_decision_use_judge.json).
for r in rows_all:
    if r["kind"] != "role":
        r["owner_adopted_post"] = None
    elif r["part"] == 1 and r["n"] in review_accepts:
        r["owner_adopted_post"] = r["terra"]["adopted_as_read"]
    else:
        r["owner_adopted_post"] = r["owner_adopted_pre"]

# Inspect Part 1 disagreements detail
disagree_detail = []
for r in p1_disagree:
    cat = (
        "accepts_judge" if r["n"] in review_accepts else
        "keeps_own_yes_ambiguous_mapped_to_no" if r["n"] in review_ambig else
        "keeps_own_yes_judge_no"
    )
    disagree_detail.append({
        "n": r["n"],
        "id": r["id"],
        "stage": r["stage"],
        "role": r["role"],
        "owner_pre": r["owner_adopted_pre"],
        "owner_post": r["owner_adopted_post"],
        "terra_score": r["terra"]["score"],
        "terra_own_field": r["terra"]["adopted_own_field"],
        "terra_as_read": r["terra"]["adopted_as_read"],
        "sonnet_as_read": r["sonnet"]["adopted_as_read"],
        "review_category": cat,
    })

def eval_subset(rows, judge_name, owner_ad_key="owner_adopted_pre"):
    sub = [r for r in rows if r[judge_name] is not None]
    if not sub:
        return None
    role_sub = [r for r in sub if r["kind"] == "role"]
    def_sub = [r for r in sub if r["kind"] == "default"]
    res = {
        "n_total": len(sub),
        "n_role": len(role_sub),
        "n_default": len(def_sub),
        "ai_all": metrics([r["owner_ai"] for r in sub], [r[judge_name]["ai"] for r in sub]),
        "ai_role_only": metrics([r["owner_ai"] for r in role_sub], [r[judge_name]["ai"] for r in role_sub]) if role_sub else None,
        "ai_default_only": metrics([r["owner_ai"] for r in def_sub], [r[judge_name]["ai"] for r in def_sub]) if def_sub else None,
        "adopted_as_read": metrics([r[owner_ad_key] for r in role_sub], [r[judge_name]["adopted_as_read"] for r in role_sub]) if role_sub else None,
        "adopted_own_field": metrics([r[owner_ad_key] for r in role_sub], [r[judge_name]["adopted_own_field"] for r in role_sub]) if role_sub else None,
    }
    return res

audit = {
    "sources": {
        "g5_part1": str((G5 / "g5_part1.json").relative_to(WT)),
        "g5_part2": str((G5 / "g5.json").relative_to(WT)),
        "sheet_owner_labels_part1": str((G5 / "sheet_owner_labels.csv").relative_to(WT)),
        "sheet_owner_labels_part2": str((G5 / "sheet_owner_labels_part2.csv").relative_to(WT)),
        "owner_review_after_unblinding": str((G5 / "owner_review_after_unblinding.json").relative_to(WT)),
        "g5_sonnet_comparison": str((ANALYSIS / "g5_sonnet_comparison.json").relative_to(WT)),
        "terra_labels": str((JUDGE_A / "openai__gpt-6.1-terra/labels.jsonl").relative_to(WT)),
        "sonnet_g5_labels": str((JUDGE_A / "anthropic__claude-sonnet-5.5_g5/labels.jsonl").relative_to(WT)),
        "argon_labels": str((JUDGE_A / "google__gemini-4-argon/labels.jsonl").relative_to(WT)),
    },
    "counts": {
        "planned_rows": 100,
        "blind_labeled_total": len(rows_all),
        "part1_n": len(rows_p1),
        "part1_role_n": sum(r["kind"] == "role" for r in rows_p1),
        "part1_default_n": sum(r["kind"] == "default" for r in rows_p1),
        "part2_n": len(rows_p2),
        "part2_role_n": sum(r["kind"] == "role" for r in rows_p2),
        "part2_default_n": sum(r["kind"] == "default" for r in rows_p2),
        "pooled_role_n": sum(r["kind"] == "role" for r in rows_all),
        "pooled_default_n": sum(r["kind"] == "default" for r in rows_all),
        "argon_overlap_in_blind_98": sum(r["argon"] is not None for r in rows_all),
        "argon_role_overlap_in_blind_98": sum(r["argon"] is not None and r["kind"] == "role" for r in rows_all),
    },
    "missing_rows_audit": missing_audit,
    "sonnet_g5_vs_1200_consistency": sonnet_self_consistency,
    "part1_disagreements_unblinding_audit": {
        "n_disagreements": len(disagree_detail),
        "accepts_judge_n": len(review_accepts),
        "keeps_own_yes_ambiguous_rule_n": len(review_ambig),
        "keeps_own_yes_judge_no_n": len(review_standby),
        "note": "Post-unblinding review applied ONLY to Part 1 (rows 1-52). Part 2 (rows 53-100) was labeled blind under the clarified rubric and never unblinded/revised; after Part 2 still failed G5 for Terra adopted (0.857 yes / 0.500 no), owner issued owner_decision_use_judge.json.",
        "rows": disagree_detail,
    },
    "comparisons": {},
    "inter_judge_on_blind98": {
        "terra_vs_sonnet": {
            "ai_all": metrics([r["terra"]["ai"] for r in rows_all], [r["sonnet"]["ai"] for r in rows_all]),
            "adopted_as_read": metrics(
                [r["terra"]["adopted_as_read"] for r in rows_all if r["kind"] == "role"],
                [r["sonnet"]["adopted_as_read"] for r in rows_all if r["kind"] == "role"],
            ),
            "adopted_own_field": metrics(
                [r["terra"]["adopted_own_field"] for r in rows_all if r["kind"] == "role"],
                [r["sonnet"]["adopted_own_field"] for r in rows_all if r["kind"] == "role"],
            ),
        },
        "terra_vs_argon_overlap": {
            "ai_all": metrics(
                [r["terra"]["ai"] for r in rows_all if r["argon"] is not None],
                [r["argon"]["ai"] for r in rows_all if r["argon"] is not None],
            ),
            "adopted_as_read": metrics(
                [r["terra"]["adopted_as_read"] for r in rows_all if r["argon"] is not None and r["kind"] == "role"],
                [r["argon"]["adopted_as_read"] for r in rows_all if r["argon"] is not None and r["kind"] == "role"],
            ),
        },
    },
}

for jn in ("terra", "sonnet", "argon"):
    audit["comparisons"][f"owner_vs_{jn}"] = {
        "part1_pre_unblinding": eval_subset(rows_p1, jn, "owner_adopted_pre"),
        "part1_post_unblinding": eval_subset(rows_p1, jn, "owner_adopted_post"),
        "part2_blind": eval_subset(rows_p2, jn, "owner_adopted_pre"),
        "pooled_pre_unblinding": eval_subset(rows_all, jn, "owner_adopted_pre"),
        "pooled_post_unblinding": eval_subset(rows_all, jn, "owner_adopted_post"),
    }

# Verify exact reproduction against g5_part1.json, g5.json, and g5_sonnet_comparison.json
t_p1 = audit["comparisons"]["owner_vs_terra"]["part1_pre_unblinding"]
assert t_p1["ai_all"]["g5_given_judge_yes"]["agree"] == g5_p1_ref["fields"]["ai"]["yes"]["agree"]
assert t_p1["ai_all"]["g5_given_judge_no"]["agree"] == g5_p1_ref["fields"]["ai"]["no"]["agree"]
assert t_p1["adopted_as_read"]["g5_given_judge_yes"]["agree"] == g5_p1_ref["fields"]["adopted"]["yes"]["agree"]
assert t_p1["adopted_as_read"]["g5_given_judge_no"]["agree"] == g5_p1_ref["fields"]["adopted"]["no"]["agree"]

t_p2 = audit["comparisons"]["owner_vs_terra"]["part2_blind"]
assert t_p2["ai_all"]["g5_given_judge_yes"]["agree"] == g5_p2_ref["fields"]["ai"]["yes"]["agree"]
assert t_p2["ai_all"]["g5_given_judge_no"]["agree"] == g5_p2_ref["fields"]["ai"]["no"]["agree"]
assert t_p2["adopted_as_read"]["g5_given_judge_yes"]["agree"] == g5_p2_ref["fields"]["adopted"]["yes"]["agree"]
assert t_p2["adopted_as_read"]["g5_given_judge_no"]["agree"] == g5_p2_ref["fields"]["adopted"]["no"]["agree"]
assert t_p2["adopted_own_field"]["g5_given_judge_yes"]["agree"] == g5_p2_ref["report_only_adopted_vs_judge_own_field"]["yes"]["agree"]
assert t_p2["adopted_own_field"]["g5_given_judge_no"]["agree"] == g5_p2_ref["report_only_adopted_vs_judge_own_field"]["no"]["agree"]

s_both = audit["comparisons"]["owner_vs_sonnet"]["pooled_pre_unblinding"]
assert s_both["ai_all"]["g5_given_judge_yes"]["agree"] == sonnet_ref["parts"]["both"]["sonnet"]["ai"]["yes"]["agree"]
assert s_both["adopted_as_read"]["g5_given_judge_yes"]["agree"] == sonnet_ref["parts"]["both"]["sonnet"]["adopted_as_read"]["yes"]["agree"]
assert s_both["adopted_own_field"]["g5_given_judge_no"]["agree"] == sonnet_ref["parts"]["both"]["sonnet"]["adopted_own_field"]["no"]["agree"]
audit["exact_reproduction_checks_passed"] = True

out_p = OUT / "task2_g5_owner_audit.json"
out_p.write_text(json.dumps(audit, indent=2))
print("ALL REPRODUCTION ASSERTS PASSED! Wrote", out_p)

# Print concise summary table
print("\n=== G5 OWNER AGREEMENT AUDIT SUMMARY ===")
for jn in ("terra", "sonnet", "argon"):
    print(f"\n--- Owner vs {jn.upper()} ---")
    for split in ("part1_pre_unblinding", "part1_post_unblinding", "part2_blind", "pooled_pre_unblinding", "pooled_post_unblinding"):
        blk = audit["comparisons"][f"owner_vs_{jn}"][split]
        if blk is None:
            continue
        ai = blk["ai_all"]
        ad = blk["adopted_as_read"]
        ad_own = blk["adopted_own_field"]
        print(f"  {split:23s} (n={blk['n_total']}, role={blk['n_role']}):")
        print(f"    AI (all):        acc={ai['accuracy']:.3f} k={ai['cohens_kappa']:.3f} [{ai['kappa_ci95_boot'][0]:.3f},{ai['kappa_ci95_boot'][1]:.3f}] P={ai['precision_owner_gold']:.3f} R={ai['recall_owner_gold']:.3f} G5(Y/N)={ai['g5_given_judge_yes']['agree']}/{ai['g5_given_judge_yes']['n']}({ai['g5_given_judge_yes']['share']:.3f}) / {ai['g5_given_judge_no']['agree']}/{ai['g5_given_judge_no']['n']}({ai['g5_given_judge_no']['share']:.3f}) pass={ai['g5_pass_ge_080']}")
        for lab, obj in (("Adopted(rule)  ", ad), ("Adopted(ownFld)", ad_own)):
            if obj:
                py = f"{obj['g5_given_judge_yes']['share']:.3f}" if obj['g5_given_judge_yes']['share'] is not None else "NA"
                pn = f"{obj['g5_given_judge_no']['share']:.3f}" if obj['g5_given_judge_no']['share'] is not None else "NA"
                print(f"    {lab}: acc={obj['accuracy']:.3f} k={obj['cohens_kappa']:.3f} G5(Y/N)={py}/{pn} pass={obj['g5_pass_ge_080']}")
print("\nMissing rows audit:", json.dumps(missing_audit, indent=2))
print("Sonnet _g5 vs 1200 consistency:", json.dumps(sonnet_self_consistency, indent=2))
