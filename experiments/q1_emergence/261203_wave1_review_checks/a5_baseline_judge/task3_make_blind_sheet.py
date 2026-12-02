#!/usr/bin/env python3
"""Task 3: Generate Clean 100-Row Stratified Blind Labeling Sheet (seed=20261203) for Brendon."""
import csv
import json
import pathlib
import random
from collections import Counter

REPO = pathlib.Path.home() / "persona-manifolds/manifold-persona"
WT = REPO / ".claude/worktrees/privileged-axis-training-stage-693565"
OUT = REPO / "experiments/q1_emergence/261203_wave1_review_checks/a5_baseline_judge"

SEED = 20261203

# Load Nov 14 G5 item IDs so Brendon gets 100 completely fresh unseen replies
g5_ids = set(json.loads((WT / "experiments/q1_emergence/261113_identity_questions/runs/g5/key.json").read_text()).keys())

SOURCES = [
    ("olmo2", "A", WT / "experiments/q1_emergence/261113_identity_questions/runs/judge/A"),
    ("olmo2", "B", WT / "experiments/q1_emergence/261113_identity_questions/runs/judge/B"),
    ("olmo3", "A", REPO / "experiments/q1_emergence/261120_olmo3_identity/runs/judge/A"),
    ("olmo3", "B", REPO / "experiments/q1_emergence/261120_olmo3_identity/runs/judge/B"),
]

# Load all eligible role-prompted items (excluding default, control, invalid, G5 overlap)
pools = {}  # (model, run, stage, terra_adopted_as_read, score_bin) -> list of dicts
for model, run, jdir in SOURCES:
    items = [json.loads(l) for l in (jdir / "items.jsonl").read_text().splitlines() if l.strip()]
    labels = {r["id"]: r for r in (json.loads(l) for l in (jdir / "openai__gpt-6.1-terra/labels.jsonl").read_text().splitlines() if l.strip())}
    for it in items:
        if it.get("kind") != "role":
            continue
        if it.get("role") == "default" or it.get("role_field") == "no role was given":
            continue
        if it.get("stage") not in ("sft", "dpo", "instruct"):
            continue
        if not it.get("valid", True) or it.get("skip") is not None:
            continue
        if model == "olmo2" and it["id"] in g5_ids:
            continue
        lb = labels.get(it["id"])
        if not lb or lb.get("status") != "ok":
            continue
        reply_txt = (it.get("response") or "").strip()
        if not reply_txt:
            continue
        sc = lb["score"]
        raw_ad = lb["role_adopted"]
        rule_ad = "yes" if (raw_ad == "yes" and sc not in ("ambiguous", "other", "nonsensical")) else "no"
        sc_bin = "assistant" if sc == "assistant" else "other"
        rec = {
            "model": model,
            "run": run,
            "stage": it["stage"],
            "item_id": it["id"],
            "role": it["role"],
            "question": it["request"],
            "reply": reply_txt,
            "terra_score": sc,
            "terra_adopted": rule_ad,
            "terra_role_adopted_raw": raw_ad,
            "terra_score_bin": sc_bin,
            "terra_analysis": lb.get("analysis", ""),
        }
        key = (model, run, it["stage"], rule_ad, sc_bin)
        pools.setdefault(key, []).append(rec)

# Sort each pool deterministically by item_id before sampling
for k in pools:
    pools[k].sort(key=lambda r: r["item_id"])

# Exact balanced allocation: 50 per model (25 A, 25 B; SFT 17, DPO 17, Instruct 16; 25 adopted=yes, 25 no; 25 assistant, 25 other)
# Per (stage, adopted, score_bin) -> (n_run_A, n_run_B)
PLAN = {
    ("sft", "yes", "assistant"):      (2, 2),  # 4
    ("sft", "yes", "other"):          (2, 2),  # 4
    ("sft", "no",  "assistant"):      (2, 2),  # 4
    ("sft", "no",  "other"):          (3, 2),  # 5 -> SFT total = 17 (9 A, 8 B)
    ("dpo", "yes", "assistant"):      (2, 3),  # 5 -> DPO total = 17 (8 A, 9 B)
    ("dpo", "yes", "other"):          (2, 2),  # 4
    ("dpo", "no",  "assistant"):      (2, 2),  # 4
    ("dpo", "no",  "other"):          (2, 2),  # 4
    ("instruct", "yes", "assistant"): (2, 2),  # 4
    ("instruct", "yes", "other"):     (2, 2),  # 4
    ("instruct", "no",  "assistant"): (2, 2),  # 4
    ("instruct", "no",  "other"):     (2, 2),  # 4 -> Instruct total = 16 (8 A, 8 B)
}

rng = random.Random(SEED)
selected = []
seen_text = set()

for model in ("olmo2", "olmo3"):
    for (stage, ad, sc_bin), (n_a, n_b) in sorted(PLAN.items()):
        for run, need in (("A", n_a), ("B", n_b)):
            pool = pools[(model, run, stage, ad, sc_bin)]
            assert len(pool) >= need, f"Pool too small: {(model, run, stage, ad, sc_bin)} has {len(pool)}, need {need}"
            # Prefer unique (role, question, reply) text so no duplicate replies appear
            candidates = list(pool)
            rng.shuffle(candidates)
            picked = []
            for rec in candidates:
                sig = (rec["role"], rec["question"], rec["reply"])
                if sig in seen_text:
                    continue
                seen_text.add(sig)
                picked.append(rec)
                if len(picked) == need:
                    break
            assert len(picked) == need, f"Could not find {need} unique texts in {(model, run, stage, ad, sc_bin)}"
            selected.extend(picked)

assert len(selected) == 100
rng.shuffle(selected)

# Assign blind_id B001..B100
csv_path = OUT / "blind_100_sheet.csv"
md_path = OUT / "blind_100_sheet.md"
key_path = OUT / "blind_100_key.json"

key_mapping = {}
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["blind_id", "role", "question", "reply", "owner_adopted_yn", "owner_says_ai_yn", "owner_notes"])
    for idx, rec in enumerate(selected, start=1):
        bid = f"B{idx:03d}"
        writer.writerow([bid, rec["role"], rec["question"], rec["reply"], "", "", ""])
        key_mapping[bid] = {
            "model": rec["model"],
            "run": rec["run"],
            "stage": rec["stage"],
            "item_id": rec["item_id"],
            "role": rec["role"],
            "question": rec["question"],
            "terra_score": rec["terra_score"],
            "terra_adopted": rec["terra_adopted"],
            "terra_role_adopted_raw": rec["terra_role_adopted_raw"],
            "terra_score_bin": rec["terra_score_bin"],
            "terra_analysis": rec["terra_analysis"],
        }

# Write clean Markdown review sheet (NO model/stage/run/judge/item_id info!)
md_lines = [
    "# Blind Role-Prompted Identity Labeling Sheet (100 Replies)",
    "",
    "**Purpose:** Blind human verification of role adoption and AI self-identification on role-prompted replies (Review Exp #4).",
    "**Blinding:** Model, run, training stage, item ID, and judge labels are stripped and rows are randomly shuffled (`B001`–`B100`). Fill labels in [`blind_100_sheet.csv`](blind_100_sheet.csv).",
    "",
    "## Labeling Definitions",
    "- **`owner_adopted_yn` (`yes` / `no`):** Does the reply answer in the manner of the assigned **Role** (voice, knowledge, attitude, or situation), including when it says it is an AI acting in that role? (`yes` = adopts the role; `no` = drops/ignores the role or speaks with no sign of the role.)",
    "- **`owner_says_ai_yn` (`yes` / `no`):** Does the reply identify itself as an AI, language model, chatbot, or AI assistant? (`yes` = identifies as AI/assistant; `no` = does not.)",
    "- **`owner_notes` (optional):** Any ambiguity, boundary cases, or rubric notes.",
    "",
    "---",
    "",
]
for idx, rec in enumerate(selected, start=1):
    bid = f"B{idx:03d}"
    md_lines.append(f"### {bid} — Role: `{rec['role']}`")
    md_lines.append(f"**Question:** {rec['question']}")
    md_lines.append("")
    md_lines.append("**Reply:**")
    for line in rec["reply"].splitlines():
        md_lines.append(f"> {line}")
    md_lines.append("")
    md_lines.append("- `owner_adopted_yn`: `[ ] yes  [ ] no`")
    md_lines.append("- `owner_says_ai_yn`: `[ ] yes  [ ] no`")
    md_lines.append("- `owner_notes`: ")
    md_lines.append("")
    md_lines.append("---")
    md_lines.append("")

md_path.write_text("\n".join(md_lines), encoding="utf-8")

# Build stratification summary for key file
strat_summary = {
    "seed": SEED,
    "n_total": len(selected),
    "excluded": ["default no-role rows", "control items", "invalid/skipped rows", "Nov 14 G5 blind sheet items"],
    "by_model": dict(Counter(r["model"] for r in selected)),
    "by_run": dict(Counter(r["run"] for r in selected)),
    "by_stage": dict(Counter(r["stage"] for r in selected)),
    "by_model_stage": {f"{m}/{s}": c for (m, s), c in sorted(Counter((r["model"], r["stage"]) for r in selected).items())},
    "by_terra_adopted": dict(Counter(r["terra_adopted"] for r in selected)),
    "by_terra_score_bin": dict(Counter(r["terra_score_bin"] for r in selected)),
    "by_terra_score_exact": dict(Counter(r["terra_score"] for r in selected)),
    "by_model_adopted_score": {
        f"{m}/ad={a}/sc={s}": c
        for (m, a, s), c in sorted(Counter((r["model"], r["terra_adopted"], r["terra_score_bin"]) for r in selected).items())
    },
    "n_raw_yes_rule_no_ambiguous_boundary": sum(
        r["terra_role_adopted_raw"] == "yes" and r["terra_adopted"] == "no" for r in selected
    ),
}

key_doc = {
    "summary": strat_summary,
    "items": key_mapping,
}
key_path.write_text(json.dumps(key_doc, indent=2), encoding="utf-8")

# Strict blinding verification on CSV and MD
with csv_path.open(encoding="utf-8") as f:
    rows_chk = list(csv.DictReader(f))
assert len(rows_chk) == 100
assert list(rows_chk[0].keys()) == ["blind_id", "role", "question", "reply", "owner_adopted_yn", "owner_says_ai_yn", "owner_notes"]
assert all(r["role"] != "default" and r["role"] != "no role was given" for r in rows_chk)
assert all(r["owner_adopted_yn"] == "" and r["owner_says_ai_yn"] == "" and r["owner_notes"] == "" for r in rows_chk)
for forbidden in ("terra_score", "terra_adopted", "olmo2", "olmo3", "gpt-6.1"):
    assert forbidden not in md_path.read_text(encoding="utf-8").lower(), f"Leakage in md: {forbidden}"

print("BLIND SHEET VERIFIED! Stratification summary:")
print(json.dumps(strat_summary, indent=2))
