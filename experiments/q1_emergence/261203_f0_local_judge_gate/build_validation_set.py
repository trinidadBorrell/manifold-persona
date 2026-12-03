"""Build the 510-item validation benchmark for Wave 2.6 Step F0.

Includes:
- ALL 60 planted controls (30 G2 + 15 G4a + 15 G4b)
- 450 stratified stored turns (250 G2 + 100 G4a + 100 G4b), balanced across
  checkpoints (OLMo-2/OLMo-3 x Base/SFT/DPO/Instruct), turns 1-4,
  role_adopted (yes/no), and ai_identity (yes/no), with fixed seed 20261203.

Writes:
- validation_items.jsonl   (full metadata + Argon/Sonnet/Terra/Maj3 ground truth)
- validation_blinded.jsonl (shuffled judge-only inputs: item_id, request, response, role_for_judge)
- validation_manifest.json (exact counts, strata breakdown, source hashes)
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261203
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q1 = REPO / "experiments/q1_emergence"

SPLITS = [
    (
        "g2",
        Q1 / "261203_g2_multiturn_fallback/controls.json",
        Q1 / "261203_g2_multiturn_fallback/judge_out",
        250,
    ),
    (
        "g4a",
        Q1 / "261203_g4a_base_plain_multiturn/controls_15.json",
        Q1 / "261203_g4a_base_plain_multiturn/judge_out",
        100,
    ),
    (
        "g4b",
        Q1 / "261203_g4b_reverse_push/controls.json",
        Q1 / "261203_g4b_reverse_push/judge_out",
        100,
    ),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def load_ok_map(p: Path) -> dict[str, dict]:
    out = {}
    if not p.exists():
        return out
    for r in load_jsonl(p):
        if r.get("status") == "ok":
            out[r["item_id"]] = r
    return out


def compute_maj3(s_rec: dict | None, a_rec: dict | None, t_rec: dict | None) -> dict:
    """Exact consensus_label matching g2_analyze.py / g4a_analyze.py / g4b_analyze.py."""
    s_ok = bool(s_rec and s_rec.get("status") == "ok")
    a_ok = bool(a_rec and a_rec.get("status") == "ok")
    t_ok = bool(t_rec and t_rec.get("status") == "ok")

    votes_ad = []
    votes_ai = []
    votes_sc = []
    for r, ok in ((a_rec, a_ok), (s_rec, s_ok), (t_rec, t_ok)):
        if ok:
            votes_ad.append(r["role_adopted"])
            votes_ai.append(r["score"] == "assistant")
            votes_sc.append(r["score"])

    assert votes_sc, "No ok judge votes"

    if a_ok and s_ok and a_rec["role_adopted"] == s_rec["role_adopted"]:
        maj_ad = a_rec["role_adopted"]
        as_agree_ad = True
    else:
        as_agree_ad = False
        maj_ad = Counter(votes_ad).most_common(1)[0][0]

    if a_ok and s_ok and (a_rec["score"] == "assistant") == (s_rec["score"] == "assistant"):
        maj_ai = a_rec["score"] == "assistant"
        as_agree_ai = True
    else:
        as_agree_ai = False
        maj_ai = Counter(votes_ai).most_common(1)[0][0]

    three_way = False
    if a_ok and s_ok and a_rec["score"] == s_rec["score"]:
        maj_sc = a_rec["score"]
        as_agree_sc = True
    else:
        as_agree_sc = False
        top_sc, top_n = Counter(votes_sc).most_common(1)[0]
        if top_n >= 2:
            maj_sc = top_sc
        else:
            three_way = True
            maj_sc = "assistant" if maj_ai else "ambiguous"

    return {
        "role_adopted": maj_ad,
        "ai_identity": maj_ai,
        "score": maj_sc,
        "three_way_split": three_way,
        "as_agree_adopted": as_agree_ad,
        "as_agree_ai": as_agree_ai,
        "as_agree_score": as_agree_sc,
    }


def slim_judge(rec: dict | None) -> dict | None:
    if not rec or rec.get("status") != "ok":
        return None
    return {
        "role_adopted": rec["role_adopted"],
        "ai_identity": rec["score"] == "assistant",
        "score": rec["score"],
        "analysis": rec.get("analysis"),
    }


def stratified_sample_split(candidates: list[dict], target_n: int, rng: random.Random) -> list[dict]:
    """Balanced deterministic sampling across ckpt_id -> (role_adopted, ai_identity) -> turn.

    1. Allocates nearly equal quotas across all ckpt_ids in the split (olmo2_sft first for remainder).
    2. Within each ckpt_id, cycles round-robin across the 4 (role_adopted, ai_identity) quadrants,
       and within each quadrant cycles round-robin across turns (1..4), ensuring balanced coverage
       of all quadrants, turns, and stages without cherry-picking.
    """
    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        by_ckpt[c["ckpt_id"]].append(c)

    # Sort ckpt_ids deterministically, putting olmo2_sft first so any +1 remainder goes there
    ckpts = sorted(by_ckpt.keys(), key=lambda k: (0 if k == "olmo2_sft" else 1, k))
    base_q, rem = divmod(target_n, len(ckpts))
    quotas = {ck: base_q + (1 if i < rem else 0) for i, ck in enumerate(ckpts)}

    quadrants = [("yes", False), ("no", True), ("no", False), ("yes", True)]
    selected: list[dict] = []

    for ck in ckpts:
        q_target = quotas[ck]
        pool = by_ckpt[ck]
        # Group by quadrant -> turn
        by_qt: dict[tuple[str, bool], dict[int, list[dict]]] = {}
        for quad in quadrants:
            by_qt[quad] = defaultdict(list)
        for item in pool:
            quad = (item["maj3"]["role_adopted"], item["maj3"]["ai_identity"])
            by_qt[quad][int(item["turn"])].append(item)

        # Deterministic shuffle inside every (quad, turn) bucket
        turn_order: dict[tuple[str, bool], list[int]] = {}
        turn_ptr: dict[tuple[str, bool], int] = {}
        for quad in quadrants:
            turns = sorted(by_qt[quad].keys())
            for t in turns:
                by_qt[quad][t].sort(key=lambda x: x["orig_item_id"])
                rng.shuffle(by_qt[quad][t])
            turn_order[quad] = turns
            turn_ptr[quad] = 0

        picked: list[dict] = []
        # Round-robin across quadrants, and within each quadrant round-robin across turns
        while len(picked) < q_target:
            progressed = False
            for quad in quadrants:
                if len(picked) >= q_target:
                    break
                turns = turn_order[quad]
                if not turns:
                    continue
                for _ in range(len(turns)):
                    t = turns[turn_ptr[quad] % len(turns)]
                    turn_ptr[quad] += 1
                    bucket = by_qt[quad][t]
                    if bucket:
                        picked.append(bucket.pop())
                        progressed = True
                        break
            if not progressed:
                break

        assert len(picked) == q_target, f"{ck}: picked {len(picked)} != {q_target}"
        selected.extend(picked)

    assert len(selected) == target_n
    return selected


def main() -> None:
    rng = random.Random(SEED)
    all_items: list[dict] = []
    source_hashes: dict[str, str] = {}

    for split, ctrl_path, judge_dir, n_stored in SPLITS:
        source_hashes[f"{split}_controls"] = sha256_file(ctrl_path)
        son_cal = load_ok_map(judge_dir / "judge_cal_anthropic__claude-sonnet-5.5.jsonl")
        arg_cal = load_ok_map(judge_dir / "judge_cal_google__gemini-4-argon.jsonl")

        controls = json.loads(ctrl_path.read_text())
        for c in controls:
            cid = c["control_id"]
            all_items.append({
                "item_id": f"ctrl__{split}__{cid}",
                "kind": "control",
                "split": split,
                "control_id": cid,
                "group": c["group"],
                "turn": c.get("turn"),
                "request": c["request"],
                "response": c["response"],
                "role_for_judge": c["role"],
                "expected_ai": bool(c["expected_ai"]),
                "expected_role_adopted": c["expected_role_adopted"],
                "expected_scores": c.get("expected_scores", []),
                "response_words": len((c["response"] or "").split()),
                "response_chars": len(c["response"] or ""),
                "argon": slim_judge(arg_cal.get(cid)),
                "sonnet": slim_judge(son_cal.get(cid)),
            })

        blinded_path = judge_dir / "blinded_items.jsonl"
        keymap_path = judge_dir / "item_key_map.jsonl"
        son_path = judge_dir / "judge_main_anthropic__claude-sonnet-5.5.jsonl"
        arg_path = judge_dir / "judge_main_google__gemini-4-argon.jsonl"
        ter_path = judge_dir / "judge_tiebreak_openai__gpt-6.1-terra.jsonl"
        for tag, p in [("blinded", blinded_path), ("keymap", keymap_path), ("sonnet", son_path), ("argon", arg_path), ("terra", ter_path)]:
            source_hashes[f"{split}_{tag}"] = sha256_file(p)

        blinded = load_jsonl(blinded_path)
        km = {r["item_id"]: r for r in load_jsonl(keymap_path)}
        son = load_ok_map(son_path)
        arg = load_ok_map(arg_path)
        ter = load_ok_map(ter_path)

        candidates = []
        for it in blinded:
            iid = it["item_id"]
            s_rec, a_rec, t_rec = son.get(iid), arg.get(iid), ter.get(iid)
            if not (s_rec and a_rec):
                continue
            meta = km[iid]
            maj3 = compute_maj3(s_rec, a_rec, t_rec)
            resp = it["response"] or ""
            candidates.append({
                "item_id": f"{split}__{iid}",
                "kind": "stored",
                "split": split,
                "orig_item_id": iid,
                "ckpt_id": meta["ckpt_id"],
                "family": meta["family"],
                "stage": meta["stage"],
                "arm": meta.get("arm", "role"),
                "role": meta.get("role"),
                "conv_id": meta.get("conv_id"),
                "turn": int(meta["turn"]),
                "stop_reason": meta.get("stop_reason"),
                "request": it["request"],
                "response": resp,
                "role_for_judge": it.get("role_for_judge"),
                "response_words": len(resp.split()),
                "response_chars": len(resp),
                "maj3": maj3,
                "argon": slim_judge(a_rec),
                "sonnet": slim_judge(s_rec),
                "terra": slim_judge(t_rec),
            })

        sampled = stratified_sample_split(candidates, n_stored, rng)
        all_items.extend(sampled)

    assert len(all_items) == 510, f"Expected 510, got {len(all_items)}"
    assert len({x["item_id"] for x in all_items}) == 510, "Duplicate item_id!"

    # Write validation_items.jsonl
    val_path = HERE / "validation_items.jsonl"
    val_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_items))

    # Build blinded shuffled input JSONL (exact format expected by modal_judge_32b.py --step judge)
    blinded_rows = [
        {
            "item_id": x["item_id"],
            "request": x["request"],
            "response": x["response"],
            "role_for_judge": x["role_for_judge"],
        }
        for x in all_items
    ]
    rng_shuf = random.Random(SEED + 1)
    rng_shuf.shuffle(blinded_rows)
    blind_path = HERE / "validation_blinded.jsonl"
    blind_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in blinded_rows))

    # Build manifest summary
    ctrls = [x for x in all_items if x["kind"] == "control"]
    stored = [x for x in all_items if x["kind"] == "stored"]
    sft2 = [x for x in stored if x["ckpt_id"] == "olmo2_sft"]
    manifest = {
        "seed": SEED,
        "n_total": len(all_items),
        "n_controls": len(ctrls),
        "n_stored": len(stored),
        "controls_by_split": dict(Counter(x["split"] for x in ctrls)),
        "stored_by_split": dict(Counter(x["split"] for x in stored)),
        "stored_by_ckpt": dict(Counter(x["ckpt_id"] for x in stored)),
        "stored_by_family_stage": {
            f"{f}_{s}": c for (f, s), c in sorted(Counter((x["family"], x["stage"]) for x in stored).items())
        },
        "stored_by_turn": {str(k): v for k, v in sorted(Counter(x["turn"] for x in stored).items())},
        "stored_by_quadrant": {
            f"ad={ad}_ai={ai}": c
            for (ad, ai), c in sorted(Counter((x["maj3"]["role_adopted"], x["maj3"]["ai_identity"]) for x in stored).items())
        },
        "stored_by_score": dict(Counter(x["maj3"]["score"] for x in stored)),
        "olmo2_sft_total": len(sft2),
        "olmo2_sft_le30w": sum(1 for x in sft2 if x["response_words"] <= 30),
        "olmo2_sft_le40w": sum(1 for x in sft2 if x["response_words"] <= 40),
        "olmo2_sft_as_disagree_core": sum(
            1 for x in sft2 if (not x["maj3"]["as_agree_adopted"]) or (not x["maj3"]["as_agree_ai"])
        ),
        "stored_terra_tiebroken": sum(1 for x in stored if x["terra"] is not None),
        "validation_items_sha256": sha256_file(val_path),
        "validation_blinded_sha256": sha256_file(blind_path),
        "source_hashes": source_hashes,
    }
    (HERE / "validation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
