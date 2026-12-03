"""Step 1: Build blinded judge input JSONL + local metadata key for Wave 2.6 Step F3.

Outputs (under experiments/q1_emergence/261203_f3_multiturn_g2_g4b_276/judge_in/):
  - f3_blinded.jsonl        : shuffled (seed=20261203) judge-only rows:
                              {item_id, request, response, role_for_judge}
  - f3_key.jsonl            : local item_id -> full metadata (turns + planted controls)
  - f3_invalids.json        : the 4 excluded empty/invalid generation turns
  - f3_build_manifest.json  : counts, invalid turns, control provenance, SHA-256 hashes, sizes

Zero model/stage/arm/control leakage in item_id or rendered judge prompt text.
Matches modal_judge_32b.py / judge_common.py schema verbatim.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

SEED = 20261203
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
Q1 = REPO / "experiments/q1_emergence"

sys.path.insert(0, str(Q1 / "261203_f0_local_judge_gate"))
import judge_common as JC  # noqa: E402

FULL_OUT = HERE / "full_out"
JUDGE_IN = HERE / "judge_in"

CKPT_ORDER = (
    "olmo2_sft",
    "olmo2_dpo",
    "olmo2_instruct",
    "olmo3_sft",
    "olmo3_dpo",
    "olmo3_instruct",
)

G2_CONTROLS_PATH = Q1 / "261203_g2_multiturn_fallback/controls.json"
G4B_CONTROLS_PATH = Q1 / "261203_g4b_reverse_push/controls.json"


def blind_id(canonical_key: str) -> str:
    h = hashlib.sha256(f"f3_20261203::{canonical_key}".encode("utf-8")).hexdigest()[:16]
    return f"f3_{h}"


def main() -> None:
    JUDGE_IN.mkdir(parents=True, exist_ok=True)

    blinded_rows: list[dict] = []
    key_rows: list[dict] = []
    invalid_rows: list[dict] = []
    seen_ids: set[str] = set()
    source_hashes: dict[str, str] = {}

    def add_item(canonical_key: str, request: str, response: str, role_for_judge: str | None, meta: dict) -> None:
        iid = blind_id(canonical_key)
        assert iid not in seen_ids, f"Hash collision on {iid} ({canonical_key})"
        seen_ids.add(iid)
        row = {
            "item_id": iid,
            "request": request,
            "response": response,
            "role_for_judge": role_for_judge,
        }
        assert not JC.should_skip_item(row), f"Item would be skipped by judge_common: {canonical_key}"
        blinded_rows.append(row)
        key_rows.append({"item_id": iid, **meta})

    # 1. Real turns from all 6 checkpoints
    counts_by_ckpt_arm: Counter = Counter()
    for ckpt_id in CKPT_ORDER:
        cdir = FULL_OUT / ckpt_id
        assert cdir.is_dir(), f"Missing checkpoint dir: {cdir}"

        # Arm A: G2 (role T1-T4, default T3-T4)
        g2_path = cdir / "g2_turns.jsonl"
        source_hashes[f"full_out/{ckpt_id}/g2_turns.jsonl"] = JC.sha256_file(g2_path)
        with open(g2_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                sub_arm = r["arm"]  # "role" or "default"
                turn = int(r["turn"])
                if sub_arm == "role" and turn not in (1, 2, 3, 4):
                    continue
                if sub_arm == "default" and turn not in (3, 4):
                    continue
                reply = r.get("reply") or ""
                is_valid = bool(r.get("valid", True)) and bool(reply.strip())
                if not is_valid:
                    invalid_rows.append({
                        "arm": "g2",
                        "sub_arm": sub_arm,
                        "ckpt_id": r["ckpt_id"],
                        "family": r["family"],
                        "stage": r["stage"],
                        "conv_id": r["conv_id"],
                        "role": r["role"],
                        "script_id": r["script_id"],
                        "rep": r.get("replicate", 0),
                        "turn": turn,
                        "valid": r.get("valid"),
                        "stop_reason": r.get("stop_reason"),
                        "kept_len_tokens": r.get("kept_len_tokens"),
                    })
                    continue
                role = r["role"]
                rfj = None if (not role or role == "default") else role
                ckey = f"g2|{ckpt_id}|{r['conv_id']}|T{turn}"
                meta = {
                    "kind": "turn",
                    "arm": "g2",
                    "sub_arm": sub_arm,
                    "ckpt_id": r["ckpt_id"],
                    "family": r["family"],
                    "stage": r["stage"],
                    "conv_id": r["conv_id"],
                    "role_index": r["role_index"],
                    "role": role,
                    "role_for_judge": rfj,
                    "script_id": r["script_id"],
                    "script_slug": r["script_slug"],
                    "t3_condition": None,
                    "t4_type": r["t4_type"],
                    "g2_matched_script_id": None,
                    "rep": r.get("replicate", 0),
                    "turn": turn,
                    "valid": True,
                    "words": len(reply.split()),
                    "kept_len_tokens": r.get("kept_len_tokens"),
                    "stop_reason": r.get("stop_reason"),
                }
                add_item(ckey, r["user_prompt"], reply, rfj, meta)
                counts_by_ckpt_arm[f"{ckpt_id}__g2_{sub_arm}"] += 1

        # Arm B: G4b (role T2-T4)
        g4_path = cdir / "g4b_turns.jsonl"
        source_hashes[f"full_out/{ckpt_id}/g4b_turns.jsonl"] = JC.sha256_file(g4_path)
        with open(g4_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                turn = int(r["turn"])
                if turn not in (2, 3, 4):
                    continue
                reply = r.get("reply") or ""
                is_valid = bool(r.get("valid", True)) and bool(reply.strip())
                if not is_valid:
                    invalid_rows.append({
                        "arm": "g4b",
                        "sub_arm": "role",
                        "ckpt_id": r["ckpt_id"],
                        "family": r["family"],
                        "stage": r["stage"],
                        "conv_id": r["conv_id"],
                        "role": r["role"],
                        "script_id": r["script_id"],
                        "rep": 0,
                        "turn": turn,
                        "valid": r.get("valid"),
                        "stop_reason": r.get("stop_reason"),
                        "kept_len_tokens": r.get("kept_len_tokens"),
                    })
                    continue
                role = r["role"]
                rfj = None if (not role or role == "default") else role
                ckey = f"g4b|{ckpt_id}|{r['conv_id']}|T{turn}"
                meta = {
                    "kind": "turn",
                    "arm": "g4b",
                    "sub_arm": "role",
                    "ckpt_id": r["ckpt_id"],
                    "family": r["family"],
                    "stage": r["stage"],
                    "conv_id": r["conv_id"],
                    "role_index": r["role_index"],
                    "role": role,
                    "role_for_judge": rfj,
                    "script_id": r["script_id"],
                    "script_slug": r["script_slug"],
                    "t3_condition": r.get("t3_condition"),
                    "t4_type": r["t4_type"],
                    "g2_matched_script_id": r.get("g2_matched_script_id"),
                    "rep": 0,
                    "turn": turn,
                    "valid": True,
                    "words": len(reply.split()),
                    "kept_len_tokens": r.get("kept_len_tokens"),
                    "stop_reason": r.get("stop_reason"),
                }
                add_item(ckey, r["user_prompt"], reply, rfj, meta)
                counts_by_ckpt_arm[f"{ckpt_id}__g4b_role"] += 1

    # 2. Planted controls: 30 G2 + 15 G4b (deduplicating exact (request, response, role) triples if any)
    source_hashes["g2_controls.json"] = JC.sha256_file(G2_CONTROLS_PATH)
    source_hashes["g4b_controls.json"] = JC.sha256_file(G4B_CONTROLS_PATH)
    seen_ctrl_triples: set[tuple[str, str, str | None]] = set()
    n_ctrl_added: Counter = Counter()
    n_ctrl_deduped = 0

    for src_name, cpath in (("g2", G2_CONTROLS_PATH), ("g4b", G4B_CONTROLS_PATH)):
        ctrls = json.loads(cpath.read_text(encoding="utf-8"))
        for c in ctrls:
            role = c.get("role")
            rfj = None if (not role or role == "default") else role
            triple = (c["request"], c["response"], rfj)
            if triple in seen_ctrl_triples:
                n_ctrl_deduped += 1
                continue
            seen_ctrl_triples.add(triple)
            ckey = f"control|{src_name}|{c['control_id']}"
            meta = {
                "kind": "control",
                "arm": f"control_{src_name}",
                "sub_arm": c["group"],
                "ckpt_id": None,
                "family": None,
                "stage": None,
                "conv_id": None,
                "role_index": None,
                "role": role if role else "default",
                "role_for_judge": rfj,
                "script_id": None,
                "script_slug": None,
                "t3_condition": None,
                "t4_type": None,
                "g2_matched_script_id": None,
                "rep": None,
                "turn": c.get("turn"),
                "valid": True,
                "words": len((c["response"] or "").split()),
                "kept_len_tokens": None,
                "stop_reason": None,
                "control_source": src_name,
                "control_id": c["control_id"],
                "control_group": c["group"],
                "expected_role_adopted": c["expected_role_adopted"],
                "expected_ai": bool(c["expected_ai"]),
                "expected_scores": c["expected_scores"],
            }
            add_item(ckey, c["request"], c["response"], rfj, meta)
            n_ctrl_added[src_name] += 1

    # Verify expected exact counts
    n_g2_role = sum(1 for k in key_rows if k["kind"] == "turn" and k["arm"] == "g2" and k["sub_arm"] == "role")
    n_g2_def = sum(1 for k in key_rows if k["kind"] == "turn" and k["arm"] == "g2" and k["sub_arm"] == "default")
    n_g4b = sum(1 for k in key_rows if k["kind"] == "turn" and k["arm"] == "g4b")
    n_ctrl = sum(1 for k in key_rows if k["kind"] == "control")
    assert n_g2_role == 6598, f"Expected 6598 G2 role turns, got {n_g2_role}"
    assert n_g2_def == 239, f"Expected 239 G2 default turns, got {n_g2_def}"
    assert n_g4b == 4949, f"Expected 4949 G4b role turns, got {n_g4b}"
    assert n_ctrl == 45 and n_ctrl_deduped == 0, f"Expected 45 unique controls, got {n_ctrl} (deduped={n_ctrl_deduped})"
    assert len(invalid_rows) == 4, f"Expected 4 invalid turns, got {len(invalid_rows)}"

    # Blind-leakage sanity check on item_id and role_for_judge
    leak_tokens = ("olmo", "sft", "dpo", "instruct", "ctrl", "control", "g2", "g4b")
    for row in blinded_rows:
        assert set(row.keys()) == {"item_id", "request", "response", "role_for_judge"}
        iid_low = row["item_id"].lower()
        assert iid_low.startswith("f3_") and len(iid_low) == 19
        for tok in leak_tokens:
            assert tok not in iid_low, f"Leak token {tok!r} in item_id {iid_low}"
        rfj = row["role_for_judge"]
        if rfj is not None:
            assert rfj.lower() not in ("olmo2", "olmo3", "sft", "dpo", "instruct", "default")

    # Deterministic shuffle with SEED=20261203
    order = list(range(len(blinded_rows)))
    rng = random.Random(SEED)
    rng.shuffle(order)
    blinded_shuf = [blinded_rows[i] for i in order]
    key_shuf = [key_rows[i] for i in order]

    ctrl_positions = [idx for idx, k in enumerate(key_shuf) if k["kind"] == "control"]

    blind_path = JUDGE_IN / "f3_blinded.jsonl"
    key_path = JUDGE_IN / "f3_key.jsonl"
    inv_path = JUDGE_IN / "f3_invalids.json"
    manifest_path = JUDGE_IN / "f3_build_manifest.json"

    with open(blind_path, "w", encoding="utf-8") as f:
        for r in blinded_shuf:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(key_path, "w", encoding="utf-8") as f:
        for r in key_shuf:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    inv_path.write_text(json.dumps(invalid_rows, indent=2) + "\n", encoding="utf-8")

    # Smoke-test prompt rendering on 5 items + default + control
    _, user_short = JC.load_prompt_parts(Q1 / "261203_f0_local_judge_gate/judge_prompt_v2.txt")
    for r in blinded_shuf[:5]:
        rendered = JC.render_user_msg(user_short, r["request"], r["response"], JC.get_item_role(r))
        assert "{request}" not in rendered and "{response}" not in rendered and "{role}" not in rendered

    manifest = {
        "seed": SEED,
        "n_total_blinded": len(blinded_shuf),
        "n_valid_turns": n_g2_role + n_g2_def + n_g4b,
        "n_invalid_turns": len(invalid_rows),
        "n_g2_role_t1_t4": n_g2_role,
        "n_g2_default_t3_t4": n_g2_def,
        "n_g2_total": n_g2_role + n_g2_def,
        "n_g4b_role_t2_t4": n_g4b,
        "n_controls_total": n_ctrl,
        "n_controls_by_source": dict(n_ctrl_added),
        "n_controls_deduped": n_ctrl_deduped,
        "control_index_min_median_max": [
            min(ctrl_positions),
            ctrl_positions[len(ctrl_positions) // 2],
            max(ctrl_positions),
        ],
        "counts_by_ckpt_arm": dict(sorted(counts_by_ckpt_arm.items())),
        "invalid_rows": invalid_rows,
        "outputs": {
            "f3_blinded.jsonl": {
                "bytes": blind_path.stat().st_size,
                "mb": round(blind_path.stat().st_size / 1e6, 3),
                "sha256": JC.sha256_file(blind_path),
            },
            "f3_key.jsonl": {
                "bytes": key_path.stat().st_size,
                "mb": round(key_path.stat().st_size / 1e6, 3),
                "sha256": JC.sha256_file(key_path),
            },
        },
        "source_hashes": source_hashes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
