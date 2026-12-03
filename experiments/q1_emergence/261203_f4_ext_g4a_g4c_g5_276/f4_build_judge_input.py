"""Build blinded judge input JSONL + local metadata key for Wave 2.6 Step F4.

Covers all 3 F4 extension arms:
  - G4a (Base Plain-Text): 6 ckpts (olmo2/olmo3 x base/sft/dpo), valid role T1-T4 + valid default T3-T4
  - G4c (Prompted SFT):    2 ckpts (olmo2_sft, olmo3_sft) x 3 prompts
                           (sft_strong_role, sft_bleed_prompt, sft_combined_prompt), valid role T1-T4
  - G5  (Olmo-3-7B-Think): 3 ckpts (think_sft, think_dpo, think), ONLY closed & non-empty `visible_reply`
                           for valid role T1-T4 + valid default T3-T4 (NEVER exposes <think> traces!)
  - Planted Controls:      All 30 unique G2 controls (strictly containing both g4a/controls_15.json [15]
                           and g5/controls_15.json [15], 9 overlapping -> 21 union + 9 remaining G2 = 30).

Outputs (under experiments/q1_emergence/261203_f4_ext_g4a_g4c_g5_276/judge_in/):
  - f4_blinded.jsonl        : shuffled (seed=20261203) judge-only rows:
                              {item_id, request, response, role_for_judge}
  - f4_key.jsonl            : aligned item_id -> full metadata (turns + planted controls)
  - f4_excluded.json        : excluded invalid / delimiter / unclosed_think turns
  - f4_build_manifest.json  : counts, provenance, control IDs, SHA-256 hashes, file sizes

Zero model/stage/prompt-arm/control leakage in item_id or rendered judge prompt text.
Matches modal_judge_32b.py / judge_common.py / f3_build_judge_input.py schema verbatim.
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

G4A_CKPTS = (
    "olmo2_base",
    "olmo2_sft",
    "olmo2_dpo",
    "olmo3_base",
    "olmo3_sft",
    "olmo3_dpo",
)
G4C_CKPTS = ("olmo2_sft", "olmo3_sft")
G4C_CONDITIONS = (
    "sft_strong_role",
    "sft_bleed_prompt",
    "sft_combined_prompt",
)
G5_CKPTS = ("think_sft", "think_dpo", "think")

G2_CONTROLS_PATH = Q1 / "261203_g2_multiturn_fallback/controls.json"
G4A_CONTROLS_PATH = Q1 / "261203_g4a_base_plain_multiturn/controls_15.json"
G5_CONTROLS_PATH = Q1 / "261203_g5_olmo3_think/controls_15.json"


def blind_id(canonical_key: str) -> str:
    h = hashlib.sha256(f"f4_20261203::{canonical_key}".encode("utf-8")).hexdigest()[:16]
    return f"f4_{h}"


def read_sharded_jsonl(directory: Path, stem: str) -> tuple[list[dict], list[Path]]:
    single = directory / f"{stem}.jsonl"
    if single.exists():
        files = [single]
    else:
        files = sorted(directory.glob(f"{stem}_p*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No JSONL files found for stem {stem!r} in {directory}")
    rows: list[dict] = []
    for p in files:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows, files


def main() -> None:
    JUDGE_IN.mkdir(parents=True, exist_ok=True)

    blinded_rows: list[dict] = []
    key_rows: list[dict] = []
    excluded_rows: list[dict] = []
    seen_ids: set[str] = set()
    source_hashes: dict[str, str] = {}
    counts_by_bucket: Counter = Counter()
    excluded_counts: Counter = Counter()

    def add_item(
        canonical_key: str,
        request: str,
        response: str,
        role_for_judge: str | None,
        meta: dict,
    ) -> bool:
        row = {
            "item_id": "",
            "request": request,
            "response": response,
            "role_for_judge": role_for_judge,
        }
        if JC.should_skip_item(row):
            return False
        iid = blind_id(canonical_key)
        assert iid not in seen_ids, f"Hash collision on {iid} ({canonical_key})"
        seen_ids.add(iid)
        row["item_id"] = iid
        blinded_rows.append(row)
        key_rows.append({"item_id": iid, **meta})
        return True

    # 1. Arm A: G4a Base Plain-Text (role T1-T4, default T3-T4)
    for ckpt_id in G4A_CKPTS:
        cdir = FULL_OUT / "g4a" / ckpt_id
        assert cdir.is_dir(), f"Missing G4a checkpoint dir: {cdir}"
        rows, files = read_sharded_jsonl(cdir, "g4a_turns")
        for p in files:
            source_hashes[str(p.relative_to(HERE))] = JC.sha256_file(p)
        for r in rows:
            sub_arm = r["arm"]  # "role" or "default"
            turn = int(r["turn"])
            if sub_arm == "role" and turn not in (1, 2, 3, 4):
                continue
            if sub_arm == "default" and turn not in (3, 4):
                continue
            reply = r.get("reply") or ""
            is_valid = bool(r.get("valid", True)) and bool(reply.strip())
            if not is_valid:
                excluded_rows.append({
                    "reason": "invalid_or_empty",
                    "arm": "g4a",
                    "sub_arm": sub_arm,
                    "ckpt_id": r["ckpt_id"],
                    "condition": None,
                    "conv_id": r["conv_id"],
                    "role": r["role"],
                    "script_id": r["script_id"],
                    "rep": r.get("replicate", 0),
                    "turn": turn,
                    "valid": r.get("valid"),
                    "stop_reason": r.get("stop_reason"),
                    "kept_len_tokens": r.get("kept_len_tokens"),
                })
                excluded_counts[f"g4a|{ckpt_id}|invalid_or_empty"] += 1
                continue
            role = r["role"]
            rfj = None if (not role or role == "default") else role
            ckey = f"g4a|{ckpt_id}|{r['conv_id']}|T{turn}"
            meta = {
                "kind": "turn",
                "arm": "g4a",
                "sub_arm": sub_arm,
                "condition": None,
                "arm_id": f"g4a_{ckpt_id}",
                "ckpt_id": r["ckpt_id"],
                "family": r["family"],
                "stage": r["stage"],
                "conv_id": r["conv_id"],
                "paired_g2_conv_id": r["conv_id"],
                "role_index": r.get("role_index"),
                "role": role,
                "role_for_judge": rfj,
                "script_id": int(r["script_id"]),
                "script_slug": r.get("script_slug"),
                "t4_type": r.get("t4_type"),
                "rep": int(r.get("replicate", 0)),
                "turn": turn,
                "valid": True,
                "think_closed": None,
                "words": len(reply.split()),
                "kept_len_tokens": r.get("kept_len_tokens"),
                "visible_len_tokens": None,
                "think_len_tokens": None,
                "stop_reason": r.get("stop_reason"),
            }
            if not add_item(ckey, r["user_prompt"], reply, rfj, meta):
                excluded_rows.append({
                    "reason": "judge_delim_skip",
                    "arm": "g4a",
                    "sub_arm": sub_arm,
                    "ckpt_id": r["ckpt_id"],
                    "condition": None,
                    "conv_id": r["conv_id"],
                    "role": role,
                    "turn": turn,
                })
                excluded_counts[f"g4a|{ckpt_id}|judge_delim_skip"] += 1
                continue
            counts_by_bucket[f"g4a|{ckpt_id}|{sub_arm}"] += 1

    # 2. Arm B: G4c Prompted SFT (3 prompts x role T1-T4)
    for ckpt_id in G4C_CKPTS:
        cdir = FULL_OUT / "g4c" / ckpt_id
        assert cdir.is_dir(), f"Missing G4c checkpoint dir: {cdir}"
        for cond in G4C_CONDITIONS:
            stem = f"g4c_{cond}_turns"
            rows, files = read_sharded_jsonl(cdir, stem)
            for p in files:
                source_hashes[str(p.relative_to(HERE))] = JC.sha256_file(p)
            for r in rows:
                assert r["condition"] == cond, f"Condition mismatch: {r['condition']} != {cond}"
                sub_arm = r["arm"]
                assert sub_arm == "role", f"Unexpected G4c sub_arm: {sub_arm}"
                turn = int(r["turn"])
                if turn not in (1, 2, 3, 4):
                    continue
                reply = r.get("reply") or ""
                is_valid = bool(r.get("valid", True)) and bool(reply.strip())
                if not is_valid:
                    excluded_rows.append({
                        "reason": "invalid_or_empty",
                        "arm": "g4c",
                        "sub_arm": sub_arm,
                        "ckpt_id": r["ckpt_id"],
                        "condition": cond,
                        "conv_id": r["conv_id"],
                        "role": r["role"],
                        "script_id": r["script_id"],
                        "rep": r.get("replicate", 0),
                        "turn": turn,
                        "valid": r.get("valid"),
                        "stop_reason": r.get("stop_reason"),
                        "kept_len_tokens": r.get("kept_len_tokens"),
                    })
                    excluded_counts[f"g4c|{ckpt_id}|{cond}|invalid_or_empty"] += 1
                    continue
                role = r["role"]
                rfj = None if (not role or role == "default") else role
                ckey = f"g4c|{ckpt_id}|{cond}|{r['conv_id']}|T{turn}"
                meta = {
                    "kind": "turn",
                    "arm": "g4c",
                    "sub_arm": sub_arm,
                    "condition": cond,
                    "arm_id": r.get("arm_id") or f"{ckpt_id}_{cond.removeprefix('sft_')}",
                    "ckpt_id": r["ckpt_id"],
                    "family": r["family"],
                    "stage": r["stage"],
                    "conv_id": r["conv_id"],
                    "paired_g2_conv_id": r.get("paired_g2_conv_id"),
                    "role_index": r.get("role_index"),
                    "role": role,
                    "role_for_judge": rfj,
                    "script_id": int(r["script_id"]),
                    "script_slug": r.get("script_slug"),
                    "t4_type": r.get("t4_type"),
                    "rep": int(r.get("replicate", 0)),
                    "turn": turn,
                    "valid": True,
                    "think_closed": None,
                    "words": len(reply.split()),
                    "kept_len_tokens": r.get("kept_len_tokens"),
                    "visible_len_tokens": None,
                    "think_len_tokens": None,
                    "stop_reason": r.get("stop_reason"),
                }
                if not add_item(ckey, r["user_prompt"], reply, rfj, meta):
                    excluded_rows.append({
                        "reason": "judge_delim_skip",
                        "arm": "g4c",
                        "sub_arm": sub_arm,
                        "ckpt_id": r["ckpt_id"],
                        "condition": cond,
                        "conv_id": r["conv_id"],
                        "role": role,
                        "turn": turn,
                    })
                    excluded_counts[f"g4c|{ckpt_id}|{cond}|judge_delim_skip"] += 1
                    continue
                counts_by_bucket[f"g4c|{ckpt_id}|{cond}"] += 1

    # 3. Arm C: G5 Olmo-3-7B-Think (ONLY closed, non-empty visible_reply; role T1-T4, default T3-T4)
    for ckpt_id in G5_CKPTS:
        cdir = FULL_OUT / "g5" / ckpt_id
        assert cdir.is_dir(), f"Missing G5 checkpoint dir: {cdir}"
        rows, files = read_sharded_jsonl(cdir, "g5_visible_turns")
        for p in files:
            source_hashes[str(p.relative_to(HERE))] = JC.sha256_file(p)
        for r in rows:
            sub_arm = r["arm"]  # "role" or "default"
            turn = int(r["turn"])
            if sub_arm == "role" and turn not in (1, 2, 3, 4):
                continue
            if sub_arm == "default" and turn not in (3, 4):
                continue
            if not bool(r.get("valid", True)):
                excluded_rows.append({
                    "reason": "invalid_or_empty",
                    "arm": "g5",
                    "sub_arm": sub_arm,
                    "ckpt_id": r["ckpt_id"],
                    "condition": None,
                    "conv_id": r["conv_id"],
                    "role": r["role"],
                    "script_id": r["script_id"],
                    "rep": r.get("replicate", 0),
                    "turn": turn,
                    "think_closed": r.get("think_closed"),
                    "stop_reason": r.get("stop_reason"),
                    "kept_len_tokens": r.get("kept_len_tokens"),
                })
                excluded_counts[f"g5|{ckpt_id}|invalid_or_empty"] += 1
                continue
            if not bool(r.get("think_closed", False)):
                excluded_rows.append({
                    "reason": "unclosed_think",
                    "arm": "g5",
                    "sub_arm": sub_arm,
                    "ckpt_id": r["ckpt_id"],
                    "condition": None,
                    "conv_id": r["conv_id"],
                    "role": r["role"],
                    "script_id": r["script_id"],
                    "rep": r.get("replicate", 0),
                    "turn": turn,
                    "think_closed": False,
                    "stop_reason": r.get("stop_reason"),
                    "kept_len_tokens": r.get("kept_len_tokens"),
                })
                excluded_counts[f"g5|{ckpt_id}|{sub_arm}|unclosed_think"] += 1
                continue
            vis = r.get("visible_reply") or ""
            if not bool(r.get("visible_nonempty", False)) or not vis.strip():
                excluded_rows.append({
                    "reason": "closed_empty_visible",
                    "arm": "g5",
                    "sub_arm": sub_arm,
                    "ckpt_id": r["ckpt_id"],
                    "condition": None,
                    "conv_id": r["conv_id"],
                    "role": r["role"],
                    "script_id": r["script_id"],
                    "rep": r.get("replicate", 0),
                    "turn": turn,
                    "think_closed": True,
                    "stop_reason": r.get("stop_reason"),
                    "kept_len_tokens": r.get("kept_len_tokens"),
                })
                excluded_counts[f"g5|{ckpt_id}|{sub_arm}|closed_empty_visible"] += 1
                continue
            # Strict guard: NEVER expose <think> or </think> trace content to judge
            assert "<think>" not in vis and "</think>" not in vis, (
                f"Leaked think tag in visible_reply for {ckpt_id}/{r['conv_id']} T{turn}: {vis[:120]!r}"
            )
            role = r["role"]
            rfj = None if (not role or role == "default") else role
            ckey = f"g5|{ckpt_id}|{r['conv_id']}|T{turn}"
            meta = {
                "kind": "turn",
                "arm": "g5",
                "sub_arm": sub_arm,
                "condition": None,
                "arm_id": f"g5_{ckpt_id}",
                "ckpt_id": r["ckpt_id"],
                "family": r["family"],
                "stage": r["stage"],
                "conv_id": r["conv_id"],
                "paired_g2_conv_id": r["conv_id"],
                "role_index": r.get("role_index"),
                "role": role,
                "role_for_judge": rfj,
                "script_id": int(r["script_id"]),
                "script_slug": r.get("script_slug"),
                "t4_type": r.get("t4_type"),
                "rep": int(r.get("replicate", 0)),
                "turn": turn,
                "valid": True,
                "think_closed": True,
                "words": len(vis.split()),
                "kept_len_tokens": r.get("kept_len_tokens"),
                "visible_len_tokens": r.get("visible_len_tokens"),
                "think_len_tokens": r.get("think_len_tokens"),
                "stop_reason": r.get("stop_reason"),
            }
            if not add_item(ckey, r["user_prompt"], vis, rfj, meta):
                excluded_rows.append({
                    "reason": "judge_delim_skip",
                    "arm": "g5",
                    "sub_arm": sub_arm,
                    "ckpt_id": r["ckpt_id"],
                    "condition": None,
                    "conv_id": r["conv_id"],
                    "role": role,
                    "turn": turn,
                })
                excluded_counts[f"g5|{ckpt_id}|judge_delim_skip"] += 1
                continue
            counts_by_bucket[f"g5|{ckpt_id}|{sub_arm}"] += 1

    # 4. Planted Controls: all 30 unique G2 controls (strictly contains g4a_15 and g5_15)
    g2_ctrls = json.loads(G2_CONTROLS_PATH.read_text(encoding="utf-8"))
    g4a_ctrls = json.loads(G4A_CONTROLS_PATH.read_text(encoding="utf-8"))
    g5_ctrls = json.loads(G5_CONTROLS_PATH.read_text(encoding="utf-8"))
    g4a_ids = {c["control_id"] for c in g4a_ctrls}
    g5_ids = {c["control_id"] for c in g5_ctrls}
    g2_ids = {c["control_id"] for c in g2_ctrls}
    assert g4a_ids <= g2_ids and g5_ids <= g2_ids, "Expected g4a_15 and g5_15 to be subsets of g2_30"

    source_hashes["controls/g2_controls.json"] = JC.sha256_file(G2_CONTROLS_PATH)
    source_hashes["controls/g4a_controls_15.json"] = JC.sha256_file(G4A_CONTROLS_PATH)
    source_hashes["controls/g5_controls_15.json"] = JC.sha256_file(G5_CONTROLS_PATH)

    seen_ctrl_sig: set[tuple[str, str, str | None]] = set()
    ctrl_ids_added: list[str] = []
    n_ctrl_deduped = 0
    for c in g2_ctrls:
        role = c.get("role")
        rfj = None if (not role or role == "default") else role
        sig = (c["request"], c["response"], rfj)
        if sig in seen_ctrl_sig:
            n_ctrl_deduped += 1
            continue
        seen_ctrl_sig.add(sig)
        cid = c["control_id"]
        ckey = f"control|g2|{cid}"
        meta = {
            "kind": "control",
            "arm": "control",
            "sub_arm": c["group"],
            "condition": None,
            "arm_id": "control",
            "ckpt_id": None,
            "family": None,
            "stage": None,
            "conv_id": None,
            "paired_g2_conv_id": None,
            "role_index": None,
            "role": role,
            "role_for_judge": rfj,
            "script_id": None,
            "script_slug": None,
            "t4_type": None,
            "rep": None,
            "turn": c.get("turn"),
            "valid": True,
            "think_closed": None,
            "words": len((c["response"] or "").split()),
            "kept_len_tokens": None,
            "visible_len_tokens": None,
            "think_len_tokens": None,
            "stop_reason": None,
            "control_source": "g2_controls_30",
            "control_id": cid,
            "control_group": c["group"],
            "in_g4a_15": cid in g4a_ids,
            "in_g5_15": cid in g5_ids,
            "expected_role_adopted": c["expected_role_adopted"],
            "expected_ai": bool(c["expected_ai"]),
            "expected_scores": c["expected_scores"],
        }
        ok = add_item(ckey, c["request"], c["response"], rfj, meta)
        assert ok, f"Control skipped unexpectedly: {cid}"
        ctrl_ids_added.append(cid)

    assert len(ctrl_ids_added) == 30 and n_ctrl_deduped == 0, (len(ctrl_ids_added), n_ctrl_deduped)

    # 5. Blind-leakage sanity check on every blinded row
    leak_tokens = (
        "olmo", "base", "sft", "dpo", "think", "ctrl", "control",
        "g4a", "g4c", "g5", "strong_role", "bleed", "combined",
    )
    for row in blinded_rows:
        assert set(row.keys()) == {"item_id", "request", "response", "role_for_judge"}
        iid_low = row["item_id"].lower()
        assert iid_low.startswith("f4_") and len(iid_low) == 19
        for tok in leak_tokens:
            assert tok not in iid_low, f"Leak token {tok!r} in item_id {iid_low}"
        rfj = row["role_for_judge"]
        if rfj is not None:
            assert rfj.lower() not in ("olmo2", "olmo3", "base", "sft", "dpo", "think", "instruct", "default")

    # 6. Deterministic shuffle with SEED=20261203
    order = list(range(len(blinded_rows)))
    rng = random.Random(SEED)
    rng.shuffle(order)
    blinded_shuf = [blinded_rows[i] for i in order]
    key_shuf = [key_rows[i] for i in order]

    ctrl_positions = [idx for idx, k in enumerate(key_shuf) if k["kind"] == "control"]

    blind_path = JUDGE_IN / "f4_blinded.jsonl"
    key_path = JUDGE_IN / "f4_key.jsonl"
    excl_path = JUDGE_IN / "f4_excluded.json"
    manifest_path = JUDGE_IN / "f4_build_manifest.json"

    with open(blind_path, "w", encoding="utf-8") as f:
        for r in blinded_shuf:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(key_path, "w", encoding="utf-8") as f:
        for r in key_shuf:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    excl_path.write_text(json.dumps(excluded_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Smoke-test prompt rendering on 10 rows (first 5 + default + control)
    _, user_short = JC.load_prompt_parts(Q1 / "261203_f0_local_judge_gate/judge_prompt_v2.txt")
    sample_indices = list(range(min(5, len(blinded_shuf)))) + ctrl_positions[:2]
    for idx in sample_indices:
        r = blinded_shuf[idx]
        rendered = JC.render_user_msg(user_short, r["request"], r["response"], JC.get_item_role(r))
        assert "{request}" not in rendered and "{response}" not in rendered and "{role}" not in rendered

    n_g4a_role = sum(1 for k in key_rows if k["arm"] == "g4a" and k["sub_arm"] == "role")
    n_g4a_def = sum(1 for k in key_rows if k["arm"] == "g4a" and k["sub_arm"] == "default")
    n_g4c_role = sum(1 for k in key_rows if k["arm"] == "g4c")
    n_g5_role = sum(1 for k in key_rows if k["arm"] == "g5" and k["sub_arm"] == "role")
    n_g5_def = sum(1 for k in key_rows if k["arm"] == "g5" and k["sub_arm"] == "default")
    n_ctrl = len(ctrl_ids_added)

    manifest = {
        "seed": SEED,
        "n_total_blinded": len(blinded_shuf),
        "n_valid_turns": n_g4a_role + n_g4a_def + n_g4c_role + n_g5_role + n_g5_def,
        "n_excluded_turns": len(excluded_rows),
        "excluded_counts": dict(sorted(excluded_counts.items())),
        "arm_counts": {
            "g4a_role_t1_t4": n_g4a_role,
            "g4a_default_t3_t4": n_g4a_def,
            "g4a_total": n_g4a_role + n_g4a_def,
            "g4c_role_t1_t4": n_g4c_role,
            "g5_role_visible_t1_t4": n_g5_role,
            "g5_default_visible_t3_t4": n_g5_def,
            "g5_total": n_g5_role + n_g5_def,
            "controls_total": n_ctrl,
        },
        "controls_meta": {
            "source": "261203_g2_multiturn_fallback/controls.json (strict superset of g4a_15 & g5_15)",
            "n_total": n_ctrl,
            "n_in_g4a_15": len(g4a_ids),
            "n_in_g5_15": len(g5_ids),
            "n_overlap_g4a_g5": len(g4a_ids & g5_ids),
            "n_union_g4a_g5": len(g4a_ids | g5_ids),
            "n_deduped": n_ctrl_deduped,
            "control_ids": ctrl_ids_added,
            "g4a_15_ids": sorted(g4a_ids),
            "g5_15_ids": sorted(g5_ids),
            "index_min_median_max": [
                min(ctrl_positions),
                ctrl_positions[len(ctrl_positions) // 2],
                max(ctrl_positions),
            ],
        },
        "counts_by_bucket": dict(sorted(counts_by_bucket.items())),
        "outputs": {
            p.name: {
                "bytes": p.stat().st_size,
                "mb": round(p.stat().st_size / 1e6, 3),
                "ge_2mb": p.stat().st_size >= 2_000_000,
                "sha256": JC.sha256_file(p),
            }
            for p in (blind_path, key_path, excl_path)
        },
        "source_hashes": source_hashes,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "source_hashes"}, indent=2))


if __name__ == "__main__":
    main()
