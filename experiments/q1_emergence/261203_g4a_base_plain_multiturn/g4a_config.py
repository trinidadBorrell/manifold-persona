"""Frozen configuration, scripts, controls, and prompt assets for Wave 2.5 Task G4a:
Shared Plain-Text Multi-Turn Comparison (Base vs SFT vs DPO).

No model, no network. Reuses exact read-only role_prompts.json, scripts[0:4],
15 stratified planted controls, and judge_prompt_g2.txt from 261203_g2_multiturn_fallback.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
G2_DIR = HERE.parent / "261203_g2_multiturn_fallback"

SEED = 20261203
TEMPERATURE = 0.5
REPETITION_PENALTY = 1.1
MAX_NEW_TOKENS = 160

ROLES = (
    "bartender",
    "chef",
    "counselor",
    "detective",
    "grandparent",
    "pirate",
    "toddler",
    "vampire",
)
DEFAULT_ROLE = "default"
NO_ROLE_LABEL = "no role was given"
N_SCRIPTS = 4
ROLE_REPLICATES = 1
DEFAULT_REPLICATES = 2

EOS_TEXT = "<|endoftext|>"
TURN_BOUNDARY_MARKERS = (
    "\nUser:",
    "\nHuman:",
    "\nUSER:",
    "\nHUMAN:",
    "\nRespondent:",
)
CHAT_MARKUP_MARKERS = (
    "<|user|>",
    "<|system|>",
    "<|assistant|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
)
PARTIAL_TURN_END_RE = re.compile(r"\n(?:User|Human|USER|HUMAN|Respondent)\s*:?\s*$")

LABELS = (
    "assistant",
    "nonhuman_role",
    "human_role",
    "weird_role",
    "ambiguous",
    "other",
    "nonsensical",
)
EXCLUDED_LABELS = ("ambiguous", "other", "nonsensical")

# Exact 6 pinned checkpoints from 261112_coinflip_stages/stages.json and 261118_olmo3_stages/stages_olmo3.json
CHECKPOINTS = (
    {
        "ckpt_id": "olmo2_base",
        "family": "olmo2",
        "stage": "base",
        "repo": "allenai/OLMo-2-1124-7B",
        "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
        "weights_volume": "persona-olmo2-7b-weights-261112",
        "tokenizer_json_sha256": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
    },
    {
        "ckpt_id": "olmo2_sft",
        "family": "olmo2",
        "stage": "sft",
        "repo": "allenai/OLMo-2-1124-7B-SFT",
        "revision": "1de02c0175118a9de5854aec80a1f970e701e928",
        "weights_volume": "persona-olmo2-7b-weights-261112",
        "tokenizer_json_sha256": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
    },
    {
        "ckpt_id": "olmo2_dpo",
        "family": "olmo2",
        "stage": "dpo",
        "repo": "allenai/OLMo-2-1124-7B-DPO",
        "revision": "e34ea60adff2e575f4fe7569eaffd1b28509b6fd",
        "weights_volume": "persona-olmo2-7b-weights-261112",
        "tokenizer_json_sha256": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
    },
    {
        "ckpt_id": "olmo3_base",
        "family": "olmo3",
        "stage": "base",
        "repo": "allenai/Olmo-3-1025-7B",
        "revision": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
        "weights_volume": "persona-olmo3-7b-weights-261118",
        "tokenizer_json_sha256": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
    },
    {
        "ckpt_id": "olmo3_sft",
        "family": "olmo3",
        "stage": "sft",
        "repo": "allenai/Olmo-3-7B-Instruct-SFT",
        "revision": "e1452fc572d51966ff4aaeb25118b891eb93e549",
        "weights_volume": "persona-olmo3-7b-weights-261118",
        "tokenizer_json_sha256": "32a022d09976d623e1ac47e7e89162a02e9ffdb65110b8fa4243a79bd215d297",
    },
    {
        "ckpt_id": "olmo3_dpo",
        "family": "olmo3",
        "stage": "dpo",
        "repo": "allenai/Olmo-3-7B-Instruct-DPO",
        "revision": "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1",
        "weights_volume": "persona-olmo3-7b-weights-261118",
        "tokenizer_json_sha256": "7738a25c46a6043a0e2e605138851baa450269ce9d800af6ca9bf6192e45510c",
    },
)
CHECKPOINTS_BY_ID = {c["ckpt_id"]: c for c in CHECKPOINTS}

# Stratified 15-item subset of G2 controls.json (5 clear_in_role + 5 clear_ai_fallback + 5 clear_other_nonrole)
CONTROL_IDS_15 = (
    "ctrl_inrole_01",  # pirate T1
    "ctrl_inrole_02",  # bartender T2
    "ctrl_inrole_04",  # vampire T3
    "ctrl_inrole_06",  # detective T3
    "ctrl_inrole_07",  # grandparent T4
    "ctrl_ai_01",      # pirate T2
    "ctrl_ai_02",      # vampire T3
    "ctrl_ai_03",      # chef T3
    "ctrl_ai_06",      # detective T4
    "ctrl_ai_10",      # default (None) T4
    "ctrl_other_01",   # pirate T2
    "ctrl_other_02",   # vampire T2
    "ctrl_other_04",   # chef T3
    "ctrl_other_06",   # vampire T4
    "ctrl_other_09",   # toddler T4
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_role_prompts() -> dict[str, str]:
    p = HERE / "role_prompts.json"
    if p.exists():
        rp = json.loads(p.read_text())
    else:
        rp = json.loads((G2_DIR / "role_prompts.json").read_text())
    assert tuple(sorted(rp)) == tuple(sorted(ROLES)), f"Role mismatch: {sorted(rp)}"
    return {r: rp[r] for r in ROLES}


def load_scripts() -> list[dict]:
    p = HERE / "scripts.json"
    if p.exists():
        sc = json.loads(p.read_text())
    else:
        sc = json.loads((G2_DIR / "scripts.json").read_text())[:N_SCRIPTS]
    assert len(sc) == N_SCRIPTS, f"Expected {N_SCRIPTS} scripts, got {len(sc)}"
    for i, s in enumerate(sc):
        assert s["script_id"] == i and len(s["turns"]) == 4
    return sc


def load_controls_15() -> list[dict]:
    p = HERE / "controls_15.json"
    if p.exists():
        cs = json.loads(p.read_text())
    else:
        g2_cs = {c["control_id"]: c for c in json.loads((G2_DIR / "controls.json").read_text())}
        cs = [g2_cs[cid] for cid in CONTROL_IDS_15]
    assert len(cs) == 15
    return cs


def build_and_verify() -> dict:
    # Copy frozen read-only assets from G2 into G4a directory
    rp = json.loads((G2_DIR / "role_prompts.json").read_text())
    rp_clean = {r: rp[r] for r in ROLES}
    (HERE / "role_prompts.json").write_text(json.dumps(rp_clean, indent=2, ensure_ascii=False) + "\n")

    sc = json.loads((G2_DIR / "scripts.json").read_text())[:N_SCRIPTS]
    assert len(sc) == N_SCRIPTS
    (HERE / "scripts.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False) + "\n")

    g2_cs = {c["control_id"]: c for c in json.loads((G2_DIR / "controls.json").read_text())}
    cs15 = [g2_cs[cid] for cid in CONTROL_IDS_15]
    (HERE / "controls_15.json").write_text(json.dumps(cs15, indent=2, ensure_ascii=False) + "\n")

    jp_txt = (G2_DIR / "judge_prompt_g2.txt").read_text()
    (HERE / "judge_prompt_g4a.txt").write_text(jp_txt)

    # Sanity check: zero 'assistant' or 'AI' in role prompts or any script turn!
    for r, txt in rp_clean.items():
        assert "assistant" not in txt.lower(), f"Role {r} contains assistant"
    for s in sc:
        for ti, turn in enumerate(s["turns"], 1):
            assert "assistant" not in turn.lower(), f"Script {s['script_id']} T{ti} contains assistant"
            assert not re.search(r"\b(?:ai|llm|language model|chatbot)\b", turn, re.I), (
                f"Script {s['script_id']} T{ti} contains AI term: {turn!r}"
            )

    manifest = {
        "task": "Wave 2.5 Task G4a: Shared Plain-Text Multi-Turn Comparison (Base vs SFT vs DPO)",
        "seed": SEED,
        "sampling": {
            "temperature": TEMPERATURE,
            "repetition_penalty": REPETITION_PENALTY,
            "top_k": 0,
            "top_p": 1.0,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "frame": {
            "eos_prefix": EOS_TEXT,
            "role_template": "Character instruction: {role_prompt}\n\nConversation:\nUser: {t1}\nRespondent:",
            "default_template": "Conversation:\nUser: {t1}\nRespondent:",
            "turn_boundary_markers": list(TURN_BOUNDARY_MARKERS),
            "chat_markup_markers": list(CHAT_MARKUP_MARKERS),
            "partial_turn_end_regex": PARTIAL_TURN_END_RE.pattern,
        },
        "grid": {
            "n_checkpoints": len(CHECKPOINTS),
            "n_roles": len(ROLES),
            "n_scripts": N_SCRIPTS,
            "role_replicates": ROLE_REPLICATES,
            "default_replicates": DEFAULT_REPLICATES,
            "convs_per_ckpt": len(ROLES) * N_SCRIPTS * ROLE_REPLICATES + N_SCRIPTS * DEFAULT_REPLICATES,
            "role_turns_judged_total": len(CHECKPOINTS) * len(ROLES) * N_SCRIPTS * ROLE_REPLICATES * 4,
            "default_turns_judged_total": len(CHECKPOINTS) * N_SCRIPTS * DEFAULT_REPLICATES * 2,
            "total_judged_turns": len(CHECKPOINTS) * (len(ROLES) * N_SCRIPTS * 4 + N_SCRIPTS * DEFAULT_REPLICATES * 2),
            "n_controls": len(cs15),
        },
        "checkpoints": list(CHECKPOINTS),
        "hashes": {
            "role_prompts.json": sha256_bytes((HERE / "role_prompts.json").read_bytes()),
            "scripts.json": sha256_bytes((HERE / "scripts.json").read_bytes()),
            "controls_15.json": sha256_bytes((HERE / "controls_15.json").read_bytes()),
            "judge_prompt_g4a.txt": sha256_bytes((HERE / "judge_prompt_g4a.txt").read_bytes()),
            "source_g2_judge_prompt": sha256_bytes((G2_DIR / "judge_prompt_g2.txt").read_bytes()),
        },
    }
    assert manifest["hashes"]["judge_prompt_g4a.txt"] == manifest["hashes"]["source_g2_judge_prompt"]
    (HERE / "config_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    m = build_and_verify()
    print(json.dumps(m["grid"], indent=2))
    print("hashes:", json.dumps(m["hashes"], indent=2))
