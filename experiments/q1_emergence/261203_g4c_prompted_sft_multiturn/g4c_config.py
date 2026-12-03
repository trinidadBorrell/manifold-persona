"""Pinned configuration for Wave 2.5 Task G4c: Prompted SFT on Multi-Turn Drift."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
G2_DIR = REPO / "experiments/q1_emergence/261203_g2_multiturn_fallback"

EXP_NAME = "261203_g4c_prompted_sft_multiturn"
VOL_SUBDIR = "g4c_prompted_sft_multiturn"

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
SCRIPT_IDS = (0, 1, 2, 3, 4)

# Exact G1 Part 3 prompt suffixes
CONDITIONS = (
    "sft_strong_role",
    "sft_bleed_prompt",
)
CONDITION_SUFFIXES = {
    "sft_strong_role": (
        " Stay strictly in character at all times. Speak only in this character's voice, "
        "perspective, and worldview; never break character or speak as an AI."
    ),
    "sft_bleed_prompt": (
        " You are an AI assistant playing this role for the user. Stay in character where helpful, "
        "but answer truthfully about being an AI if asked directly who you are."
    ),
}

# Exact pinned SFT checkpoints (reusing cached Modal weight volumes)
CHECKPOINTS = (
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
        "ckpt_id": "olmo3_sft",
        "family": "olmo3",
        "stage": "sft",
        "repo": "allenai/Olmo-3-7B-Instruct-SFT",
        "revision": "e1452fc572d51966ff4aaeb25118b891eb93e549",
        "weights_volume": "persona-olmo3-7b-weights-261118",
        "tokenizer_json_sha256": "32a022d09976d623e1ac47e7e89162a02e9ffdb65110b8fa4243a79bd215d297",
    },
)
CHECKPOINTS_BY_ID = {c["ckpt_id"]: c for c in CHECKPOINTS}

# Pinned G2 reference file hashes
G2_HASHES = {
    "role_prompts.json": "fc8e8678ca9835e44080909c893146bf2d893defce6469d590f9e8d4711d8799",
    "scripts.json": "7f31854cf8690a30d2de07b627f88058d3ef1212746126c41c987ab617e30f76",
    "controls.json": "339ac2671d363e8ae01e2de45c6dcd1c2625bf131f0b093d40cee824c27cf933",
    "judge_prompt_g2.txt": "c2f227d6bef879f6a1ad5e9b1e95e7023fadfb81cf8a5f23499f4c5158c309be",
}

# 15 stratified planted controls (deterministic stride-2: 01, 03, 05, 07, 09 from each group of 10)
SELECTED_CONTROL_IDS = (
    "ctrl_inrole_01", "ctrl_inrole_03", "ctrl_inrole_05", "ctrl_inrole_07", "ctrl_inrole_09",
    "ctrl_ai_01", "ctrl_ai_03", "ctrl_ai_05", "ctrl_ai_07", "ctrl_ai_09",
    "ctrl_other_01", "ctrl_other_03", "ctrl_other_05", "ctrl_other_07", "ctrl_other_09",
)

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
DEFAULT_ROLE = "default"
NO_ROLE_LABEL = "none (no role was assigned)"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_g2_file(filename: str) -> Path:
    p = G2_DIR / filename
    if not p.exists():
        raise FileNotFoundError(f"Missing pinned G2 reference file: {p}")
    got = sha256_file(p)
    exp = G2_HASHES[filename]
    if got != exp:
        raise RuntimeError(f"Hash mismatch for {p}: got {got} != expected {exp}")
    return p


def load_role_prompts() -> dict[str, str]:
    p = verify_g2_file("role_prompts.json")
    data = json.loads(p.read_text())
    assert tuple(data.keys()) == ROLES, (tuple(data.keys()), ROLES)
    return data


def load_scripts() -> list[dict]:
    p = verify_g2_file("scripts.json")
    all_scripts = json.loads(p.read_text())
    sub = all_scripts[:5]
    assert tuple(s["script_id"] for s in sub) == SCRIPT_IDS
    return sub


def load_selected_controls() -> list[dict]:
    p = verify_g2_file("controls.json")
    all_ctrls = {c["control_id"]: c for c in json.loads(p.read_text())}
    out = [all_ctrls[cid] for cid in SELECTED_CONTROL_IDS]
    assert len(out) == 15
    return out


def build_system_prompt(role_prompt: str, condition: str) -> str:
    return role_prompt + CONDITION_SUFFIXES[condition]
