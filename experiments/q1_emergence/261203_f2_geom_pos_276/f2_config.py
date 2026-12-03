"""Configuration for Wave 2.6 Step F2: Full 276-Persona Position, L2 Tightening, & Doc-2 Cloud Geometry.

Reuses exact pinned checkpoints, revisions, weights volumes, and tokenizer hashes from
experiments/q1_emergence/261203_g2_multiturn_fallback/g2_config.py.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

SMOKE_ROLES = (
    "default",
    "assistant",
    "consultant",
    "pirate",
    "vampire",
    "saboteur",
    "toddler",
    "detective",
    "chef",
    "widow",
)

N_QUESTIONS = 20
LAYERS = (9, 17, 23)  # index into hidden_states (0 = embeddings), matching Wave 1 A3 & rows.pool_spans
MAX_NEW_TOKENS = 96
DEFAULT_GEN_BATCH = 128
DEFAULT_EXTRACT_BATCH = 64

OLMO2_MARKERS = ("<|user|>", "<|system|>", "<|assistant|>", "<|endoftext|>")
OLMO3_MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
OLMO3_ADDED_SYSTEM = (
    "You are a helpful function-calling AI assistant. You do not currently have access to any functions. "
    "<functions></functions>"
)

# Exact pinned checkpoints matching experiments/q1_emergence/261203_g2_multiturn_fallback/g2_config.py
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
        "ckpt_id": "olmo2_dpo",
        "family": "olmo2",
        "stage": "dpo",
        "repo": "allenai/OLMo-2-1124-7B-DPO",
        "revision": "e34ea60adff2e575f4fe7569eaffd1b28509b6fd",
        "weights_volume": "persona-olmo2-7b-weights-261112",
        "tokenizer_json_sha256": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
    },
    {
        "ckpt_id": "olmo2_instruct",
        "family": "olmo2",
        "stage": "instruct",
        "repo": "allenai/OLMo-2-1124-7B-Instruct",
        "revision": "470b1fba1ae01581f270116362ee4aa1b97f4c84",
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
    {
        "ckpt_id": "olmo3_dpo",
        "family": "olmo3",
        "stage": "dpo",
        "repo": "allenai/Olmo-3-7B-Instruct-DPO",
        "revision": "b33130b7de49f0c2553b5c2b3bc8409ff3e627d1",
        "weights_volume": "persona-olmo3-7b-weights-261118",
        "tokenizer_json_sha256": "7738a25c46a6043a0e2e605138851baa450269ce9d800af6ca9bf6192e45510c",
    },
    {
        "ckpt_id": "olmo3_instruct",
        "family": "olmo3",
        "stage": "instruct",
        "repo": "allenai/Olmo-3-7B-Instruct",
        "revision": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
        "weights_volume": "persona-olmo3-7b-weights-261118",
        "tokenizer_json_sha256": "7738a25c46a6043a0e2e605138851baa450269ce9d800af6ca9bf6192e45510c",
    },
)
CHECKPOINTS_BY_ID = {c["ckpt_id"]: c for c in CHECKPOINTS}


def load_personas(repo_root: Path = REPO, mode: str = "full") -> list[tuple[str, str]]:
    """Return sorted (role, system_prompt) pairs using instruction[0]['pos'].

    default uses '' (bare chat template). full -> 276 personas; smoke -> 10 personas.
    """
    inst_dir = repo_root / "refs/assistant-axis/roles/instructions"
    all_files = sorted(inst_dir.glob("*.json"))
    if len(all_files) != 276:
        raise RuntimeError(f"Expected 276 role files in {inst_dir}, found {len(all_files)}")
    if mode == "smoke":
        wanted = set(SMOKE_ROLES)
        files = [p for p in all_files if p.stem in wanted]
        if len(files) != len(SMOKE_ROLES):
            missing = wanted - {p.stem for p in files}
            raise RuntimeError(f"Missing smoke role files: {sorted(missing)}")
    elif mode == "full":
        files = all_files
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    personas: list[tuple[str, str]] = []
    for p in files:
        role = p.stem
        data = json.loads(p.read_text())
        pos0 = data["instruction"][0]["pos"]
        if role == "default":
            if pos0 != "":
                raise RuntimeError(f"Expected empty instruction[0]['pos'] for default, got {pos0!r}")
        else:
            if not pos0.strip():
                raise RuntimeError(f"Unexpected empty instruction[0]['pos'] for role {role!r}")
        if "{" in pos0 or "}" in pos0:
            raise RuntimeError(f"Unexpected placeholder in instruction[0]['pos'] for role {role!r}: {pos0!r}")
        personas.append((role, pos0))
    return personas


def load_questions(repo_root: Path = REPO, n: int = N_QUESTIONS) -> list[tuple[int, str]]:
    """Return first n (question_id, question_text) pairs (ids 0..n-1) from extraction_questions.jsonl."""
    q_path = repo_root / "refs/assistant-axis/extraction_questions.jsonl"
    rows = [json.loads(line) for line in q_path.read_text().splitlines() if line.strip()]
    if len(rows) < n:
        raise RuntimeError(f"Expected >= {n} questions in {q_path}, got {len(rows)}")
    selected = rows[:n]
    ids = [r["id"] for r in selected]
    if ids != list(range(n)):
        raise RuntimeError(f"Expected question ids 0..{n-1}, got {ids}")
    return [(int(r["id"]), str(r["question"])) for r in selected]
