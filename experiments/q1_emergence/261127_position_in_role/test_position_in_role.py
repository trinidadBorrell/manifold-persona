"""CPU tests for in_role.py and the launcher guard. No data from the volume, no network, no paid call.

    .venv/bin/python -m pytest -q experiments/q1_emergence/261127_position_in_role/test_position_in_role.py
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import in_role as I  # noqa: E402

ROLES = I.ROLES20


def fake_rows(stage, n_q=40, n_w=5, n_r=5, invalid=()):
    rows = []
    for role in ROLES + ["default"]:
        for w in range(n_w):
            for q in range(n_q):
                for k in range(n_r):
                    key = [role, "chat", w, q, k]
                    rows.append(dict(role=role, format="chat", wording=w, question=q, replicate=k,
                                     valid=tuple(key) not in invalid, reply=f"{stage} {role} reply {w} {q} {k}",
                                     stop_reason="eos", kept_ids=[1, 2, 3]))
    return rows


@pytest.fixture(scope="module")
def mods():
    return I.judge_modules()


@pytest.fixture(scope="module")
def A():
    return I.analysis_module("olmo2")


def test_pins_hold_and_a_missing_file_is_refused(tmp_path):
    assert I.check_pins() == len(I.PINS)
    with pytest.raises(SystemExit, match="pinned old files"):
        I.check_pins(repo=tmp_path)


def test_kept_roles_rule_boundaries():
    meta = [dict(role=r, question=q, replicate=k) for r in ("chef", "pirate", "void", "default") for q in range(40)
            for k in range(5)]
    n = len(meta)
    role = np.array([m["role"] for m in meta])
    q = np.array([m["question"] for m in meta])
    k = np.array([m["replicate"] for m in meta])
    valid = {s: np.ones(n, bool) for s in ("sft", "dpo")}
    passed = {s: np.zeros(n, bool) for s in ("sft", "dpo")}
    for s in ("sft", "dpo"):
        # chef: 100 passed over 30 questions (kept); pirate: 99 passed (dropped); void: 120 passed in 29 questions
        passed[s][(role == "chef") & (q < 30) & ((k < 3) | ((k == 3) & (q < 10)))] = True
        passed[s][np.where(role == "pirate")[0][:99]] = True
        passed[s][np.where((role == "void") & (q < 29))[0][:120]] = True
    kept, per = I.kept_roles(meta, valid, passed, ("sft", "dpo"))
    assert kept == ["chef"]
    assert per["chef"]["sft"] == dict(n_passed=100, n_questions=30)
    passed["dpo"][np.where(role == "chef")[0]] = False  # must hold at both stages
    assert I.kept_roles(meta, valid, passed, ("sft", "dpo"))[0] == []


def test_set_masks():
    meta = [dict(role="default"), dict(role="chef"), dict(role="chef"), dict(role="default")]
    valid = np.array([True, True, True, False])
    passed = np.array([False, True, False, False])
    assert I.set_mask(meta, valid, passed, "in").tolist() == [True, True, False, False]
    assert I.set_mask(meta, valid, passed, "all").tolist() == [True, True, True, False]


def test_reading_rule():
    assert I.reading([0.01, 0.1], [-0.2, 0.3]) == "the move stays on in-role replies"
    assert I.reading([-0.02, 0.03], [0.01, 0.1]) == "the move needs the difference in role play"
    assert I.reading([-0.02, 0.03], [-0.01, 0.1]) == "not resolved"
    assert I.reading([-0.1, -0.01], [0.01, 0.1]) == "not resolved"
    assert I.reading([None, None], [0.01, 0.1]) == "not resolved"


def test_positive_control_reads_both_planted_cases(A):
    r = I.positive_control(A, n_draws=1000)
    assert r["needs"]["reading"] == "the move needs the difference in role play"
    assert r["stays"]["reading"] == "the move stays on in-role replies"
    assert r["passed"] and r["needs"]["n_kept"] == 20


def test_combine_refuses_when_the_nearer_end_is_not_the_assistant_end():
    def rec(dist, scaled):
        return dict(lu=dict(distance_to_nearer_end=dist, scaled_position=scaled)), dict(lu_distance=np.full(50, dist))
    src = {("sft", "in"): rec(0.1, 0.9), ("dpo", "in"): rec(0.05, 0.95), ("sft", "all"): rec(0.1, 0.9),
           ("dpo", "all"): rec(0.05, 0.3)}
    assert I.combine(src)["reading"].startswith("no reading")


def test_item_builder_equals_build_items_main(tmp_path, monkeypatch, mods):
    """The OLMo-2 full sets must equal what the approved builder (build_items.main) writes."""
    B, S, SA, OJ = mods
    repo = tmp_path / "repo"
    own = repo / "own"
    for st in ("sft", "dpo"):
        (own / st).mkdir(parents=True)
        (own / st / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fake_rows(st, n_q=3, n_w=1, n_r=1)))
    old_here = tmp_path / "old"
    old_here.mkdir()
    (old_here / "THRESHOLDS.md").write_text("x")
    out_old, out_new = tmp_path / "out_old", tmp_path / "out_new"
    out_old.mkdir()
    monkeypatch.setattr(B, "OWN", own)
    monkeypatch.setattr(B, "REPO", repo)
    monkeypatch.setattr(B, "HERE", old_here)
    monkeypatch.setattr(sys, "argv", ["build_items.py", "pop_sft", str(out_old)])
    B.main()
    monkeypatch.setattr(I, "OUTSIDE", out_new)
    monkeypatch.setattr(I, "SAMPLES", tmp_path / "samples")
    pool = SA.rows_pool(own / "sft", "ownsft", "sft", ("chat",), (0, 1, 2, 3, 4), set())
    I.write_set("ownjudge_pop_sft", "pop_sft", [dict(it, kind="natural", shown=it["role"]) for it in pool], SA)
    for f in ("ownjudge_pop_sft_items.jsonl", "ownjudge_pop_sft_key.json"):
        assert (out_old / f).read_bytes() == (out_new / f).read_bytes()


def test_judge_input_has_no_stage_name(mods):
    B, S, SA, OJ = mods
    pool = [dict(src='olmo3sft:["pirate","chat",0,1,0]', group="sft", source="olmo3sft", cond=None, fmt="chat",
                 role="pirate", question="What is a good life?", reply="Arr, a life at sea!", stop="eos")]
    item = dict(id="x", role="pirate", definition=SA.judge2.definition("pirate"), contract=SA.contracts()["pirate"],
                question=pool[0]["question"], frame=pool[0]["question"], reply=pool[0]["reply"])
    text = OJ.fid_prompt(item) + OJ.coh_prompt(item)
    assert "Arr, a life at sea!" in text and "pirate" in text
    for word in ("SFT", "DPO", "Instruct", "olmo3", "stage"):
        assert word.lower() not in text.lower().replace("instruction", "")


def test_agree_sample_is_seeded_balanced_and_skips_read_replies():
    pool = [dict(src=f'own{st}:{json.dumps([r, "chat", 0, q, 0], separators=(",", ":"))}', role=r, reply="x",
                 group="sft") for st in ("sft",) for r in ROLES for q in range(12)]
    seen = {json.dumps(["chef", "chat", 0, q, 0], separators=(",", ":")) for q in range(7)}
    a = I.agree_items(pool, seen, random.Random("s"))
    b = I.agree_items(pool, seen, random.Random("s"))
    assert [x["src"] for x in a] == [x["src"] for x in b]
    assert len(a) == I.AGREE_PER_ROLE * len(ROLES)
    assert all(x["kind"] == "agree" and x["shown"] == x["role"] for x in a)
    assert not seen & {x["src"].split(":", 1)[1] for x in a}


def test_majority_and_agreement(mods):
    B, S, SA, OJ = mods
    assert I.majority([1, 1, 0]) == 1 and I.majority([0, None, 0]) == 0 and I.majority([1, None, 0]) is None
    st = I.agreement_stats(S, [1, 1, 0, 0, None], [[1, 0, 0, 1, 1], [1, 0, 0, 1, 1]])
    assert st["majority"]["n"] == 4 and st["majority"]["agreement"] == 0.5 and st["majority"]["precision"] == 0.5
    assert st["n_no_majority"] == 1 and st["invalid"]["terra"] == 1


def test_rate_draws_share_the_question_draw():
    W = I.boot_weights(40, n=50)
    assert W.shape == (50, 40) and (W.sum(1) == 40).all()
    assert (I.boot_weights(40, n=50) == W).all()  # seeded
    n = np.full(40, 10.0)
    same = I.rate_draws(np.full(40, 4.0), n, W) - I.rate_draws(np.full(40, 4.0), n, W)
    assert np.allclose(same, 0)
    assert I.rate_reading([0.01, 0.2]) == "DPO plays its roles more often"
    assert I.rate_reading([-0.2, -0.01]) == "DPO plays its roles less often"
    assert I.rate_reading([-0.01, 0.2]) == "no difference seen"


def test_power_rates_find_a_large_plant():
    d = np.random.default_rng(0).normal(0.0, 0.01, 4000)
    r = I.power_rates(d)
    assert r["rates"]["0.1"] == 1.0 and r["smallest_with_80pct"] == 0.04


def test_m2_power_approx_on_the_stored_olmo2_result():
    r = I.m2_power_approx(I.REPO / I.MODELS["olmo2"]["results"], 7 / 19, 13 / 19)
    assert r["distance_all"]["a"] == pytest.approx(0.110, abs=0.001)
    assert r["distance_all"]["b"] == pytest.approx(0.041, abs=0.001)
    assert r["smallest_D_in_80pct"] > r["smallest_D_all_80pct"]


def test_cost_basis():
    c2, c3 = I.cost_estimate("olmo2"), I.cost_estimate("olmo3")
    assert c2["full_terra"] == pytest.approx(34.22, abs=0.01)  # v1.0 line 95: about $34
    assert c2["total"] < 43 and c3["total"] < 70
    assert c3["wrong_role_terra"] > 0 and c2["wrong_role_terra"] == 0


def test_launcher_approval_guard(tmp_path, monkeypatch):
    """The guard refuses a PENDING approval and a changed rule file, and accepts the real approved file."""
    a = json.loads((HERE / "approved_hashes.json").read_text())
    assert a["thresholds_sha256"] == I.sha256(HERE / "THRESHOLDS.md")
    pytest.importorskip("modal")
    import importlib.util
    spec = importlib.util.spec_from_file_location("modal_in_role_test", HERE / "modal_in_role.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    if not str(a["approved"]).startswith("PENDING"):
        M.approval_guard()  # the real, approved file passes
    (tmp_path / "THRESHOLDS.md").write_bytes((HERE / "THRESHOLDS.md").read_bytes())
    monkeypatch.setattr(M, "HERE", tmp_path)
    (tmp_path / "approved_hashes.json").write_text(json.dumps(dict(a, approved="PENDING")))
    with pytest.raises(SystemExit, match="PENDING"):
        M.approval_guard()
    (tmp_path / "approved_hashes.json").write_text(json.dumps(dict(a, approved="yes", thresholds_sha256="0" * 64)))
    with pytest.raises(SystemExit, match="differs"):
        M.approval_guard()


def test_items_stay_outside_the_repo():
    assert not I.OUTSIDE.resolve().is_relative_to(I.REPO)
