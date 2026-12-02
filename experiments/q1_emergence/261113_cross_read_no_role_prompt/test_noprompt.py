"""CPU tests for the no-role-prompt read's own logic: the prompt swap, the smoke sample and the reading.

    .venv/bin/python -m pytest experiments/q1_emergence/261113_cross_read_no_role_prompt/test_noprompt.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


N = load("noprompt_read")
A = load("noprompt_analysis")
X = A.cross()


def row(role, wording, question, prompt, kept, valid=True):
    return dict(role=role, wording=wording, question=question, prompt_ids=prompt, kept_ids=kept,
                span=[len(prompt), len(prompt) + len(kept)], valid=valid)


def grid():
    return [row("default", 0, 10, [1, 5, 6], [7, 8]), row("default", 1, 10, [1, 2, 9, 5, 6], [7]),
            row("pirate", 0, 10, [1, 2, 3, 4, 5, 6], [8, 8, 8]), row("default", 0, 18, [1, 5, 9], [4]),
            row("pirate", 3, 18, [1, 2, 3, 5, 9], [2, 2])]


def test_every_row_gets_the_default_prompt_of_its_question():
    rows, base = N.strip_role_prompt(grid())
    assert base == {10: [1, 5, 6], 18: [1, 5, 9]}
    assert [r["prompt_ids"] for r in rows] == [[1, 5, 6], [1, 5, 6], [1, 5, 6], [1, 5, 9], [1, 5, 9]]
    assert [r["span"] for r in rows] == [[3, 5], [3, 4], [3, 6], [3, 4], [3, 5]]
    assert [r["kept_ids"] for r in rows] == [r["kept_ids"] for r in grid()]


def test_unchanged_rows_keep_their_input():
    before = grid()
    after, _ = N.strip_role_prompt(before)
    for b, a in zip(before, after):
        assert N.is_unchanged(b) == (b["prompt_ids"] == a["prompt_ids"] and b["span"] == a["span"])


def test_a_missing_or_double_default_prompt_is_an_error():
    with pytest.raises(ValueError):
        N.strip_role_prompt([r for r in grid() if not (N.is_unchanged(r) and r["question"] == 18)])
    with pytest.raises(ValueError):
        N.strip_role_prompt(grid() + [row("default", 0, 10, [1, 5, 7], [3])])


def test_the_smoke_sample_holds_unchanged_rows():
    rows = [row("default" if i % 7 == 0 else "pirate", 0, 10, [1, 5, 6], [7]) for i in range(700)]
    sel = N.smoke_selection(rows, 64)
    assert sel == sorted(set(sel)) and 64 <= len(sel) <= 64 + N.SMOKE_UNCHANGED
    assert sum(N.is_unchanged(rows[i]) for i in sel) >= N.SMOKE_UNCHANGED


def test_readings():
    assert A.reading([0.010, 0.020], [-0.002, 0.004]) == "the reader effect does not need the role prompt"
    assert A.reading([0.002, 0.008], [0.008, 0.016]) == "part of the reader effect needs the role prompt"
    assert A.reading([-0.002, 0.004], [0.010, 0.020]) == "the reader effect needs the role prompt"
    assert A.reading([-0.002, 0.004], [-0.001, 0.020]) == "not resolved"
    assert A.reading([-0.010, -0.002], [0.020, 0.030]) == "reversed"


def cells(writer_sft, writer_dpo, reader_sft, reader_dpo, noise, seed, n=4000):
    rng = np.random.default_rng(seed)
    w, r = dict(sft=writer_sft, dpo=writer_dpo), dict(sft=reader_sft, dpo=reader_dpo)
    points = {c: w[wr] + r[rd] for c, (wr, rd) in X.CELLS.items()}
    return points, {c: points[c] + noise * rng.standard_normal(n) for c in X.CELLS}


def test_a_reader_effect_that_goes_away_reads_as_needs_the_role_prompt():
    p1, d1 = cells(0.07, 0.02, 0.019, 0.0, 0.002, 1)   # with the role prompt
    p0, d0 = cells(0.07, 0.02, 0.0, 0.0, 0.002, 2)     # without it
    t = A.compare(X, p0, d0, p1, d1)
    assert t["reading"] == "the reader effect needs the role prompt"
    assert np.isclose(t["reader"]["difference"]["point"], 0.019)


def test_a_reader_effect_that_stays_reads_as_does_not_need_the_role_prompt():
    p1, d1 = cells(0.07, 0.02, 0.019, 0.0, 0.002, 1)
    p0, d0 = cells(0.07, 0.02, 0.019, 0.0, 0.002, 2)
    assert A.compare(X, p0, d0, p1, d1)["reading"] == "the reader effect does not need the role prompt"
