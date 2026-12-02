"""CPU tests for the cross-read's own logic: the effects, the readings and the finite-row rule.

    .venv/bin/python -m pytest experiments/q1_emergence/261113_cross_read/test_cross_read.py
"""
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = load("cross_analysis")
C = load("cross_read")


def cells(writer_sft, writer_dpo, reader_sft, reader_dpo, noise=0.0, n=4000, seed=0):
    """d(writer, reader) = a writer part + a reader part (+ noise), as draws."""
    rng = np.random.default_rng(seed)
    w, r = dict(sft=writer_sft, dpo=writer_dpo), dict(sft=reader_sft, dpo=reader_dpo)
    points = {c: w[wr] + r[rd] for c, (wr, rd) in X.CELLS.items()}
    return points, {c: points[c] + noise * rng.standard_normal(n) for c in X.CELLS}


def test_writer_plus_reader_is_the_own_difference():
    d = dict(SS=0.110, DS=0.050, SD=0.090, DD=0.041)
    e = X.effects(d)
    assert np.isclose(e["writer"] + e["reader"], d["SS"] - d["DD"])
    assert np.isclose(e["own"], d["SS"] - d["DD"])


def test_a_writer_only_difference_reads_as_writer():
    points, draws = cells(0.11, 0.04, 0.0, 0.0, noise=0.005)
    t = X.effect_table(points, draws)
    assert t["reading"] == "follows the writer"
    assert np.isclose(t["writer"]["point"], 0.07) and np.isclose(t["reader"]["point"], 0.0)


def test_a_reader_only_difference_reads_as_reader():
    points, draws = cells(0.0, 0.0, 0.11, 0.04, noise=0.005)
    t = X.effect_table(points, draws)
    assert t["reading"] == "follows the reader"
    assert np.isclose(t["reader"]["point"], 0.07) and np.isclose(t["writer"]["point"], 0.0)


def test_both_and_neither():
    points, draws = cells(0.08, 0.04, 0.05, 0.02, noise=0.005)
    assert X.effect_table(points, draws)["reading"] == "both"
    points, draws = cells(0.05, 0.05, 0.03, 0.03, noise=0.005)
    assert X.effect_table(points, draws)["reading"] == "not resolved"


def test_draws_that_are_not_finite_in_all_cells_are_dropped():
    points, draws = cells(0.11, 0.04, 0.0, 0.0, noise=0.005)
    draws["DS"][:100] = np.nan
    assert X.effect_table(points, draws)["n_draws"] == 3900


def test_jobs_cover_the_primary_cell_set():
    view, state, _ = X.PRIMARY
    assert {c for c, v, s in X.JOBS if (v, s) == (view, state)} == set(X.CELLS)
    assert X.CELLS == {"SS": ("sft", "sft"), "DS": ("dpo", "sft"), "SD": ("sft", "dpo"), "DD": ("dpo", "dpo")}


def test_expected_finite_rows():
    rows = [dict(valid=True, kept_ids=[1] * 20), dict(valid=True, kept_ids=[1] * 5), dict(valid=False, kept_ids=[1] * 30)]
    want = C.expected_finite(rows, 16)
    assert want["full"].tolist() == [True, True, False]
    assert want["first16"].tolist() == [True, False, False]
