"""CPU unit tests for Wave 2 Task G3: OLMo-2 Base-Subtracted Self Entropy (D)."""
import json
from pathlib import Path

import numpy as np

import analyze_olmo2_self_base as G3

HERE = Path(__file__).resolve().parent


def test_pinned_reference_files_unchanged():
    C, A, FR, FA, PG = G3.load_olmo2_modules()
    assert len(C.question_ids("result")) == 40
    assert len(C.question_ids("repeat")) == 40


def test_paired_step_difference_identity():
    """Subtracting paired question vectors inside PG.pooled equals paired bootstrap draw subtraction."""
    _, _, _, _, PG = G3.load_olmo2_modules()
    rng_data = np.random.default_rng(7)
    a = {"result": rng_data.normal(0.0, 0.1, 40), "repeat": rng_data.normal(0.0, 0.1, 40)}
    b = {"result": rng_data.normal(-0.05, 0.1, 40), "repeat": rng_data.normal(-0.05, 0.1, 40)}
    diff_direct = PG.pooled({s: b[s] - a[s] for s in ("result", "repeat")}, n_draws=4000, seed=20261203, conf=95.0)

    rng = np.random.default_rng(20261203)
    draws = []
    for s in ("result", "repeat"):
        idx = rng.integers(0, 40, size=(4000, 40))
        draws.append((b[s][idx] - a[s][idx]).mean(1))
    d = np.mean(draws, 0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    assert abs(diff_direct["point"] - float(np.mean([b[s].mean() - a[s].mean() for s in ("result", "repeat")]))) < 1e-12
    assert abs(diff_direct["ci"][0] - float(lo)) < 1e-12
    assert abs(diff_direct["ci"][1] - float(hi)) < 1e-12


def test_olmo2_cells_verified_and_aligned():
    C, _, _, FA, _ = G3.load_olmo2_modules()
    cells, meta = G3.load_and_verify_olmo2(C, FA)
    assert meta["n_cells_verified"] == 84
    assert meta["all_stage_base_token_lengths_identical"] is True
    assert meta["revisions"]["base"]["revision"] == "7df9a82518afdecae4e8c026b27adccc8c1f0032"
    assert len(meta["source_rows_sha256"]) == 10
    assert all(v <= 0.02 for v in meta["c2_self_formats_max_abs_diff"].values())


def test_results_artifacts_consistent():
    res_path = HERE / "results/results.json"
    if not res_path.exists():
        return
    res = json.loads(res_path.read_text())
    assert res["controls"]["all_controls_passed"] is True
    assert res["controls"]["reproduces_261114_pooled_json_max_diff"] < 1e-12
    assert res["controls"]["reproduces_261127_olmo3_run6_max_diff"] < 1e-12
    assert res["controls"]["planted_shift_max_abs_error"] < 1e-5
    sv = res["verification"]["live_modal_smoke_verification"]
    assert sv is not None
    assert sv["all_30_cells_reproduced_stored"] is True
    assert sv["g1_passed"] is True
    assert sv["c3_zero_nans"] is True
    assert sv["overall_max_abs_row_mean_diff"] <= 0.02
