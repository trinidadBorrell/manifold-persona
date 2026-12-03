"""Unit tests for f2_analyze.py geometry, position, and L2 tightening primitives."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import f2_analyze as A
import f2_config as CFG


def test_config():
    p_full = CFG.load_personas(mode="full")
    p_smoke = CFG.load_personas(mode="smoke")
    qs = CFG.load_questions()
    assert len(p_full) == 276
    assert len(p_smoke) == 10
    assert len(qs) == 20
    assert dict(p_full)["default"] == ""
    assert all(s.strip() for r, s in p_full if r != "default")


def test_mst_tree_length():
    # Line of 20 unit-spaced points -> exact MST length = 19.0
    X = np.zeros((20, 3))
    X[:, 0] = np.arange(20, dtype=np.float64)
    D = A.pairwise_euclidean(X)
    assert abs(A.mst_tree_length(D) - 19.0) < 1e-12
    # Scaling linearity
    assert abs(A.mst_tree_length(3.5 * D) - 3.5 * 19.0) < 1e-10


def test_mle():
    rng = np.random.default_rng(42)
    X_low = rng.normal(size=(20, 2))
    X_high = rng.normal(size=(20, 40))
    D_low = A.pairwise_euclidean(X_low)
    D_high = A.pairwise_euclidean(X_high)
    lb_l, mg_l = A.levina_bickel_mle(D_low, 5)
    lb_h, mg_h = A.levina_bickel_mle(D_high, 5)
    assert lb_h > lb_l and mg_h > mg_l
    # Scale invariance
    lb_l2, mg_l2 = A.levina_bickel_mle(7.3 * D_low, 5)
    assert abs(lb_l - lb_l2) < 1e-10
    assert abs(mg_l - mg_l2) < 1e-10


def test_forman():
    # Regular simplex of 6 points -> K_6 with equal edge length w = sqrt(2) / r_rms
    X = np.eye(6, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    r_rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1))))
    D_u = A.pairwise_euclidean(Xc / r_rms)
    fc = A.forman_curvatures(D_u, k=5)
    # In K_6: deg=5, u1d = 4-5-5 = -6; 4 triangles per edge -> aug = -6 + 12 = +6; equal weights -> w1d = 2 - 4 - 4 = -6
    assert abs(fc["forman_u1d_k5"] - (-6.0)) < 1e-12
    assert abs(fc["forman_aug_k5"] - 6.0) < 1e-12
    assert abs(fc["forman_w1d_k5"] - (-6.0)) < 1e-12
    w_edge = float(D_u[0, 1])
    assert abs(fc["forman_wdist_k5"] - (-6.0 / w_edge)) < 1e-10


def test_linear_cka():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 15))
    # Random orthogonal matrix Q
    Q, _ = np.linalg.qr(rng.normal(size=(15, 15)))
    Y = 4.2 * (X @ Q) + rng.normal(size=(1, 15))
    cka, cka_deb = A.linear_cka(X, Y)
    assert abs(cka - 1.0) < 1e-12
    assert abs(cka_deb - 1.0) < 1e-10

    # Cross-check against feature-space formula ||Y^T X||_F^2 / (||X^T X||_F ||Y^T Y||_F)
    Z = rng.normal(size=(20, 15))
    Xc = X - X.mean(0, keepdims=True)
    Zc = Z - Z.mean(0, keepdims=True)
    expected = (np.linalg.norm(Zc.T @ Xc, "fro") ** 2) / (
        np.linalg.norm(Xc.T @ Xc, "fro") * np.linalg.norm(Zc.T @ Zc, "fro")
    )
    cka2, _ = A.linear_cka(X, Z)
    assert abs(cka2 - expected) < 1e-12


def test_part_b_and_part_c_planted():
    rng = np.random.default_rng(123)
    n_p, n_q, dim = 40, 20, 64
    personas = ["assistant", "default"] + [f"role_{i:02d}" for i in range(n_p - 2)]
    def_idx = personas.index("default")
    role_idxs = [i for i in range(n_p) if i != def_idx]
    roles = [personas[i] for i in role_idxs]
    asst_idx = roles.index("assistant")

    # Plant an axis along e_0: positive = Assistant; default at +5, assistant at +4.5, others linearly spaced to -5
    u_true = np.zeros(dim)
    u_true[0] = 1.0
    pos_vals = np.linspace(4.5, -5.0, len(role_idxs))
    q_shared = rng.normal(scale=1.0, size=(n_q, dim))
    A_sft = np.zeros((n_p, n_q, dim))
    A_dpo = np.zeros((n_p, n_q, dim))
    V = np.ones((n_p, n_q), dtype=bool)

    # Default cloud: stays scale 1.0 at SFT and 0.95 at DPO (tightens LESS than controls!)
    def_noise = rng.normal(scale=1.0, size=(n_q, dim))
    A_sft[def_idx] = 5.0 * u_true + q_shared + def_noise
    A_dpo[def_idx] = 5.0 * u_true + q_shared + 0.95 * def_noise

    for ri, pi in enumerate(role_idxs):
        # Roles closer to Assistant have SMALLER noise (so tree_length rho < 0 vs Assistant-pos!)
        # and MORE shared def_noise component (so CKA rho > 0 vs Assistant-pos!)
        frac_asst = (pos_vals[ri] + 5.0) / 9.5  # 0 (far) .. 1 (assistant)
        scale_sft = 2.0 - 1.2 * frac_asst
        mix_def = 0.8 * frac_asst
        indep = rng.normal(scale=1.0, size=(n_q, dim))
        cloud = scale_sft * ((1.0 - mix_def) * indep + mix_def * def_noise)
        A_sft[pi] = pos_vals[ri] * u_true + q_shared + cloud
        # Every control role tightens MORE than default (factor 0.60 vs default 0.95!)
        A_dpo[pi] = pos_vals[ri] * u_true + q_shared + 0.60 * cloud

    svd_sft = A.fit_role_pc1(A_sft[role_idxs].mean(axis=1), asst_idx)
    svd_dpo = A.fit_role_pc1(A_dpo[role_idxs].mean(axis=1), asst_idx)
    assert abs(A.safe_cos(svd_sft["pc1"], u_true)) > 0.98

    # Check Part B rank: default should rank 40/40 (tightens LEAST)
    u_lu_sft = A_sft[def_idx].mean(0) - svd_sft["c"]
    u_lu_sft /= np.linalg.norm(u_lu_sft)
    u_lu_dpo = A_dpo[def_idx].mean(0) - svd_dpo["c"]
    u_lu_dpo /= np.linalg.norm(u_lu_dpo)
    b_sft = A.compute_part_b_stage(A_sft, V, personas, role_idxs, def_idx, svd_sft["pc1"], svd_dpo["pc1"], 10.0, u_lu_sft, svd_sft["var_exp_pc1"])
    b_dpo = A.compute_part_b_stage(A_dpo, V, personas, role_idxs, def_idx, svd_dpo["pc1"], svd_dpo["pc1"], 10.0, u_lu_dpo, svd_dpo["var_exp_pc1"])
    ranked = A.summarize_part_b_rankings({"sft": b_sft, "dpo": b_dpo, "instruct": b_dpo}, personas)
    assert ranked["transitions"]["sft_to_dpo"]["l2_mean"]["default_rank_of_276"] == n_p
    assert ranked["transitions"]["sft_to_dpo"]["l2_mean"]["controls_tightening_more"] == n_p - 1

    # Check Part C planted correlations under both question_center=True and False
    proj = (A_sft[role_idxs].mean(axis=1) - svd_sft["c"]) @ svd_sft["pc1"]
    from scipy.stats import spearmanr
    for qcent, cka_thr in ((True, 0.70), (False, 0.85)):
        m_dict, g_meta = A.compute_cloud_geometry_metrics(A_sft, V, personas, def_idx, question_center=qcent, n_pcs=30)
        rho_tl = spearmanr(m_dict["tree_length"][role_idxs], proj).statistic
        rho_cka = spearmanr(m_dict["cka_default"][role_idxs], proj).statistic
        assert rho_tl < -0.8, f"qcent={qcent}: Expected negative tree_length rho, got {rho_tl}"
        assert rho_cka > cka_thr, f"qcent={qcent}: Expected positive CKA rho > {cka_thr}, got {rho_cka}"
        assert abs(m_dict["cka_default"][def_idx] - 1.0) < 1e-12
        print(f"Planted test qcent={qcent} OK: rho_tree={rho_tl:.3f}, rho_cka={rho_cka:.3f}, pca_var_exp={g_meta['pca_var_exp']:.3f}")


if __name__ == "__main__":
    test_config()
    test_mst_tree_length()
    test_mle()
    test_forman()
    test_linear_cka()
    test_part_b_and_part_c_planted()
    print("ALL F2 UNIT TESTS PASSED!")
