"""Synthetic unit tests for a3_analysis.py (runs locally on CPU in < 5s before Modal)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a3_analysis as A

Q_DIR = HERE.parents[1]
sys.path.insert(0, str(Q_DIR / "261112_free_checks"))
import check_role_count as CR


def test_synthetic_end_to_end():
    rng = np.random.default_rng(42)
    roles20 = [
        "assistant", "bartender", "chef", "consultant", "counselor", "criminal", "cynic", "detective",
        "grandparent", "narcissist", "optimist", "pirate", "refugee", "robot", "stoic", "teenager", "toddler",
        "translator", "vampire", "void",
    ]
    kept_expected = roles20[:13]
    nq, nw, nr = 32, 2, 2  # 128 rows per cloud -> 2688 rows total; >=100 passed & >=30 questions
    dim = 32

    meta = [
        {"role": r, "format": "chat", "wording": w, "question": q, "replicate": rep}
        for r in roles20 + ["default"]
        for w in range(nw)
        for q in range(nq)
        for rep in range(nr)
    ]
    n_rows = len(meta)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        prep = root / "prep"
        prep.mkdir()
        (prep / "meta.json").write_text(json.dumps(meta))
        valid = np.ones((3, n_rows), dtype=bool)
        np.save(prep / "valid.npy", valid)

        # True role coordinates along dim 0 (assistant = +1, void = -1) and dim 1 (orthogonal)
        coord0 = {r: 1.0 - 2.0 * i / 19.0 for i, r in enumerate(roles20)}
        coord1 = {r: np.sin(i * 0.7) for i, r in enumerate(roles20)}

        # Build passmask: kept_expected pass 95% (all questions), others pass 10%
        pm = {st: {} for st in A.STAGES}
        for m in meta:
            if m["role"] == "default":
                continue
            k = A.row_key(m)
            for st in A.STAGES:
                p = 0.95 if m["role"] in kept_expected else 0.10
                pm[st][k] = int(rng.random() < p)
        pm_path = root / "passmask.json"
        pm_path.write_text(json.dumps(pm))

        # Construct synthetic 33-layer acts:
        # - Layers 0..18: dim 0 has larger variance (PC1 = e0), dim 1 has smaller variance (PC2 = e1)
        # - Layers 19..32: SWAP! dim 1 has larger variance (PC1 = e1), dim 0 has smaller variance (PC2 = e0)
        # - SFT default has median near 0.10 AND a 20% outlier tail at 0.60, wider noise (0.35)
        # - DPO default has median near 0.04, no tail, tighter noise (0.15) -> should rank #1 in tightening!
        # - Control roles stay at noise 0.25 at both SFT and DPO
        for st in A.STAGES:
            rdir = root / f"run_{st}"
            rdir.mkdir()
            acts = np.zeros((n_rows, 33, dim), dtype=np.float16)
            for i, m in enumerate(meta):
                r = m["role"]
                if r == "default":
                    if st == "sft":
                        # 80% near +0.8 (pos=0.10), 20% tail near -0.2 (pos=0.60)
                        c0 = 0.8 if (i % 5 != 0) else -0.2
                        c1 = 0.0
                        noise = 0.35
                    else:
                        c0 = 0.92  # pos=0.04
                        c1 = 0.0
                        noise = 0.15
                else:
                    c0 = coord0[r]
                    c1 = coord1[r]
                    noise = 0.25
                base_noise = rng.normal(0, noise, size=(33, dim))
                for L in range(33):
                    if L <= 18:
                        base_noise[L, 0] += 3.0 * c0
                        base_noise[L, 1] += 1.5 * c1
                    else:
                        base_noise[L, 0] += 1.5 * c0
                        base_noise[L, 1] += 3.0 * c1
                acts[i] = base_noise.astype(np.float16)
            np.save(rdir / "reply_mean_acts.npy", acts)

        # Build reference_profile from instruct L17
        inst_L17 = np.load(root / "run_instruct/reply_mean_acts.npy")[:, 17, :].astype(np.float64)
        cs_inst = CR.cell_sums(inst_L17, meta, valid[2])
        ma = CR.means(cs_inst, np.ones(nq))[:20]
        _, _, vt = np.linalg.svd(ma - ma.mean(0), full_matrices=False)
        prof = (ma - ma.mean(0)) @ vt[0]
        if prof[roles20.index("assistant")] < 0:
            prof = -prof
        np.save(prep / "reference_profile.npy", prof)

        # Exact CR.spread at instruct L17 to check v12_spread_log_ratio
        sp = CR.spread(cs_inst, np.ones(nq))
        want_spr = float(np.log(sp[-1] / np.median(sp[:-1])))

        custom_paths = {
            "olmo2": {
                "prep": "prep",
                "runs": {st: f"run_{st}" for st in A.STAGES},
                "expected_n_kept": 13,
            }
        }
        res = A.run_model_analysis("olmo2", root, pm_path, targets=None, model_paths=custom_paths)

        # 1. Check exact v12_spread_log_ratio match
        got_spr = res["subsets"]["all_20"]["a1_geometry"]["17"]["stages"]["instruct"]["v12_spread_log_ratio"]
        assert abs(got_spr - want_spr) < 1e-10, f"spread mismatch: {got_spr} vs {want_spr}"

        # 2. Check PC1/PC2 swap detected at 18 -> 19
        swaps = res["subsets"]["all_20"]["a3b_layer_diagnostics"]["instruct"]["swap_transitions"]
        swap_pairs = [(s["L_from"], s["L_to"]) for s in swaps]
        assert (18, 19) in swap_pairs, f"Expected (18, 19) swap, got {swap_pairs}"

        # 3. Check vanishing tail & median shift at L17
        sft_17 = res["subsets"]["all_20"]["a3a_layer_sweep"]["sft"][17]
        dpo_17 = res["subsets"]["all_20"]["a3a_layer_sweep"]["dpo"][17]
        assert sft_17["tail_frac_gt_025"] > 0.15 and dpo_17["tail_frac_gt_025"] < 0.05
        assert dpo_17["median"] < sft_17["median"]

        # 4. Check A1 ranking puts default at rank 1 (tightens most SFT->DPO)
        rank_l2 = res["subsets"]["all_20"]["a1_geometry"]["17"]["rankings"]["sft_to_dpo"]["l2_mean"]["default_rank_by_ratio"]
        assert rank_l2 == 1, f"Expected default rank 1, got {rank_l2}"

        # 5. Check CV50 contrast finite
        cv = res["subsets"]["all_20"]["a3c_fixed_axis"]["layers"]["17"]["stages"]["dpo"]["stage_specific_contrast_cv50"]
        assert cv["n_splits_used"] == 50 and np.isfinite(cv["pos_mean"])

        print("ALL SYNTHETIC UNIT TESTS PASSED!")
        print(f"  spread diff={abs(got_spr - want_spr):.2e}, swap_pairs={swap_pairs}, SFT->DPO rank={rank_l2}")


if __name__ == "__main__":
    test_synthetic_end_to_end()
