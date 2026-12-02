"""Scratch simulation, raw output: per simulated dataset, the map r and the production map_boot draws."""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import coverage_sim as C
from joblib import Parallel, delayed
if __name__ == "__main__":
    n_data, n_boot, jobs, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    for s in [float(x) for x in sys.argv[5:]]:
        res = Parallel(n_jobs=jobs)(delayed(C.one_dataset)(k, s, n_boot) for k in range(n_data))
        np.savez(f"{out}/sim_s{s}.npz", r=np.array([r for r, _ in res]), draws=np.stack([b for _, b in res]), strength=s)
        print("done", s, "mean r", float(np.mean([r for r, _ in res])), flush=True)
