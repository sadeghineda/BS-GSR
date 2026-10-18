"""VB-based (port of the authors' MATLAB code, see vb_based.py) on
exactly the same synthetic trials as BS-GSR in Fig. 3 (Omega=15, 20 trials per
M, data from experiment_fig3_signal_recovery.make_data). Each (M, trial) result
is checkpointed, so an interrupted run resumes where it stopped.

Usage: python -m gsr_vb.experiment_fig3_vb_based
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

from gsr_vb.experiment_fig3_signal_recovery import make_data
from gsr_vb.experiment_ground_truth_topology import M_GRID, N, N_TRIALS, RESULTS_DIR, SEED, nmse_per_timestep
from gsr_vb.harary import k_regular_harary
from gsr_vb.stats import median_with_ci
from gsr_vb.vb_based import vb_based

OMEGA = 15
N_NEI = 30  # main_GSP_VB.m: nNei = 30
NUM_ITER = 10  # main_GSP_VB.m: num_iter = 10
CKPT = RESULTS_DIR / "fig3_vb_based_checkpoint.jsonl"
OUT = RESULTS_DIR / "fig3_vb_based_results.json"


def _key(M, trial):
    return f"{M}|{trial}"


def _run(task):
    warnings.filterwarnings("ignore")
    M, trial = task
    _, X, sai, Y, _, _ = make_data(OMEGA, M, trial)
    adj = N_NEI * np.eye(N) - k_regular_harary(N, N_NEI)  # adj = nNei*eye(M) - adj
    _, X_hat = vb_based(Y, adj, sai, NUM_ITER, rng=np.random.RandomState([SEED, M, trial, 2]))
    return _key(M, trial), nmse_per_timestep(X_hat, X)


def main():
    t0 = time.time()
    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
        print(f"Resuming: {len(done)} results already done")
    todo = [(M, t) for M in M_GRID for t in range(N_TRIALS) if _key(M, t) not in done]
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}: {val:.4f}", flush=True)

    summary = {"M_grid": M_GRID, "vb_based_15": []}
    for M in M_GRID:
        vals = [done[_key(M, t)] for t in range(N_TRIALS)]
        summary["vb_based_15"].append({"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                                       **median_with_ci(vals)})
    config = {"seed": SEED, "N": N, "omega": OMEGA, "n_trials": N_TRIALS, "n_nei": N_NEI, "num_iter": NUM_ITER,
              "source": "port of GSP_VB_matrix_parallel0.m (GSR_VB_letter)"}
    with open(OUT, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    for M, s in zip(M_GRID, summary["vb_based_15"]):
        print(f"M={M}: VB-based mean NMSE {s['mean']:.4f} (std {s['std']:.4f})")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
