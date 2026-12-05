"""Effect of the approximations in the edge update on a small graph
(Appendix A.8, Table 21).

Three edge updates within the same BS-GSR iteration, on the same data:
  plugin : the update of the paper (edge-factorized q(W), r_ij evaluated at
           the posterior means of the other weights)
  mf     : edge-factorized q(W) with the exact expectation of
           ln(1 + r_ij(W_-ij) w_ij) over the other weights (Monte Carlo with
           S = 256 graphs per iteration, gsr_vb.bsgsr_hmm logdet_mc)
  joint  : q(W) not factorized over the edges; mean of the joint graph factor
           by Metropolis sampling (5000 samples per iteration, joint_mcmc)
  joint2 : the same as joint with another seed, to measure the Monte Carlo
           noise of the reference

Data: connected Erdos-Renyi graphs with N = 6 vertices (edge probability 0.5,
weights uniform on [0.5, 1.5]), regime-switching signals as in Section 6.4.4
(band-limited with Omega = 3, amplitudes 1 and 3, A* = [0.9 0.1; 0.2 0.8]),
M = 4 sampled vertices, SNR ~6 dB, T in {20, 100}; (k_w, lambda_w) =
(0.5, 0.03), the values of the triangle check (experiment_triangle.py).
20 trials each.

Reported: pooled NMSE (all, sampled, hidden vertices; see nmse) of every variant, the relative
difference of the reconstructed signals and of the learned weights with
respect to the joint reference, and the same for joint2 (noise floor).

Usage: python -m gsr_vb.experiment_small_graph
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ground_truth_topology import RESULTS_DIR, SEED
from gsr_vb.experiment_hmm_temporal import A_TRUE, AMPLITUDES
from gsr_vb.stats import paired_test

N, M, OMEGA, SNR_DB = 6, 4, 3, 6.0
T_GRID = [20, 100]
N_TRIALS = 20
KW = {"k_w": 0.5, "lam_w": 0.03}
VARIANTS = {"plugin": {}, "mf": {"logdet_mc": 256}, "joint": {"joint_mcmc": 5000},
            "joint2": {"joint_mcmc": 5000}}
CKPT = RESULTS_DIR / "small_graph_checkpoint.jsonl"
OUT = RESULTS_DIR / "small_graph_results.json"


def make_data(T, trial):
    rng = np.random.RandomState([SEED, 101, T, trial])
    while True:
        A = np.triu(rng.rand(N, N) < 0.5, 1)
        W = A * rng.uniform(0.5, 1.5, (N, N))
        W = W + W.T
        L = np.diag(W.sum(axis=1)) - W
        if np.sum(np.linalg.eigvalsh(L) < 1e-9) == 1:
            break
    U = np.linalg.eigh(L)[1][:, :OMEGA]
    s = np.empty(T, int)
    s[0] = rng.rand() < A_TRUE[0, 1] / (A_TRUE[0, 1] + A_TRUE[1, 0])
    for t in range(1, T):
        s[t] = rng.rand() < A_TRUE[s[t - 1], 1]
    X = (U @ rng.randn(OMEGA, T)) * AMPLITUDES[s][None, :]
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    return W, X, sai, clean + sigma * rng.randn(M, T)


def nmse(X_hat, X):
    """Pooled NMSE sum_t ||x_hat_t - x_t||^2 / sum_t ||x_t||^2. With N = 6 vertices, the
    per-time-instant ratio of the paper is dominated by the instants of the
    low-energy regime with very small ||x_t||, so the pooled ratio is used here."""
    return float(np.sum((X_hat - X) ** 2) / np.sum(X ** 2))


def _key(task):
    return "|".join(str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    T, trial = task
    W_true, X, sai, Y = make_data(T, trial)
    obs = sai.sum(axis=0) > 0
    out, est = {}, {}
    for name, opt in VARIANTS.items():
        t0 = time.perf_counter()
        W, X_hat, _ = bsgsr_hmm(Y, sai, 30, mc_seed=trial + (1000 if name == "joint2" else 0), **KW, **opt)
        est[name] = (W, X_hat)
        out[name] = {"nmse": nmse(X_hat, X), "nmse_obs": nmse(X_hat[obs], X[obs]),
                     "nmse_hidden": nmse(X_hat[~obs], X[~obs]), "time": time.perf_counter() - t0}
    Wj, Xj = est["joint"]
    for name in ("plugin", "mf", "joint2"):
        W, X_hat = est[name]
        out[name]["dX_vs_joint"] = float(np.linalg.norm(X_hat - Xj) / np.linalg.norm(Xj))
        out[name]["dW_vs_joint"] = float(np.linalg.norm(W - Wj) / np.linalg.norm(Wj))
        out[name]["mean_w_ratio_vs_joint"] = float(W[np.triu_indices(N, 1)].mean() / Wj[np.triu_indices(N, 1)].mean())
    return _key(task), out


def main():
    done = {}
    if CKPT.exists():
        for line in open(CKPT):
            r = json.loads(line)
            done[r["key"]] = r["value"]
    tasks = [(T, t) for T in T_GRID for t in range(N_TRIALS)]
    todo = [t for t in tasks if _key(t) not in done]
    t0 = time.time()
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}: dX plugin {val['plugin']['dX_vs_joint']:.4f} "
                  f"mf {val['mf']['dX_vs_joint']:.4f} joint2 {val['joint2']['dX_vs_joint']:.4f}", flush=True)
    print(f"Done in {time.time() - t0:.1f}s")
    res = {}
    for T in T_GRID:
        rows = [done[_key((T, t))] for t in range(N_TRIALS)]
        e = {}
        for name in VARIANTS:
            e[name] = {f: float(np.median([r[name][f] for r in rows])) for f in rows[0][name]}
        for name in ("plugin", "mf"):
            e[name]["test_nmse_vs_joint"] = paired_test([r[name]["nmse"] for r in rows],
                                                        [r["joint"]["nmse"] for r in rows])
            e[name]["max_dX_vs_joint"] = float(np.max([r[name]["dX_vs_joint"] for r in rows]))
        e["joint2"]["max_dX_vs_joint"] = float(np.max([r["joint2"]["dX_vs_joint"] for r in rows]))
        res[str(T)] = e
    with open(OUT, "w") as f:
        json.dump({"config": {"N": N, "M": M, "omega": OMEGA, "snr_db": SNR_DB, "weibull": KW,
                              "variants": VARIANTS, "n_trials": N_TRIALS}, "summary": res}, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
