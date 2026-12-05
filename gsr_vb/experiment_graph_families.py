"""Network characteristics (Section 6.4.8, Table 12).

BS-GSR versus STSRGL (and zero filling) on graphs with different structure,
all with N = 81 vertices:

  kron : the Kronecker graph of the synthetic experiments (reference; sparse,
         mean degree ~3.2, moderately heterogeneous degrees)
  er   : Erdos-Renyi G(N, p), mean degree 5 (homogeneous random graph)
  ba   : Barabasi-Albert, m = 2 (scale-free, hubs)
  rgg  : random geometric graph in the unit square, radius for mean degree ~5,
         Gaussian-kernel weights exp(-d^2 / (2 (r/2)^2)) (spatial, weighted)
  sbm  : stochastic block model, 3 blocks of 27, p_in = 0.15, p_out = 0.01
         (community structure)

Graphs are redrawn until connected. Two temporal data types, as in
Section 6.4.7, both with T = 100, SNR ~6 dB and the same vertices sampled at
all time instants:
  regime : two regimes (amplitudes 1 and 3, A* = [0.9 0.1; 0.2 0.8]),
           signals band-limited (Omega = 15) on the graph
  var    : the VAR model of STSRGL, x_t = A x_{t-1} + eps_t, eps_t ~ N(0, L^+),
           Tr(L) = N, A with Laplace entries on the edges, divided by its
           spectral norm; rows of X normalized

The hyperparameters of both methods are those selected for the same data type
in the comparison of Section 6.4.7 (on the Kronecker graphs) and are not
re-tuned per family, which also tests their robustness. Metrics: signal NMSE
and the AUC of the learned weights for detecting the true edges; paired
Wilcoxon tests of BS-GSR against STSRGL.

Usage: python -m gsr_vb.experiment_graph_families [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
import warnings
from multiprocessing import Pool

import networkx as nx
import numpy as np

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ground_truth_topology import N, RESULTS_DIR, SEED, make_graph, nmse_per_timestep
from gsr_vb.experiment_hmm_temporal import A_TRUE, AMPLITUDES, OMEGA
from gsr_vb.experiment_stsrgl import edge_auc
from gsr_vb.stats import median_ci, paired_test
from gsr_vb.stsrgl import stsrgl

T = 100
SNR_DB = 6.0
FAMILIES = ["kron", "er", "ba", "rgg", "sbm"]
DATASETS = ["regime", "var"]
M_GRID = [30, 50, 70]
N_TRIALS = 20
HMM_ITER = 30
# selected per data type on validation trials in experiment_stsrgl.py (Section 6.4.7)
PARAMS = {"regime": {"hmm": {"k_w": 0.5, "lam_w": 0.1}, "stsrgl": {"sigma_n": 1.0, "alpha0_rel": 0.1, "alpha1": 100.0}},
          "var": {"hmm": {"k_w": 0.5, "lam_w": 0.001}, "stsrgl": {"sigma_n": 1.0, "alpha0_rel": 1.0, "alpha1": 5.0}}}
METHODS = ["hmm", "stsrgl"]
CKPT = RESULTS_DIR / "graph_families_checkpoint.jsonl"
OUT = RESULTS_DIR / "graph_families_results.json"


def make_family_graph(family, rng):
    if family == "kron":
        return make_graph(rng)[0]
    for _ in range(1000):
        seed = int(rng.randint(2 ** 31 - 1))
        if family == "er":
            G = nx.gnp_random_graph(N, 5.0 / (N - 1), seed=seed)
        elif family == "ba":
            G = nx.barabasi_albert_graph(N, 2, seed=seed)
        elif family == "sbm":
            G = nx.stochastic_block_model([27, 27, 27], [[0.15, 0.01, 0.01], [0.01, 0.15, 0.01],
                                                         [0.01, 0.01, 0.15]], seed=seed)
        elif family == "rgg":
            r = np.sqrt(5.0 / (np.pi * (N - 1)))
            pos = np.random.RandomState(seed).rand(N, 2)
            G = nx.random_geometric_graph(N, r, pos={i: pos[i] for i in range(N)})
        else:
            raise ValueError(family)
        if not nx.is_connected(G):
            continue
        W = nx.to_numpy_array(G, nodelist=range(N))
        if family == "rgg":
            d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2)
            W = W * np.exp(-d2 / (2 * (r / 2) ** 2))
        return W
    raise RuntimeError("no connected graph")


def make_data(family, ds, M, trial):
    rng = np.random.RandomState([SEED, 95, FAMILIES.index(family), DATASETS.index(ds), M, trial])
    W = make_family_graph(family, rng)
    L = np.diag(W.sum(axis=1)) - W
    if ds == "regime":
        U = np.linalg.eigh(L)[1][:, :OMEGA]
        s = np.empty(T, int)
        s[0] = rng.rand() < A_TRUE[0, 1] / (A_TRUE[0, 1] + A_TRUE[1, 0])
        for t in range(1, T):
            s[t] = rng.rand() < A_TRUE[s[t - 1], 1]
        X = (U @ rng.randn(OMEGA, T)) * AMPLITUDES[s][None, :]
    else:
        Ln = L * N / np.trace(L)
        lam, U = np.linalg.eigh(Ln)
        C = (U * np.where(lam > 1e-9, 1 / np.sqrt(np.maximum(lam, 1e-9)), 0.0)) @ U.T
        A = rng.laplace(size=(N, N)) * (W > 0)
        A /= max(np.linalg.norm(A, 2), 1e-12)
        X = np.zeros((N, T))
        x = np.zeros(N)
        for t in range(T):
            x = A @ x + C @ rng.randn(N)
            X[:, t] = x
        sd = X.std(axis=1, keepdims=True)
        X = (X - X.mean(axis=1, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    return W, X, sai, clean + sigma * rng.randn(M, T)


def _key(task):
    return "|".join(str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    family, ds, method, M, trial = task
    W, X, sai, Y = make_data(family, ds, M, trial)
    p = PARAMS[ds][method]
    t0 = time.time()
    if method == "hmm":
        W_hat, X_hat, _ = bsgsr_hmm(Y, sai, HMM_ITER, **p)
    else:
        X_hat, _, L_hat = stsrgl(Y, sai, sigma_n=p["sigma_n"], alpha0=p["alpha0_rel"] * T, alpha1=p["alpha1"])
        W_hat = -L_hat * (1 - np.eye(N))
    return _key(task), {"nmse": nmse_per_timestep(X_hat, X), "auc": edge_auc(W, W_hat),
                        "zero_fill": nmse_per_timestep(sai.T @ Y, X), "time": time.time() - t0}


def graph_stats(family):
    """Mean degree, max/mean degree and clustering of the first 20 graphs (regime data, M=50)."""
    rows = []
    for t in range(N_TRIALS):
        W = make_data(family, "regime", 50, t)[0]
        G = nx.from_numpy_array((W > 0).astype(float))
        deg = (W > 0).sum(axis=1)
        rows.append((deg.mean(), deg.max() / deg.mean(), nx.average_clustering(G)))
    return dict(zip(("mean_degree", "max_over_mean_degree", "clustering"), np.mean(rows, axis=0).tolist()))


def _load():
    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
    return done


def _execute(tasks, done):
    todo = [t for t in tasks if _key(t) not in done]
    if not todo:
        return
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}: nmse={val['nmse']:.4f} auc={val['auc']:.3f}", flush=True)


def tasks():
    return [(f, ds, m, M, t) for f in FAMILIES for ds in DATASETS for m in METHODS for M in M_GRID
            for t in range(N_TRIALS)]


def summarize(done):
    res = {"M_grid": M_GRID, "params": PARAMS}
    for f in FAMILIES:
        res[f] = {"graph": graph_stats(f)}
        for ds in DATASETS:
            def per(m, M, field):
                return [done[_key((f, ds, m, M, t))][field] for t in range(N_TRIALS)]
            e = {m: {fld: [float(np.median(per(m, M, fld))) for M in M_GRID] for fld in ("nmse", "auc")}
                 for m in METHODS}
            for m in METHODS:
                e[m]["nmse_ci"] = [list(median_ci(per(m, M, "nmse"))) for M in M_GRID]
            e["zero_fill"] = [float(np.median(per("hmm", M, "zero_fill"))) for M in M_GRID]
            e["tests_nmse"] = [paired_test(per("hmm", M, "nmse"), per("stsrgl", M, "nmse")) for M in M_GRID]
            e["tests_auc"] = [paired_test(per("hmm", M, "auc"), per("stsrgl", M, "auc"), lower_is_better=False)
                              for M in M_GRID]
            res[f][ds] = e
    return res


def main():
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        _execute(tasks(), done)
        print(f"Done in {time.time() - t0:.1f}s")
    s = summarize(done)
    with open(OUT, "w") as f:
        json.dump({"config": {"seed": SEED, "N": N, "T": T, "snr_db": SNR_DB, "omega": OMEGA,
                              "n_trials": N_TRIALS, "families": FAMILIES}, "summary": s}, f, indent=2)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
