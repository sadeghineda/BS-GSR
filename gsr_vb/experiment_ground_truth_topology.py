"""Ground-truth-topology baseline on the synthetic setup of the paper
(Section 6.4.2, Table 3).

For every Monte-Carlo trial a fresh graph (Bernoulli sampling of the
Kronecker seed matrix P0^{(x)4}, N=81), K=20 bandlimited signals (Omega=15)
and a random sampling set of M nodes with SNR ~6 dB are drawn. On exactly the
same observations we run:

  * BS-GSR (unknown topology): the proposed estimator (gsr_vb/bsgsr_hmm.py,
    two-state VB-HMM with the Weibull prior), which learns the adjacency
    matrix jointly with the signal.
  * BS-GSR (ground-truth topology): the same estimator with the topology
    update replaced by the true adjacency matrix (W_known). Everything else --
    noise precision, mixture weights, GMRF precisions, signal update -- is
    identical, so the gap between the two curves is the degradation caused
    purely by not knowing the graph.
  * ESSS (ground-truth Laplacian and bandwidth), recorded in the JSON only:
    on these Bernoulli graphs (isolated nodes, several components) its
    bandlimited least-squares reconstruction is singular whenever a node
    supporting a low-frequency eigenvector is not sampled, so it is not a
    usable upper bound here and is left out of the figure.

Usage: python -m gsr_vb.experiment_ground_truth_topology [--plot-only]
"""
import os

# one BLAS thread per worker process; the workers already use all cores
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scipy.stats import rankdata

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.esss import reconstruct as esss_reconstruct

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

SEED = 2024
N = 81
K = 20
OMEGA = 15
SNR_DB = 6.0
M_GRID = [20, 30, 40, 50, 60, 70, 81]
N_TRIALS = 20
NUM_ITER = 30  # VB iterations of BS-GSR
WEIBULL = {"k_w": 0.5, "lam_w": 0.03}  # selected on validation trials (experiment_ablation.py, part "tune")
N_NEI = 30  # Harary candidate neighborhood of JISG
P0 = np.array([[0.6, 0.1, 0.7], [0.3, 0.1, 0.5], [0.0, 1.0, 0.1]])


def make_graph(rng):
    P = np.kron(np.kron(P0, P0), np.kron(P0, P0))
    B = (rng.rand(N, N) < P).astype(float)
    W = np.minimum(B + B.T, 1.0)
    np.fill_diagonal(W, 0.0)
    L = np.diag(W.sum(axis=1)) - W
    return W, L


def nmse_per_timestep(x_hat, x_true):
    num = np.sum((x_hat - x_true) ** 2, axis=0)
    den = np.sum(x_true ** 2, axis=0)
    return float(np.mean(num / den))


def topology_metrics(W_hat, W_true):
    """NMSE of the learned Laplacian after the optimal scaling c*L_hat (the scale of
    W is not identifiable; it is absorbed by the GMRF precisions), and the AUC of
    the learned weights for detecting the true edges."""
    W_hat = np.abs(W_hat)
    L_hat = np.diag(W_hat.sum(axis=1)) - W_hat
    L_true = np.diag(W_true.sum(axis=1)) - W_true
    c = np.sum(L_hat * L_true) / max(np.sum(L_hat * L_hat), 1e-300)
    nmse = float(np.sum((c * L_hat - L_true) ** 2) / np.sum(L_true ** 2))
    iu = np.triu_indices(W_true.shape[0], 1)
    score, label = W_hat[iu], W_true[iu] > 0
    n1, n0 = label.sum(), (~label).sum()
    auc = float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return nmse, auc


def run_trial(args):
    M, trial = args
    warnings.filterwarnings("ignore")
    rng = np.random.RandomState([SEED, M, trial])
    W, L = make_graph(rng)
    _, U = np.linalg.eigh(L)
    X = U[:, :OMEGA] @ rng.randn(OMEGA, K)

    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    Y = clean + sigma * rng.randn(M, K)

    out = {"M": M, "trial": trial}

    W_hat, x_unknown, _ = bsgsr_hmm(Y, sai, NUM_ITER, **WEIBULL)
    out["bsgsr_unknown"] = nmse_per_timestep(x_unknown, X)
    out["lap_nmse"], out["auc"] = topology_metrics(W_hat, W)

    _, x_oracle, _ = bsgsr_hmm(Y, sai, NUM_ITER, W_known=W, **WEIBULL)
    out["bsgsr_true_topology"] = nmse_per_timestep(x_oracle, X)

    out["esss_true_topology"] = nmse_per_timestep(esss_reconstruct(L, list(idx), Y, OMEGA), X)
    out["zero_fill"] = nmse_per_timestep(sai.T @ Y, X)
    return out


def summarize(rows):
    methods = ["bsgsr_unknown", "bsgsr_true_topology", "esss_true_topology", "zero_fill", "lap_nmse", "auc"]
    summary = {"M_grid": M_GRID}
    for m in methods:
        vals = [[r[m] for r in rows if r["M"] == M] for M in M_GRID]
        summary[m] = {
            "mean": [float(np.mean(v)) for v in vals],
            "std": [float(np.std(v)) for v in vals],
            "median": [float(np.median(v)) for v in vals],
        }
    return summary


def plot(summary):
    M_grid = summary["M_grid"]
    styles = [
        ("bsgsr_unknown", "BS-GSR (unknown topology)", "-o", "tab:purple"),
        ("bsgsr_true_topology", "BS-GSR (ground-truth topology, upper bound)", "--s", "tab:green"),
    ]
    plt.figure(figsize=(7, 5))
    for key, label, fmt, color in styles:
        mean = np.array(summary[key]["mean"])
        std = np.array(summary[key]["std"])
        plt.plot(M_grid, mean, fmt, color=color, label=label, linewidth=1.8)
        plt.fill_between(M_grid, mean - std, mean + std, color=color, alpha=0.12)
    plt.xlabel("sample size (M)")
    plt.ylabel("NMSE")
    plt.title(f"Synthetic data: known vs. unknown topology (N={N}, K={K}, SNR $\\approx$ {SNR_DB:.0f} dB)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "ground_truth_topology_baseline.png", dpi=200)
    plt.close()


def main():
    if "--plot-only" in sys.argv:  # redraw the figure from saved results
        with open(RESULTS_DIR / "ground_truth_topology_results.json") as f:
            plot(json.load(f)["summary"])
        return
    t0 = time.time()
    tasks = [(M, t) for M in M_GRID for t in range(N_TRIALS)]
    with Pool() as pool:
        rows = []
        for r in pool.imap_unordered(run_trial, tasks):
            rows.append(r)
            print(f"[{len(rows)}/{len(tasks)}] M={r['M']} trial={r['trial']}: "
                  f"unknown={r['bsgsr_unknown']:.4f} true={r['bsgsr_true_topology']:.4f} "
                  f"esss={r['esss_true_topology']:.4f}", flush=True)

    rows.sort(key=lambda r: (r["M"], r["trial"]))
    summary = summarize(rows)
    config = {"seed": SEED, "N": N, "K": K, "omega": OMEGA, "snr_db": SNR_DB,
              "n_trials": N_TRIALS, "num_iter": NUM_ITER, "weibull": WEIBULL}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "ground_truth_topology_results.json", "w") as f:
        json.dump({"config": config, "summary": summary, "trials": rows}, f, indent=2)
    plot(summary)

    print(f"\n{'M':>4} {'unknown':>10} {'true-topo':>10} {'gap':>8} {'ESSS':>8} {'zero-fill':>10}")
    for i, M in enumerate(M_GRID):
        u = summary["bsgsr_unknown"]["mean"][i]
        g = summary["bsgsr_true_topology"]["mean"][i]
        print(f"{M:>4} {u:>10.4f} {g:>10.4f} {u - g:>8.4f} "
              f"{summary['esss_true_topology']['mean'][i]:>8.4f} {summary['zero_fill']['mean'][i]:>10.4f}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
