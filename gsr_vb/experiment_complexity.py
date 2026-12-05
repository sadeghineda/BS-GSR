"""Computational complexity and memory of BS-GSR (Section 6.4.14: Tables 17 and 18),
for Algorithm 1 of the paper (gsr_vb/bsgsr_hmm.py).

Measures, on the synthetic setup of the paper (Kronecker graphs, bandlimited
signals Omega=15, SNR ~6 dB, M = round(0.6 N) sampled nodes):

  1. Running time of every method of Table 17 on the same data (N=81, T=20,
     M=49), single-threaded BLAS, mean over trials.
  2. Per-iteration time of BS-GSR split into its steps (signal, noise,
     state precisions, hidden states, edge weights) for growing N (T=20) and
     growing T (N=81), and the empirical scaling exponents.
  3. Peak memory (tracemalloc) of one BS-GSR run versus N and T.

Single BLAS thread so that the timings reflect operation counts.

Usage: python -m gsr_vb.experiment_complexity [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import platform
import sys
import time
import tracemalloc
import warnings

import numpy as np

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.esss import reconstruct as esss_reconstruct, select_sampling_set
from gsr_vb.experiment_ground_truth_topology import NUM_ITER, P0, RESULTS_DIR, SEED, SNR_DB, WEIBULL
from gsr_vb.harary import k_regular_harary
from gsr_vb.jisg import fit as jisg_fit
from gsr_vb.stsrgl import stsrgl
from gsr_vb.vb_based import vb_based

OMEGA = 15
N_NEI = 30
PROFILE_ITER = 3  # per-iteration cost is the same in every iteration
STEPS = ("signal", "noise", "precisions", "states", "edges")
N_GRID = [27, 54, 81, 108, 162]
T_GRID = [10, 20, 40, 80]
N_TRIALS_TABLE = 3
JISG_PARAMS = (100.0, 0.1, 0.01)  # as in Fig. 3
OUT = RESULTS_DIR / "complexity_results.json"


def make_graph(N, rng):
    """Kronecker graph as in the paper, truncated/extended to N nodes."""
    P = np.kron(np.kron(P0, P0), np.kron(P0, P0))  # 81 x 81
    reps = int(np.ceil(N / P.shape[0]))
    P = np.kron(np.eye(reps), P)[:N, :N] if reps > 1 else P[:N, :N]
    if reps > 1:  # connect the copies sparsely
        P = P + 0.02 * (P == 0)
    B = (rng.rand(N, N) < P).astype(float)
    W = np.minimum(B + B.T, 1.0)
    np.fill_diagonal(W, 0.0)
    return W, np.diag(W.sum(axis=1)) - W


def make_data(N, T, trial):
    rng = np.random.RandomState([SEED, N, T, trial])
    W, L = make_graph(N, rng)
    _, U = np.linalg.eigh(L)
    X = U[:, :OMEGA] @ rng.randn(OMEGA, T)
    M = int(round(0.6 * N))
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    Y = clean + sigma * rng.randn(M, T)
    return L, X, sai, Y, sigma, rng


def run_bsgsr_profiled(Y, sai):
    prof = {}
    t0 = time.perf_counter()
    bsgsr_hmm(Y, sai, PROFILE_ITER, profile=prof, **WEIBULL)
    total = time.perf_counter() - t0
    out = {s: prof.get(s, 0.0) / PROFILE_ITER for s in STEPS}
    out["total"] = total / PROFILE_ITER
    return out


def peak_memory_bsgsr(Y, sai):
    tracemalloc.start()
    bsgsr_hmm(Y, sai, 2, **WEIBULL)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def stsrgl_params():
    with open(RESULTS_DIR / "stsrgl_comparison_results.json") as f:
        return json.load(f)["summary"]["iid"]["stsrgl_params"]


def table_times():
    """Wall-clock time of each method on the setup of Fig. 3 (N=81, T=20, M=49)."""
    N, T = 81, 20
    p = stsrgl_params()
    times = {"bsgsr": [], "stsrgl": [], "vb_based": [], "jisg": [], "esss": []}
    for trial in range(N_TRIALS_TABLE):
        L, X, sai, Y, sigma, rng = make_data(N, T, trial)
        M = sai.shape[0]
        adj = k_regular_harary(N, N_NEI).astype(float)

        t0 = time.perf_counter()
        bsgsr_hmm(Y, sai, NUM_ITER, **WEIBULL)
        times["bsgsr"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        stsrgl(Y, sai, sigma_n=p["sigma_n"], alpha0=p["alpha0_rel"] * T, alpha1=p["alpha1"])
        times["stsrgl"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        vb_based(Y, N_NEI * np.eye(N) - adj, sai, 10, rng=np.random.RandomState([SEED, trial, 2]))
        times["vb_based"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        jisg_fit(Y, sai, adj.astype(bool), *JISG_PARAMS, max_iter=50)
        times["jisg"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        S = select_sampling_set(L, M, k=4)
        esss_reconstruct(L, S, X[S, :] + sigma * rng.randn(M, T), OMEGA)
        times["esss"].append(time.perf_counter() - t0)
        print(f"  trial {trial}: " + ", ".join(f"{k} {v[-1]:.1f}s" for k, v in times.items()), flush=True)
    return {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in times.items()}


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main():
    warnings.filterwarnings("ignore")
    res = {"config": {"omega": OMEGA, "num_iter": NUM_ITER, "weibull": WEIBULL, "sampling_ratio": 0.6,
                      "snr_db": SNR_DB, "blas_threads": 1, "cpu": platform.processor(),
                      "python": platform.python_version(), "numpy": np.__version__}}

    print("Per-iteration time and memory vs N (T=20) ...", flush=True)
    res["vs_N"] = []
    for N in N_GRID:
        _, _, sai, Y, _, _ = make_data(N, 20, 0)
        row = {"N": N, "T": 20, **run_bsgsr_profiled(Y, sai), "peak_memory_bytes": peak_memory_bsgsr(Y, sai)}
        res["vs_N"].append(row)
        print("  ", row, flush=True)

    print("Per-iteration time and memory vs T (N=81) ...", flush=True)
    res["vs_T"] = []
    for T in T_GRID:
        _, _, sai, Y, _, _ = make_data(81, T, 0)
        row = {"N": 81, "T": T, **run_bsgsr_profiled(Y, sai), "peak_memory_bytes": peak_memory_bsgsr(Y, sai)}
        res["vs_T"].append(row)
        print("  ", row, flush=True)

    Ns = [r["N"] for r in res["vs_N"]]
    Ts = [r["T"] for r in res["vs_T"]]
    res["exponents"] = {
        "N": {s: slope(Ns, [r[s] for r in res["vs_N"]]) for s in STEPS + ("total",)},
        "T": {s: slope(Ts, [r[s] for r in res["vs_T"]]) for s in STEPS + ("total",)},
        "memory_N": slope(Ns, [r["peak_memory_bytes"] for r in res["vs_N"]]),
        "memory_T": slope(Ts, [r["peak_memory_bytes"] for r in res["vs_T"]]),
    }
    print("Exponents:", res["exponents"], flush=True)

    print("Running time of all methods (N=81, T=20, M=49) ...", flush=True)
    res["table_times"] = table_times()
    print("  ", res["table_times"], flush=True)

    with open(OUT, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        print(json.dumps(json.load(open(OUT)), indent=2))
    else:
        main()
