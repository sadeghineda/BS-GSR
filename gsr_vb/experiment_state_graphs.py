"""Shared versus state-dependent graph (Section 6.4.6, Table 9).

Data: regime-switching signals as in Section 6.4.4 (N=81, Omega=15, two-state
Markov chain A* = [0.9 0.1; 0.2 0.8], amplitudes 1 and 3, SNR 6 dB, M=50), but
the two regimes live on different graphs: graph 1 is the Kronecker graph of
the synthetic experiments, and graph 2 is graph 1 with a fraction rho of its
edges rewired (removed and replaced by the same number of edges drawn
uniformly from the non-edges). rho = 0 is the shared-graph model; rho = 1
gives two nearly unrelated graphs. In regime k, x_t is band-limited on graph k.

Variants, on the same data in every trial:
  shared : BS-GSR with one graph (gsr_vb.bsgsr_hmm, the proposed model)
  state  : BS-GSR with one graph per state (gsr_vb.bsgsr_state_graphs)

lambda_w of each variant (k_w = 0.5) is selected separately for every T on 10
validation trials (indices 1000+) at rho=0.5 by the median signal NMSE; the
best scale depends on T (e.g., 0.03 at T=100 is too small at T=300).

Metrics: signal NMSE; fraction of correctly recovered regimes (learned states
matched to the true ones by the energy of the recovered signals); for each
true regime, the Laplacian NMSE (optimal scaling) and the edge AUC of the
graph that the variant uses for that regime (for "shared", the same graph
for both), averaged over the two regimes.

Usage: python -m gsr_vb.experiment_state_graphs [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.bsgsr_state_graphs import bsgsr_state_graphs
from gsr_vb.experiment_ablation import laplacian_metrics
from gsr_vb.experiment_ground_truth_topology import FIGURE_DIR, N, RESULTS_DIR, SEED, make_graph, nmse_per_timestep
from gsr_vb.experiment_hmm_temporal import A_TRUE, AMPLITUDES, NUM_ITER, OMEGA, SNR_DB
from gsr_vb.stats import errorbar_args, median_ci, paired_test

M = 50
T_GRID = [20, 100, 300]
RHO_GRID = [0.0, 0.25, 0.5, 1.0]
N_TRIALS = 20
N_VAL = 10
VAL_OFFSET = 1000
TUNE_RHO = 0.5
K_W = 0.5
LAM_GRID = [0.01, 0.03, 0.1, 0.3]
VARIANTS = ("shared", "state")
CKPT = RESULTS_DIR / "state_graphs_checkpoint.jsonl"
OUT = RESULTS_DIR / "state_graphs_results.json"


def _key(task):
    return "|".join(str(v) for v in task)


def rewire(W, rho, rng):
    iu, ju = np.triu_indices(N, 1)
    edge = W[iu, ju] > 0
    e_idx, ne_idx = np.flatnonzero(edge), np.flatnonzero(~edge)
    n = int(round(rho * e_idx.size))
    keep = np.ones(iu.size, bool) & edge
    keep[rng.choice(e_idx, n, replace=False)] = False
    keep[rng.choice(ne_idx, n, replace=False)] = True
    W2 = np.zeros((N, N))
    W2[iu[keep], ju[keep]] = 1.0
    return W2 + W2.T


def make_data(T, rho, trial):
    rng = np.random.RandomState([SEED, 80, T, M, trial, int(rho * 100)])
    W1, L1 = make_graph(rng)
    W2 = rewire(W1, rho, rng)
    L2 = np.diag(W2.sum(axis=1)) - W2
    U = [np.linalg.eigh(L)[1][:, :OMEGA] for L in (L1, L2)]
    s = np.empty(T, int)
    s[0] = rng.rand() < A_TRUE[0, 1] / (A_TRUE[0, 1] + A_TRUE[1, 0])
    for t in range(1, T):
        s[t] = rng.rand() < A_TRUE[s[t - 1], 1]
    C = rng.randn(OMEGA, T)
    X = np.stack([U[s[t]] @ C[:, t] for t in range(T)], axis=1) * AMPLITUDES[s][None, :]
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    return X, s, (L1, L2), sai, clean + sigma * rng.randn(M, T)


def _run(task):
    warnings.filterwarnings("ignore")
    part, variant, lam_w, T, rho, trial = task
    X, s, Ls, sai, Y = make_data(T, rho, trial)
    if variant == "shared":
        W, X_hat, info = bsgsr_hmm(Y, sai, NUM_ITER, k_w=K_W, lam_w=lam_w)
        graphs = [W, W]
        gamma = info["gamma"]  # column 0 = lowest-energy state
    else:
        Ws, X_hat, info = bsgsr_state_graphs(Y, sai, NUM_ITER, k_w=K_W, lam_w=lam_w)
        g = info["gamma"]
        e = (g * np.sum(X_hat ** 2, axis=0)[:, None]).sum(axis=0) / np.maximum(g.sum(axis=0), 1e-12)
        order = np.argsort(e)  # by increasing energy of the recovered signals
        gamma, graphs = g[:, order], [Ws[k] for k in order]
    out = {"nmse": nmse_per_timestep(X_hat, X), "acc": float(np.mean(np.argmax(gamma, axis=1) == s))}
    if part == "test":
        lap, auc = zip(*[laplacian_metrics(graphs[k], Ls[k]) for k in range(2)])
        out.update({"lap_nmse": float(np.mean(lap)), "auc": float(np.mean(auc)),
                    "lap_per_state": list(lap), "auc_per_state": list(auc)})
    return _key(task), out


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
            print(f"  [{len(done)}] {key}: nmse={val['nmse']:.4f} acc={val['acc']:.2f}", flush=True)


def tune_tasks():
    return [("tune", v, lw, T, TUNE_RHO, VAL_OFFSET + i) for v in VARIANTS for T in T_GRID for lw in LAM_GRID
            for i in range(N_VAL)]


def tuned(done):
    best, grid = {}, []
    for v in VARIANTS:
        for T in T_GRID:
            for lw in LAM_GRID:
                med = float(np.median([done[_key(("tune", v, lw, T, TUNE_RHO, VAL_OFFSET + i))]["nmse"]
                                       for i in range(N_VAL)]))
                grid.append({"variant": v, "T": T, "lam_w": lw, "val_nmse_median": med})
                if (v, T) not in best or med < best[v, T][1]:
                    best[v, T] = (lw, med)
    return {f"{v}|{T}": lw for (v, T), (lw, _) in best.items()}, grid


def test_tasks(best):
    return [("test", v, best[f"{v}|{T}"], T, rho, t) for v in VARIANTS for T in T_GRID for rho in RHO_GRID
            for t in range(N_TRIALS)]


def summarize(done, best):
    res = {"T_grid": T_GRID, "rho_grid": RHO_GRID, "lam_w": best}
    for T in T_GRID:
        rT = {}
        for rho in RHO_GRID:
            rows = {v: [done[_key(("test", v, best[f"{v}|{T}"], T, rho, t))] for t in range(N_TRIALS)] for v in VARIANTS}
            e = {}
            for v in VARIANTS:
                e[v] = {m: float(np.median([r[m] for r in rows[v]])) for m in ("nmse", "acc", "lap_nmse", "auc")}
                e[v].update({m + "_ci": list(median_ci([r[m] for r in rows[v]])) for m in ("nmse", "lap_nmse")})
            e["tests_state_vs_shared"] = {
                m: paired_test([r[m] for r in rows["state"]], [r[m] for r in rows["shared"]],
                               lower_is_better=(m in ("nmse", "lap_nmse"))) for m in ("nmse", "lap_nmse", "auc", "acc")}
            rT[str(rho)] = e
        res[f"T{T}"] = rT
    return res


def plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    styles = {"shared": ("black", "v", "-", "Shared graph (proposed)"),
              "state": ("tab:orange", "s", "--", "State-dependent graphs")}
    shades = {20: 0.35, 100: 0.65, 300: 1.0}
    for ax, (m, title) in zip(axes, [("nmse", "Signal NMSE"), ("lap_nmse", "Laplacian NMSE (per regime)")]):
        for T in summary["T_grid"]:
            for v in VARIANTS:
                c, mk, ls, lab = styles[v]
                vals = [summary[f"T{T}"][str(r)][v] for r in summary["rho_grid"]]
                med, yerr = errorbar_args([{"median": x[m], "ci_low": x[m + "_ci"][0], "ci_high": x[m + "_ci"][1]}
                                           for x in vals])
                ax.errorbar(summary["rho_grid"], med, yerr=yerr, color=c, marker=mk, linestyle=ls, capsize=2,
                            alpha=shades[T], label=f"{lab}, $T={T}$")
        ax.set_xlabel(r"Fraction of rewired edges $\rho$")
        ax.set_title(title)
        ax.grid(True)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "state_graphs.png", dpi=200)
    plt.close(fig)


def main():
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        _execute(tune_tasks(), done)
        _execute(test_tasks(tuned(done)[0]), done)
        print(f"Done in {time.time() - t0:.1f}s")
    best, grid = tuned(done)
    summary = summarize(done, best)
    config = {"seed": SEED, "N": N, "M": M, "omega": OMEGA, "snr_db": SNR_DB, "A_true": A_TRUE.tolist(),
              "amplitudes": AMPLITUDES.tolist(), "num_iter": NUM_ITER, "n_trials": N_TRIALS, "n_val": N_VAL,
              "k_w": K_W, "tune": {"rho": TUNE_RHO, "grid": grid}}
    with open(OUT, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    plot(summary)
    print(json.dumps({k: v for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
