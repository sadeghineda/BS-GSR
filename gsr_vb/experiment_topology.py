"""Topology learning on the synthetic data of Fig. 3 (Fig. 4 of the paper).

On exactly the trials of Fig. 3 (Omega=15, 20 trials per M), the graphs learned
by STSRGL, JISG and VB-based are compared with the true graph, with the same
settings as in their signal-recovery runs; the BS-GSR results are those of
experiment_ground_truth_topology.py (same trials). Metrics
(experiment_ground_truth_topology.topology_metrics): NMSE of the Laplacian
built from the absolute learned weights, after the optimal scaling, and the AUC
of the absolute learned weights for detecting the true edges. For JISG, the
learned SEM matrix A is symmetrized as |A| + |A|^T; for VB-based, the weights
are the off-diagonal entries of -L.

Usage: python -m gsr_vb.experiment_topology [--plot-only]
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

from gsr_vb.experiment_fig3_signal_recovery import make_data
from gsr_vb.experiment_ground_truth_topology import (FIGURE_DIR, M_GRID, N, N_NEI, N_TRIALS, RESULTS_DIR, SEED,
                                                     topology_metrics)
from gsr_vb.harary import k_regular_harary
from gsr_vb.jisg import fit as jisg_fit
from gsr_vb.stats import errorbar_args, median_ci, paired_test
from gsr_vb.stsrgl import stsrgl
from gsr_vb.vb_based import vb_based

OMEGA = 15
JISG_PARAMS = (100.0, 0.1, 0.01)  # as in Fig. 3
CKPT = RESULTS_DIR / "topology_checkpoint.jsonl"
OUT = RESULTS_DIR / "topology_results.json"
METHODS = ("stsrgl", "jisg", "vb_based")


def stsrgl_params():
    with open(RESULTS_DIR / "stsrgl_comparison_results.json") as f:
        return json.load(f)["summary"]["iid"]["stsrgl_params"]  # tuned on validation trials


def _run(task):
    warnings.filterwarnings("ignore")
    method, M, trial = task
    L, X, sai, Y, _, _ = make_data(OMEGA, M, trial)
    W_true = -L * (1 - np.eye(N))
    if method == "stsrgl":
        p = stsrgl_params()
        _, _, L_hat = stsrgl(Y, sai, sigma_n=p["sigma_n"], alpha0=p["alpha0_rel"] * Y.shape[1], alpha1=p["alpha1"])
        W_hat = -L_hat * (1 - np.eye(N))
    elif method == "jisg":
        A, _ = jisg_fit(Y, sai, k_regular_harary(N, N_NEI).astype(bool), *JISG_PARAMS, max_iter=50)
        W_hat = np.abs(A) + np.abs(A).T
    else:
        adj = N_NEI * np.eye(N) - k_regular_harary(N, N_NEI)
        L_hat, _ = vb_based(Y, adj, sai, 10, rng=np.random.RandomState([SEED, M, trial, 2]))
        W_hat = -np.asarray(L_hat) * (1 - np.eye(N))
    nmse, auc = topology_metrics(W_hat, W_true)
    return f"{method}|{M}|{trial}", {"lap_nmse": nmse, "auc": auc}


def summarize(done):
    with open(RESULTS_DIR / "ground_truth_topology_results.json") as f:
        bs = json.load(f)["trials"]
    def per_trial(method, M, m):
        if method == "bsgsr":
            return [r[m] for r in sorted((r for r in bs if r["M"] == M), key=lambda r: r["trial"])]
        return [done[f"{method}|{M}|{t}"][m] for t in range(N_TRIALS)]

    summary = {"M_grid": M_GRID}
    for method in ("bsgsr",) + METHODS:
        summary[method] = {}
        for m in ("lap_nmse", "auc"):
            vals = [per_trial(method, M, m) for M in M_GRID]
            summary[method][m] = [float(np.nanmedian(v)) for v in vals]
            summary[method][m + "_ci"] = [list(median_ci(v)) for v in vals]
    # Wilcoxon signed-rank tests of BS-GSR against each method (same trials)
    summary["tests"] = {method: {"lap_nmse": [paired_test(per_trial("bsgsr", M, "lap_nmse"), per_trial(method, M, "lap_nmse"))
                                              for M in M_GRID],
                                 "auc": [paired_test(per_trial("bsgsr", M, "auc"), per_trial(method, M, "auc"),
                                                     lower_is_better=False) for M in M_GRID]}
                        for method in METHODS}
    # reference: a complete graph with equal weights (no information about the edges)
    summary["complete_graph_lap_nmse"] = [
        float(np.median([topology_metrics(1 - np.eye(N), -make_data(OMEGA, M, t)[0] * (1 - np.eye(N)))[0]
                         for t in range(N_TRIALS)])) for M in M_GRID]
    return summary


def plot(summary):
    styles = {"bsgsr": ("BS-GSR", "black", "v", "-"), "stsrgl": ("STSRGL", "tab:red", "s", "--"),
              "jisg": ("JISG", "tab:blue", "o", "-."), "vb_based": ("VB-based", "tab:green", "^", ":")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (m, title) in zip(axes, [("lap_nmse", "Laplacian NMSE (after optimal scaling)"),
                                     ("auc", "Edge-detection AUC")]):
        for (key, (label, c, mk, ls)), dx in zip(styles.items(), (-1.5, -0.5, 0.5, 1.5)):
            med, yerr = errorbar_args([{"median": a, "ci_low": b[0], "ci_high": b[1]}
                                       for a, b in zip(summary[key][m], summary[key][m + "_ci"])])
            ax.errorbar(np.array(summary["M_grid"]) + dx, med, yerr=yerr, color=c, marker=mk, linestyle=ls,
                        label=label, capsize=2, elinewidth=0.8)
        ax.set_xlabel("Sample Size(M)")
        ax.set_title(title)
        ax.grid(True)
    axes[0].plot(summary["M_grid"], summary["complete_graph_lap_nmse"], color="gray", linestyle=":",
                 label="Complete graph (no edge information)")
    axes[1].axhline(0.5, color="gray", linestyle=":", linewidth=1.0, label="Random (AUC = 0.5)")
    axes[1].legend(fontsize=8)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "topology_recovery.png", dpi=200)
    plt.close(fig)


def main():
    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        todo = [(m, M, t) for m in METHODS for M in M_GRID for t in range(N_TRIALS) if f"{m}|{M}|{t}" not in done]
        with Pool() as pool:
            for key, val in pool.imap_unordered(_run, todo):
                done[key] = val
                with open(CKPT, "a") as f:
                    f.write(json.dumps({"key": key, "value": val}) + "\n")
                print(f"  [{len(done)}] {key}: {val}", flush=True)
        print(f"Done in {time.time() - t0:.1f}s")
    summary = summarize(done)
    with open(OUT, "w") as f:
        json.dump({"config": {"seed": SEED, "omega": OMEGA, "n_trials": N_TRIALS, "jisg_params": JISG_PARAMS,
                              "stsrgl_params": stsrgl_params()}, "summary": summary}, f, indent=2)
    plot(summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
