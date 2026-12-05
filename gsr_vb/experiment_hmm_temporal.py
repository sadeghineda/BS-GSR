"""Temporal-model experiments (Section 6.4.4: Table 6, Fig. 7, and Table 7).

Regime-switching synthetic data: the graph and band-limited signals of the
Fig. 3 setup (N=81, Omega=15, SNR ~6 dB, M random vertices), with the signal
amplitude switching between two regimes (1 and 3) according to a two-state
Markov chain with transition matrix A_TRUE. On the same data in each trial:

  * HMM        : two-state VB-HMM (gsr_vb/bsgsr_hmm.py), A learned
  * stationary : same model with tied rows of A (stationary mixture)
  * single     : one state (R=1)

reporting the learned A, the state accuracy, and the NMSE, for T in {20, 100}
and M in {30, 50, 70}. A consistency check runs the same three variants on the
Fig. 3 data, whose time steps are independent (no temporal structure).

Weibull prior of the edge weights: shape 0.5, scale 0.1, selected on
validation trials disjoint from all test trials. Each result is checkpointed.

Harder regimes (python -m gsr_vb.experiment_hmm_temporal hard): amplitude ratio in
{1.25, 1.5, 2}, SNR in {0, 6} dB, T in {20, 100}, M=50, 20 trials; settings fixed
before running, all results reported (hmm_temporal_hard_results.json).

Usage: python -m gsr_vb.experiment_hmm_temporal [hard] [--plot-only]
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
from gsr_vb.experiment_fig3_signal_recovery import make_data as make_iid_data
from gsr_vb.experiment_ground_truth_topology import FIGURE_DIR, N, RESULTS_DIR, SEED, make_graph, nmse_per_timestep
from gsr_vb.stats import errorbar_args, median_ci, paired_test

A_TRUE = np.array([[0.9, 0.1], [0.2, 0.8]])
AMPLITUDES = np.array([1.0, 3.0])  # regime 1: low energy, regime 2: high energy
OMEGA = 15
SNR_DB = 6.0
T_GRID = [20, 100]
M_GRID = [30, 50, 70]
N_TRIALS = 20
NUM_ITER = 30
VARIANTS = {"hmm": {}, "stationary": {"stationary": True}, "single": {"R": 1}}
CKPT = RESULTS_DIR / "hmm_temporal_checkpoint.jsonl"
OUT = RESULTS_DIR / "hmm_temporal_results.json"


def make_regime_data(T, M, trial, amp2=None, snr_db=SNR_DB):
    amplitudes = AMPLITUDES if amp2 is None else np.array([1.0, amp2])
    rng = np.random.RandomState([SEED, 77, T, M, trial] if amp2 is None
                                else [SEED, 78, T, M, trial, int(amp2 * 100), int(snr_db + 100)])
    W, L = make_graph(rng)
    _, U = np.linalg.eigh(L)
    s = np.empty(T, int)
    s[0] = rng.rand() < A_TRUE[0, 1] / (A_TRUE[0, 1] + A_TRUE[1, 0])  # stationary initial state
    for t in range(1, T):
        s[t] = rng.rand() < A_TRUE[s[t - 1], 1]
    X = (U[:, :OMEGA] @ rng.randn(OMEGA, T)) * amplitudes[s][None, :]
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (snr_db / 10))
    return X, s, sai, clean + sigma * rng.randn(M, T)


def _key(task):
    return "|".join(str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    kind, T, M, trial = task[:4]
    if kind == "regime":
        X, s, sai, Y = make_regime_data(T, M, trial)
    elif kind == "hard":
        X, s, sai, Y = make_regime_data(T, M, trial, amp2=task[4], snr_db=task[5])
    else:  # "iid": the Fig. 3 data (independent time steps, T = K = 20)
        _, X, sai, Y, _, _ = make_iid_data(OMEGA, M, trial)
        s = None
    out = {}
    for name, kw in VARIANTS.items():
        _, X_hat, info = bsgsr_hmm(Y, sai, NUM_ITER, **kw)
        rec = {"nmse": nmse_per_timestep(X_hat, X)}
        if "R" not in kw:
            rec["A_mean"] = info["A_mean"].tolist()
            rec["A_std"] = info["A_std"].tolist()
            if s is not None:
                rec["state_acc"] = float(np.mean((info["gamma"][:, 1] > 0.5) == (s == 1)))
        out[name] = rec
    return _key(task), out


def summarize(done):
    def tasks_for(kind, T, M):
        return [done[_key((kind, T, M, t))] for t in range(N_TRIALS)]

    summary = {"regime": {}, "iid": {}}
    for T in T_GRID:
        for M in M_GRID:
            rows = tasks_for("regime", T, M)
            entry = {}
            for v in VARIANTS:
                nm = [r[v]["nmse"] for r in rows]
                entry[v] = {"nmse_median": float(np.median(nm)), "nmse_mean": float(np.mean(nm)), "nmse_std": float(np.std(nm)),
                            "nmse_ci": list(median_ci(nm))}
                if v != "single":
                    A = np.array([r[v]["A_mean"] for r in rows])
                    entry[v]["A_mean"] = A.mean(axis=0).tolist()
                    entry[v]["A_std_over_trials"] = A.std(axis=0).tolist()
                    entry[v]["state_acc_mean"] = float(np.mean([r[v]["state_acc"] for r in rows]))
            # paired comparison of HMM vs stationary mixture
            diff = np.array([r["stationary"]["nmse"] - r["hmm"]["nmse"] for r in rows])
            entry["hmm_better_fraction"] = float(np.mean(diff > 0))
            entry["nmse_gain_median"] = float(np.median(diff))
            entry["p_hmm_vs_stationary"] = paired_test([r["hmm"]["nmse"] for r in rows],
                                                       [r["stationary"]["nmse"] for r in rows])["p"]
            entry["p_stationary_vs_single"] = paired_test([r["stationary"]["nmse"] for r in rows],
                                                          [r["single"]["nmse"] for r in rows])["p"]
            summary["regime"][f"T={T},M={M}"] = entry
    rows = tasks_for("iid", 20, 50)
    entry = {}
    for v in VARIANTS:
        nm = [r[v]["nmse"] for r in rows]
        entry[v] = {"nmse_median": float(np.median(nm))}
        if v != "single":
            A = np.array([r[v]["A_mean"] for r in rows])
            entry[v]["A_mean"] = A.mean(axis=0).tolist()
    summary["iid"]["T=20,M=50"] = entry
    return summary


def plot(summary):
    styles = {"hmm": ("BS-GSR, HMM (learned $\\mathbf{A}$)", "black", "v", "-"),
              "stationary": ("BS-GSR, stationary mixture", "tab:orange", "s", "--"),
              "single": ("BS-GSR, single state", "tab:gray", "o", ":")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, T in zip(axes, T_GRID):
        for (v, (label, color, marker, ls)), dx in zip(styles.items(), (-1.0, 0.0, 1.0)):
            e = [summary["regime"][f"T={T},M={M}"][v] for M in M_GRID]
            med, yerr = errorbar_args([{"median": x["nmse_median"], "ci_low": x["nmse_ci"][0],
                                        "ci_high": x["nmse_ci"][1]} for x in e])
            ax.errorbar(np.array(M_GRID) + dx, med, yerr=yerr, color=color, marker=marker, linestyle=ls,
                        label=label, capsize=2, elinewidth=0.8)
        ax.set_title(f"Regime-switching signals, $T={T}$")
        ax.set_xlabel("Sample Size(M)")
        ax.grid(True)
    axes[0].set_ylabel("NMSE")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "hmm_ablation.png", dpi=200)
    plt.close(fig)


HARD_AMP2 = [1.25, 1.5, 2.0]
HARD_SNR = [0.0, 6.0]
HARD_CKPT = RESULTS_DIR / "hmm_temporal_hard_checkpoint.jsonl"
HARD_OUT = RESULTS_DIR / "hmm_temporal_hard_results.json"


def summarize_hard(done):
    summary = {}
    for T in T_GRID:
        for amp2 in HARD_AMP2:
            for snr in HARD_SNR:
                rows = [done[_key(("hard", T, 50, t, amp2, snr))] for t in range(N_TRIALS)]
                entry = {}
                for v in VARIANTS:
                    nm = [r[v]["nmse"] for r in rows]
                    entry[v] = {"nmse_median": float(np.median(nm)), "nmse_mean": float(np.mean(nm))}
                    if v != "single":
                        entry[v]["A_mean"] = np.array([r[v]["A_mean"] for r in rows]).mean(axis=0).tolist()
                        entry[v]["state_acc_mean"] = float(np.mean([r[v]["state_acc"] for r in rows]))
                diff = np.array([r["stationary"]["nmse"] - r["hmm"]["nmse"] for r in rows])
                entry["hmm_better_fraction"] = float(np.mean(diff > 1e-6))
                entry["nmse_gain_median"] = float(np.median(diff))
                entry["nmse_gain_mean"] = float(np.mean(diff))
                entry["p_hmm_vs_stationary"] = paired_test([r["hmm"]["nmse"] for r in rows],
                                                           [r["stationary"]["nmse"] for r in rows])["p"]
                summary[f"T={T},amp={amp2},snr={snr:g}"] = entry
    return summary


def run_hard():
    t0 = time.time()
    done = {}
    if HARD_CKPT.exists():
        with open(HARD_CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
    tasks = [("hard", T, 50, t, a, snr) for T in T_GRID for a in HARD_AMP2 for snr in HARD_SNR for t in range(N_TRIALS)]
    todo = [t for t in tasks if _key(t) not in done]
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(HARD_CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}/{len(tasks)}] {key}: " + " ".join(f"{v}={val[v]['nmse']:.3f}" for v in VARIANTS), flush=True)
    summary = summarize_hard(done)
    with open(HARD_OUT, "w") as f:
        json.dump({"config": {"amp2": HARD_AMP2, "snr_db": HARD_SNR, "T_grid": T_GRID, "M": 50,
                              "n_trials": N_TRIALS, "A_true": A_TRUE.tolist()}, "summary": summary}, f, indent=2)
    print(f"Done in {time.time() - t0:.1f}s")


def main():
    if "hard" in sys.argv[1:]:
        run_hard()
        return
    if "--plot-only" in sys.argv:
        with open(OUT) as f:
            plot(json.load(f)["summary"])
        return
    t0 = time.time()
    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
        print(f"Resuming: {len(done)} results already done")
    tasks = [("regime", T, M, t) for T in T_GRID for M in M_GRID for t in range(N_TRIALS)]
    tasks += [("iid", 20, 50, t) for t in range(N_TRIALS)]
    todo = [t for t in tasks if _key(t) not in done]
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}/{len(tasks)}] {key}: " + " ".join(f"{v}={val[v]['nmse']:.3f}" for v in VARIANTS), flush=True)
    summary = summarize(done)
    config = {"seed": SEED, "N": N, "omega": OMEGA, "snr_db": SNR_DB, "A_true": A_TRUE.tolist(),
              "amplitudes": AMPLITUDES.tolist(), "T_grid": T_GRID, "M_grid": M_GRID, "n_trials": N_TRIALS,
              "num_iter": NUM_ITER, "weibull_shape": 0.5, "weibull_scale": 0.1}
    with open(OUT, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    plot(summary)
    print(json.dumps(summary, indent=1))
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
