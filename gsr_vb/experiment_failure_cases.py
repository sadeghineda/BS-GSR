"""Challenging regimes (Section 6.4.3, Figs. 5 and 6): BS-GSR under high noise
and very sparse observations.

Same synthetic setup as Fig. 3 (Bernoulli/Kronecker graph, N=81, K=20,
bandlimited signals on the 15 lowest-frequency eigenvectors, M random nodes),
with one factor varied per scenario:

  (a) noise:          SNR in {-10, -5, 0, 5, 10, 15, 20} dB, M=50
  (b) sparse:         observed share of nodes in {20, 30, 40, 50} %
                      (M = 16, 24, 32, 41),                 SNR=6 dB

Methods: BS-GSR (unknown topology), BS-GSR with the ground-truth topology,
JISG (hyperparameters as tuned for Fig. 3), VB-based (port of the authors'
MATLAB code, settings of main_GSP_VB.m), and zero-filling of the
unobserved nodes as a no-recovery reference. Each (scenario, setting, trial)
result is checkpointed, so an interrupted run resumes where it stopped.

Usage: python -m gsr_vb.experiment_failure_cases [scenario ...] [--plot-only]
(default: all scenarios; e.g. "noise" runs and plots only the noise sweep)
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
from gsr_vb.experiment_ground_truth_topology import (
    FIGURE_DIR, K, N, N_NEI, NUM_ITER, RESULTS_DIR, SEED, WEIBULL, make_graph, nmse_per_timestep,
)
from gsr_vb.harary import k_regular_harary
from gsr_vb.jisg import fit as jisg_fit
from gsr_vb.stats import errorbar_args, median_with_ci, paired_test
from gsr_vb.vb_based import vb_based

OMEGA = 15
N_TRIALS = 20  # as in Fig. 3
JISG_PARAMS = (100.0, 0.1, 0.01)  # tuned by cross-validation for Fig. 3 (both bandwidths)
SCENARIOS = {
    "noise": {"param": "snr_db", "values": [-10, -5, 0, 5, 10, 15, 20], "M": 50, "snr_db": None, "p": 0.0},
    "sparse": {"param": "ratio", "values": [20, 30, 40, 50], "M": None, "snr_db": 6.0, "p": 0.0},
}
METHODS = ("bsgsr_unknown", "bsgsr_true_topology", "jisg", "vb_based", "zero_fill")
CKPT = RESULTS_DIR / "failure_cases_checkpoint.jsonl"
OUT = RESULTS_DIR / "failure_cases_results.json"


def make_data(M, snr_db, p, seed):
    rng = np.random.RandomState(seed)
    W, L = make_graph(rng)
    _, U = np.linalg.eigh(L)
    n_rough = int(round(p * K))  # last n_rough time steps are in the high-frequency regime
    X = np.empty((N, K))
    for k in range(K):
        band = U[:, OMEGA:2 * OMEGA] if k >= K - n_rough else U[:, :OMEGA]
        X[:, k] = band @ rng.randn(OMEGA)
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (snr_db / 10))
    Y = clean + sigma * rng.randn(M, K)
    return W, X, sai, Y


def _key(scenario, value, trial):
    return f"{scenario}|{value}|{trial}"


def _run(task):
    warnings.filterwarnings("ignore")
    scenario, i, value, trial = task
    cfg = dict(SCENARIOS[scenario])
    cfg[cfg["param"]] = value
    if cfg["param"] == "ratio":
        cfg["M"] = int(value * N / 100 + 0.5)  # share of observed nodes (%) -> M
    W, X, sai, Y = make_data(cfg["M"], cfg["snr_db"], cfg["p"], [SEED, 10, list(SCENARIOS).index(scenario), i, trial])
    adj = k_regular_harary(N, N_NEI).astype(float)
    out = {}
    _, x_u, _ = bsgsr_hmm(Y, sai, NUM_ITER, **WEIBULL)
    out["bsgsr_unknown"] = nmse_per_timestep(x_u, X)
    _, x_k, _ = bsgsr_hmm(Y, sai, NUM_ITER, W_known=W, **WEIBULL)
    out["bsgsr_true_topology"] = nmse_per_timestep(x_k, X)
    _, y_j = jisg_fit(Y, sai, adj.astype(bool), *JISG_PARAMS, max_iter=50)
    out["jisg"] = nmse_per_timestep(y_j, X)
    vb_adj = N_NEI * np.eye(N) - k_regular_harary(N, N_NEI)  # as in main_GSP_VB.m
    _, x_vb = vb_based(Y, vb_adj, sai, 10, rng=np.random.RandomState([SEED, trial, 2]))
    out["vb_based"] = nmse_per_timestep(x_vb, X)
    out["zero_fill"] = nmse_per_timestep(sai.T @ Y, X)
    return _key(scenario, value, trial), out


def _run_bsgsr_only(task):
    """Recompute only the two BS-GSR variants of one checkpointed task, on
    exactly the data and random state of _run (used after a change of the
    BS-GSR code; the other methods' results are kept)."""
    warnings.filterwarnings("ignore")
    scenario, i, value, trial = task
    cfg = dict(SCENARIOS[scenario])
    cfg[cfg["param"]] = value
    if cfg["param"] == "ratio":
        cfg["M"] = int(value * N / 100 + 0.5)
    W, X, sai, Y = make_data(cfg["M"], cfg["snr_db"], cfg["p"], [SEED, 10, list(SCENARIOS).index(scenario), i, trial])
    _, x_u, _ = bsgsr_hmm(Y, sai, NUM_ITER, **WEIBULL)
    _, x_k, _ = bsgsr_hmm(Y, sai, NUM_ITER, W_known=W, **WEIBULL)
    return _key(scenario, value, trial), {"bsgsr_unknown": nmse_per_timestep(x_u, X),
                                          "bsgsr_true_topology": nmse_per_timestep(x_k, X),
                                          "zero_fill": nmse_per_timestep(sai.T @ Y, X)}


def rerun_bsgsr():
    """--rerun-bsgsr: recompute the BS-GSR entries of every checkpointed task,
    check via the zero-filling NMSE that the data are identical, and rewrite
    the checkpoint and the results."""
    with open(CKPT) as f:
        done = {rec["key"]: rec["value"] for rec in map(json.loads, f)}
    tasks = [(sc, i, v, t) for sc, cfg in SCENARIOS.items() for i, v in enumerate(cfg["values"])
             for t in range(N_TRIALS) if _key(sc, v, t) in done]
    with Pool() as pool:
        for n, (key, new) in enumerate(pool.imap_unordered(_run_bsgsr_only, tasks), 1):
            assert abs(new.pop("zero_fill") - done[key]["zero_fill"]) < 1e-12, f"data differ for {key}"
            done[key].update(new)
            print(f"  [{n}/{len(tasks)}] {key}: unknown={new['bsgsr_unknown']:.3f} true={new['bsgsr_true_topology']:.3f}",
                  flush=True)
    with open(CKPT, "w") as f:
        for key, val in done.items():
            f.write(json.dumps({"key": key, "value": val}) + "\n")
    selected = sorted({k.split("|")[0] for k in done}, key=list(SCENARIOS).index)
    summary = summarize(done, selected)
    with open(OUT) as f:
        config = json.load(f)["config"]
    with open(OUT, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    plot(summary)


def summarize(done, selected):
    summary = {}
    for scenario, cfg in SCENARIOS.items():
        if scenario not in selected:
            continue
        summary[scenario] = {"param": cfg["param"], "values": cfg["values"]}
        for m in METHODS:
            rows = [[done[_key(scenario, v, t)][m] for t in range(N_TRIALS)] for v in cfg["values"]]
            summary[scenario][m] = [{**median_with_ci(r), "mean": float(np.mean(r)),
                                     "std": float(np.std(r))} for r in rows]
        # Wilcoxon signed-rank tests of BS-GSR against each competitor (same trials)
        summary[scenario]["tests"] = {
            c: [paired_test([done[_key(scenario, v, t)]["bsgsr_unknown"] for t in range(N_TRIALS)],
                            [done[_key(scenario, v, t)][c] for t in range(N_TRIALS)]) for v in cfg["values"]]
            for c in ("jisg", "vb_based", "zero_fill")}
    return summary


def plot(summary):
    """One figure per scenario (figures/failure_<scenario>.png), in the
    style of Fig. 3, with median NMSE over the trials."""
    labels = {"noise": "SNR (dB)", "sparse": "Observed nodes (% of N)"}
    titles = {"noise": "NMSE versus SNR ($M=50$, $\\omega$=15)",
              "sparse": "NMSE for very sparse observations (SNR $\\approx$ 6 dB)"}
    styles = [("jisg", "JISG($\\omega$=15)", "red", "o", "-"),
              ("vb_based", "VB-based($\\omega$=15)", "blue", "^", "-"),
              ("bsgsr_unknown", "BS-GSR($\\omega$=15)", "black", "v", "-"),
              ("bsgsr_true_topology", "BS-GSR, ground-truth topology($\\omega$=15)", "purple", "*", "--")]
    hidden = {"noise": {"bsgsr_true_topology"}}  # ground-truth topology not shown in the noise plot
    for scenario, s in summary.items():
        plt.figure(figsize=(6.4, 4.8))
        span = s["values"][-1] - s["values"][0]
        for (key, label, color, marker, ls), dx in zip(styles, np.array([-1.5, -0.5, 0.5, 1.5]) * 0.008 * span):
            if key in s and key not in hidden.get(scenario, set()):
                med, yerr = errorbar_args(s[key])
                plt.errorbar(np.array(s["values"]) + dx, med, yerr=yerr, color=color, marker=marker, linestyle=ls,
                             label=label, capsize=2, elinewidth=0.8)
        plt.axhline(1.0, color="gray", linestyle=":", label="All-zero estimate (NMSE = 1)")
        if scenario == "noise":
            plt.yscale("log")  # JISG reaches NMSE ~7 at -10 dB; log scale keeps all curves readable
            ticks = [0.3, 0.5, 1, 2, 5]
            plt.yticks(ticks, [f"{t:g}" for t in ticks])
            plt.minorticks_off()
            plt.grid(True, which="major", axis="y")
        plt.xlabel(labels[scenario])
        plt.ylabel("NMSE")
        plt.title(titles[scenario])
        plt.grid(True)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / f"failure_{scenario}.png", dpi=200)
        plt.close()


def main():
    if "--rerun-bsgsr" in sys.argv:
        rerun_bsgsr()
        return
    selected = [a for a in sys.argv[1:] if a in SCENARIOS] or list(SCENARIOS)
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
    tasks = [(sc, i, v, t) for sc, cfg in SCENARIOS.items() if sc in selected for i, v in enumerate(cfg["values"])
             for t in range(N_TRIALS)]
    todo = [t for t in tasks if _key(t[0], t[2], t[3]) not in done]
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}/{len(tasks)}] {key}: " + " ".join(f"{m}={val[m]:.3f}" for m in METHODS), flush=True)

    summary = summarize(done, selected)
    config = {"seed": SEED, "N": N, "K": K, "omega": OMEGA, "n_trials": N_TRIALS, "num_iter": NUM_ITER,
              "n_nei": N_NEI, "jisg_params": JISG_PARAMS, "scenarios": SCENARIOS}
    if OUT.exists():  # keep the results of scenarios run earlier
        with open(OUT) as f:
            summary = {**json.load(f)["summary"], **summary}
    with open(OUT, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    plot(summary)
    for scenario, s in summary.items():
        print(f"\n{scenario} ({s['param']}): " + "  ".join(f"{m}" for m in METHODS))
        for i, v in enumerate(s["values"]):
            print(f"  {v:>6}: " + "  ".join(f"{s[m][i]['median']:.3f}" for m in METHODS))
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
