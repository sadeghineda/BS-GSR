"""Comparison with STSRGL (Javaheri et al., IEEE TSP 2024), Section 6.4.7 (Table 10,
Fig. 10). STSRGL is run with the from-equations implementation in
gsr_vb/stsrgl.py; in every trial all methods process exactly the same data.

Datasets (same vertices sampled at every time instant, SNR ~6 dB):
  iid    : the data of Fig. 3 (independent time instants, T=20). Only STSRGL is
           run here; the other methods' results on the same data are read from
           fig3_signal_recovery_results.json / ground_truth_topology_results.json.
  var    : the generative model of STSRGL (Javaheri et al., Sec. V-A) on the
           graphs of Fig. 3: x_t = A x_{t-1} + eps_t, eps_t ~ N(0, L^+) with
           Tr(L)=N, A = Laplace entries on the edges of the graph, divided by its
           spectral norm; each row of X normalized; T=100.
  regime : the regime-switching data of Section 6.4.4 (T=100).
  intel  : the Intel Berkeley Research Lab temperatures (N=51, T=100), each row
           centered and normalized as in Javaheri et al.; random sampling sets
           and noise per trial.

Methods: "hmm" = BS-GSR (gsr_vb/bsgsr_hmm.py, Algorithm 1 of the paper), STSRGL,
JISG. The hyperparameters of STSRGL (sigma_n, alpha0/T, alpha1; tau = 50 as in
the paper), of the extension (Weibull k_w, lambda_w) and of JISG are selected
per dataset on the same validation trials (indices 1000+); Algorithm 1 has no
tunable hyperparameters. For intel the validation trials use the same 100-sample window with
other sampling sets and noise (only one window without gaps is available).

Usage: python -m gsr_vb.experiment_stsrgl [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import itertools
import json
import sys
import time
import warnings
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_fig3_signal_recovery import make_data as make_iid_data
from gsr_vb.experiment_ground_truth_topology import (FIGURE_DIR, M_GRID as IID_M_GRID, N_NEI, RESULTS_DIR, SEED,
                                                     make_graph, nmse_per_timestep)
from gsr_vb.experiment_hmm_temporal import make_regime_data
from gsr_vb.harary import k_regular_harary
from gsr_vb.intel_lab_data import load_temperature_matrix
from gsr_vb.jisg import fit as jisg_fit, select_hyperparameters
from gsr_vb.stats import errorbar_args, median_ci, paired_test
from gsr_vb.stsrgl import stsrgl

N_TRIALS = 20
N_VAL = 5
VAL_OFFSET = 1000
T_TEMPORAL = 100
SNR_DB = 6.0
HMM_ITER = 30
INTEL_P = 10  # Harary neighborhood for N=51 (as in the Intel Lab experiment)
M_GRIDS = {"iid": IID_M_GRID, "var": [30, 50, 70], "regime": [30, 50, 70], "intel": [10, 20, 30, 40]}
TUNE_M = {"iid": 50, "var": 50, "regime": 50, "intel": 20}
ST_GRID = [{"sigma_n": s, "alpha0_rel": a0, "alpha1": a1}
           for s, a0, a1 in itertools.product([0.1, 0.3, 1.0, 3.0, 10.0], [0.01, 0.1, 1.0, 10.0], [1.0, 5.0, 20.0, 100.0])]
HMM_GRID = [{"k_w": k, "lam_w": l} for k in (0.5, 1.0, 2.0) for l in (1e-4, 3e-4, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
METHODS = {"iid": ["stsrgl"], "var": ["hmm", "stsrgl", "jisg"], "regime": ["hmm", "stsrgl", "jisg"],
           "intel": ["hmm", "stsrgl", "jisg"]}

CKPT = RESULTS_DIR / "stsrgl_checkpoint.jsonl"
OUT = RESULTS_DIR / "stsrgl_comparison_results.json"
_INTEL = None


def _sample(rng, N, M):
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    return sai


def _observe(rng, X, sai):
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (SNR_DB / 10))
    return clean + sigma * rng.randn(*clean.shape)


def make_var_data(M, trial):
    rng = np.random.RandomState([SEED, 91, M, trial])
    W, L = make_graph(rng)
    N = L.shape[0]
    L = L * N / np.trace(L)
    lam, U = np.linalg.eigh(L)
    inv_sqrt = np.where(lam > 1e-9, 1 / np.sqrt(np.maximum(lam, 1e-9)), 0.0)
    C = (U * inv_sqrt) @ U.T  # (L^+)^(1/2)
    A = rng.laplace(size=(N, N)) * (W > 0)
    A /= max(np.linalg.norm(A, 2), 1e-12)
    X = np.zeros((N, T_TEMPORAL))
    x = np.zeros(N)
    for t in range(T_TEMPORAL):
        x = A @ x + C @ rng.randn(N)
        X[:, t] = x
    sd = X.std(axis=1, keepdims=True)
    X = (X - X.mean(axis=1, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)
    sai = _sample(rng, N, M)
    return W, X, sai, _observe(rng, X, sai)


def make_intel_data(M, trial):
    global _INTEL
    if _INTEL is None:
        X = load_temperature_matrix(T_TEMPORAL)
        _INTEL = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    rng = np.random.RandomState([SEED, 92, M, trial])
    sai = _sample(rng, _INTEL.shape[0], M)
    return None, _INTEL, sai, _observe(rng, _INTEL, sai)


def get_data(ds, M, trial):
    """Returns (W_true or None, X, sai, Y)."""
    if ds == "iid":
        L, X, sai, Y, _, _ = make_iid_data(15, M, trial)
        return -L * (1 - np.eye(L.shape[0])), X, sai, Y
    if ds == "var":
        return make_var_data(M, trial)
    if ds == "regime":
        X, _, sai, Y = make_regime_data(T_TEMPORAL, M, trial)
        rng = np.random.RandomState([SEED, 77, T_TEMPORAL, M, trial])  # same RNG stream as make_regime_data
        W, _ = make_graph(rng)
        return W, X, sai, Y
    return make_intel_data(M, trial)


def edge_auc(W_true, W_hat):
    iu = np.triu_indices(W_true.shape[0], 1)
    score, label = np.abs(W_hat[iu]), W_true[iu] > 0
    n1, n0 = label.sum(), (~label).sum()
    return float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run_method(method, Y, sai, params, seed):
    N = sai.shape[1]
    T = Y.shape[1]
    harary = k_regular_harary(N, N_NEI if N == 81 else INTEL_P)
    if method == "hmm":
        W, X_hat, _ = bsgsr_hmm(Y, sai, HMM_ITER, **params)
        return W, X_hat
    if method == "stsrgl":
        p = dict(params)
        X_hat, _, L = stsrgl(Y, sai, sigma_n=p["sigma_n"], alpha0=p["alpha0_rel"] * T, alpha1=p["alpha1"])
        return -L * (1 - np.eye(N)), X_hat
    A, X_hat = jisg_fit(Y, sai, harary.astype(bool), *params, max_iter=50)
    return np.abs(A) + np.abs(A).T, X_hat


def _key(task):
    return "|".join(json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    kind, ds = task[:2]
    if kind in ("tune_st", "tune_hmm"):
        _, _, params, trial = task
        _, X, sai, Y = get_data(ds, TUNE_M[ds], trial)
        _, X_hat = run_method("stsrgl" if kind == "tune_st" else "hmm", Y, sai, params, 0)
        return _key(task), nmse_per_timestep(X_hat, X)
    if kind == "tune_jisg":
        _, X, sai, Y = get_data(ds, TUNE_M[ds], VAL_OFFSET)
        harary = k_regular_harary(sai.shape[1], N_NEI if sai.shape[1] == 81 else INTEL_P).astype(bool)
        return _key(task), [float(v) for v in select_hyperparameters(Y, sai, harary, sai @ X, seed=SEED)]
    _, _, method, M, trial, params = task
    W_true, X, sai, Y = get_data(ds, M, trial)
    t0 = time.time()
    W_hat, X_hat = run_method(method, Y, sai, params, SEED + trial)
    out = {"nmse": nmse_per_timestep(X_hat, X), "time": time.time() - t0, "zero_fill": nmse_per_timestep(sai.T @ Y, X)}
    if W_true is not None:
        out["auc"] = edge_auc(W_true, W_hat)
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
            print(f"  [{len(done)}] {key}: {val}", flush=True)


def _tuned(done, ds, kind, grid):
    meds = [float(np.median([done[_key((kind, ds, p, VAL_OFFSET + v))] for v in range(N_VAL)])) for p in grid]
    return grid[int(np.argmin(meds))], meds


def tuned_stsrgl(done, ds):
    return _tuned(done, ds, "tune_st", ST_GRID)


def tuned_hmm(done, ds):
    return _tuned(done, ds, "tune_hmm", HMM_GRID)


def run_tasks(done):
    """Hyperparameter selection on the validation trials."""
    tune = [("tune_st", ds, p, VAL_OFFSET + v) for ds in METHODS for p in ST_GRID for v in range(N_VAL)]
    tune += [("tune_hmm", ds, p, VAL_OFFSET + v) for ds in METHODS if "hmm" in METHODS[ds]
             for p in HMM_GRID for v in range(N_VAL)]
    tune += [("tune_jisg", ds) for ds in METHODS if "jisg" in METHODS[ds]]
    return tune


def tuned_tasks(done):
    tasks = []
    for ds in METHODS:
        st, _ = tuned_stsrgl(done, ds)
        tasks += [("run", ds, "stsrgl", M, t, st) for M in M_GRIDS[ds] for t in range(N_TRIALS)]
        if "hmm" in METHODS[ds]:
            hp, _ = tuned_hmm(done, ds)
            tasks += [("run", ds, "hmm", M, t, hp) for M in M_GRIDS[ds] for t in range(N_TRIALS)]
        if "jisg" in METHODS[ds]:
            jp = done[_key(("tune_jisg", ds))]
            tasks += [("run", ds, "jisg", M, t, jp) for M in M_GRIDS[ds] for t in range(N_TRIALS)]
    return tasks


def summarize(done):
    summary = {}
    stored = json.load(open(RESULTS_DIR / "fig3_signal_recovery_results.json"))["summary"]
    for ds in METHODS:
        st, meds = tuned_stsrgl(done, ds)
        entry = {"M_grid": M_GRIDS[ds], "stsrgl_params": st}
        if "hmm" in METHODS[ds]:
            entry["hmm_params"] = tuned_hmm(done, ds)[0]
        if "jisg" in METHODS[ds]:
            entry["jisg_params"] = done[_key(("tune_jisg", ds))]
        for m in METHODS[ds]:
            params = {"stsrgl": st, "jisg": entry.get("jisg_params"), "hmm": entry.get("hmm_params")}.get(m)
            rows = [[done[_key(("run", ds, m, M, t, params))] for t in range(N_TRIALS)] for M in M_GRIDS[ds]]
            entry[m] = {"nmse_median": [float(np.median([r["nmse"] for r in rr])) for rr in rows],
                        "nmse_ci": [list(median_ci([r["nmse"] for r in rr])) for rr in rows],
                        "time_median": [float(np.median([r["time"] for r in rr])) for rr in rows]}
            if "auc" in rows[0][0]:
                entry[m]["auc_median"] = [float(np.median([r["auc"] for r in rr])) for rr in rows]
                entry[m]["auc_ci"] = [list(median_ci([r["auc"] for r in rr])) for rr in rows]
            entry["zero_fill_median"] = [float(np.median([r["zero_fill"] for r in rr])) for rr in rows]
        if ds == "iid":  # same data as Fig. 3: other methods from the stored results
            entry["bsgsr"] = {"nmse_median": [s["median"] for s in stored["bsgsr_unknown_15"]]}
            entry["jisg"] = {"nmse_median": [s["median"] for s in stored["jisg_15"]]}
        else:  # paired comparisons of the proposed methods with STSRGL
            def per_trial(m, M, field="nmse"):
                params = {"stsrgl": st, "jisg": entry.get("jisg_params"), "hmm": entry.get("hmm_params")}.get(m)
                return [done[_key(("run", ds, m, M, t, params))][field] for t in range(N_TRIALS)]

            # Wilcoxon signed-rank tests of BS-GSR ("hmm") against each competitor
            entry["tests_nmse"] = {c: [paired_test(per_trial("hmm", M), per_trial(c, M)) for M in M_GRIDS[ds]]
                                   for c in ("stsrgl", "jisg")}
            entry["tests_nmse"]["zero_fill"] = [paired_test(per_trial("hmm", M), per_trial("hmm", M, "zero_fill"))
                                                for M in M_GRIDS[ds]]
            if "auc" in done[_key(("run", ds, "hmm", M_GRIDS[ds][0], 0, entry["hmm_params"]))]:
                entry["tests_auc"] = {"stsrgl": [paired_test(per_trial("hmm", M, "auc"), per_trial("stsrgl", M, "auc"),
                                                             lower_is_better=False) for M in M_GRIDS[ds]]}
            entry["hmm_better_than_stsrgl_frac"] = [
                float(np.mean([done[_key(("run", ds, "hmm", M, t, entry["hmm_params"]))]["nmse"]
                               < done[_key(("run", ds, "stsrgl", M, t, st))]["nmse"] for t in range(N_TRIALS)]))
                for M in M_GRIDS[ds]]
        summary[ds] = entry
    return summary


def plot(summary):
    # "hmm" is BS-GSR (Algorithm 1 of the paper)
    styles = {"hmm": ("BS-GSR", "black", "v", "-"), "stsrgl": ("STSRGL", "tab:red", "s", "--"),
              "jisg": ("JISG", "tab:blue", "o", "-.")}
    titles = {"var": "VAR data (model of STSRGL), $T=100$", "regime": "Regime-switching data, $T=100$",
              "intel": "Intel Berkeley temperatures, $T=100$"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, ds in zip(axes, ("var", "regime", "intel")):
        s = summary[ds]
        span = s["M_grid"][-1] - s["M_grid"][0]
        for (m, (label, c, mk, ls)), dx in zip(styles.items(), np.array([-1, 0, 1]) * 0.012 * span):
            med, yerr = errorbar_args([{"median": a, "ci_low": b[0], "ci_high": b[1]}
                                       for a, b in zip(s[m]["nmse_median"], s[m]["nmse_ci"])])
            ax.errorbar(np.array(s["M_grid"]) + dx, med, yerr=yerr, color=c, marker=mk, linestyle=ls, label=label,
                        capsize=2, elinewidth=0.8)
        ax.plot(s["M_grid"], s["zero_fill_median"], color="gray", linestyle=":", label="Zero filling")
        ax.set_title(titles[ds])
        ax.set_xlabel("Sample Size(M)")
        ax.grid(True)
    axes[0].set_ylabel("NMSE")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "stsrgl_comparison.png", dpi=200)
    plt.close(fig)


def main():
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        _execute(run_tasks(done), done)
        _execute(tuned_tasks(done), done)
        print(f"Done in {time.time() - t0:.1f}s")
    summary = summarize(done)
    with open(OUT, "w") as f:
        json.dump({"config": {"seed": SEED, "n_trials": N_TRIALS, "n_val": N_VAL, "T": T_TEMPORAL, "snr_db": SNR_DB,
                              "m_grids": M_GRIDS, "stsrgl_grid": ST_GRID, "hmm_grid": HMM_GRID, "tau": 50},
                   "summary": summary}, f, indent=2)
    plot(summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
