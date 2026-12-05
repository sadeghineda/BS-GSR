"""Plug-in versus exact mean-field expectation of the log-determinant term in
the edge-weight update (Appendix A.8, Table 20).

With q(W) = prod_ij q(w_ij), the exact mean-field update of w_ij contains
<ln(1 + r_ij(W_-ij) w_ij)> over the posteriors of all other weights; BS-GSR
evaluates r_ij at their posterior means instead (plug-in). Here the exact
update is computed by Monte Carlo with S = 32 graphs drawn from the current
edge posteriors (gsr_vb.bsgsr_hmm, logdet_mc=32), and both variants are run on
the same data:

  iid    : the data of Fig. 3 (N=81, T=20), M in {20, 50, 81},
           (k_w, lambda_w) = (0.5, 0.03) as in the paper
  regime : the regime-switching data of Section 6.4.4 (T=100), M in {30, 50, 70},
           (k_w, lambda_w) = (0.5, 0.1) as in the paper

20 trials each. Reported: signal NMSE, Laplacian NMSE (optimal scaling) and
edge AUC of both variants with paired Wilcoxon tests; the relative difference
of the learned weights; the coefficient of variation of r_ij under q and the
ratio of the plug-in r_ij to its posterior mean (median over the edges, last
iteration); and the relative change of <W> per iteration (convergence).

Usage: python -m gsr_vb.experiment_logdet [--plot-only]
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ablation import laplacian_metrics
from gsr_vb.experiment_fig3_signal_recovery import make_data as make_iid_data
from gsr_vb.experiment_ground_truth_topology import RESULTS_DIR, SEED, nmse_per_timestep
from gsr_vb.experiment_stsrgl import get_data
from gsr_vb.stats import median_ci, paired_test

S = 32
NUM_ITER = 30
N_TRIALS = 20
SETTINGS = {"iid": ([20, 50, 81], {"k_w": 0.5, "lam_w": 0.03}),
            "regime": ([30, 50, 70], {"k_w": 0.5, "lam_w": 0.1})}
CKPT = RESULTS_DIR / "logdet_checkpoint.jsonl"
OUT = RESULTS_DIR / "logdet_results.json"


def _key(task):
    return "|".join(str(v) for v in task)


def data(ds, M, trial):
    if ds == "iid":
        L, X, sai, Y, _, _ = make_iid_data(15, M, trial)
        return L, X, sai, Y
    W, X, sai, Y = get_data("regime", M, trial)
    return np.diag(W.sum(axis=1)) - W, X, sai, Y


def _run(task):
    warnings.filterwarnings("ignore")
    ds, M, trial = task
    L, X, sai, Y = data(ds, M, trial)
    kw = SETTINGS[ds][1]
    out = {}
    Ws = {}
    for name, mc in (("plugin", 0), ("mc", S)):
        h = []
        t0 = time.perf_counter()
        W, X_hat, _ = bsgsr_hmm(Y, sai, NUM_ITER, logdet_mc=mc, mc_seed=trial, history=h, **kw)
        lap, auc = laplacian_metrics(W, L)
        out[name] = {"nmse": nmse_per_timestep(X_hat, X), "lap_nmse": lap, "auc": auc,
                     "time": time.perf_counter() - t0, "rel_change_W": [r["rel_change_W"] for r in h]}
        if mc:
            out[name]["r_cv_median"] = h[-1]["r_cv_median"]
            out[name]["r_plugin_over_mean_median"] = h[-1]["r_plugin_over_mean_median"]
        Ws[name] = W
    out["rel_diff_W"] = float(np.linalg.norm(Ws["mc"] - Ws["plugin"]) / np.linalg.norm(Ws["plugin"]))
    return _key(task), out


def tasks():
    return [(ds, M, t) for ds, (Ms, _) in SETTINGS.items() for M in Ms for t in range(N_TRIALS)]


def _load():
    done = {}
    if CKPT.exists():
        with open(CKPT) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec["value"]
    return done


def main():
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        todo = [t for t in tasks() if _key(t) not in done]
        with Pool() as pool:
            for key, val in pool.imap_unordered(_run, todo):
                done[key] = val
                with open(CKPT, "a") as f:
                    f.write(json.dumps({"key": key, "value": val}) + "\n")
                print(f"  [{len(done)}] {key}: nmse {val['plugin']['nmse']:.4f}/{val['mc']['nmse']:.4f} "
                      f"dW {val['rel_diff_W']:.3f}", flush=True)
        print(f"Done in {time.time() - t0:.1f}s")
    res = {}
    for ds, (Ms, kw) in SETTINGS.items():
        e = {"M_grid": Ms, "weibull": kw}
        for M in Ms:
            rows = [done[_key((ds, M, t))] for t in range(N_TRIALS)]
            m = {}
            for v in ("plugin", "mc"):
                m[v] = {f: float(np.median([r[v][f] for r in rows])) for f in ("nmse", "lap_nmse", "auc", "time")}
                m[v]["nmse_ci"] = list(median_ci([r[v]["nmse"] for r in rows]))
                trace = np.array([r[v]["rel_change_W"] for r in rows])
                m[v]["rel_change_W_median_at_iter"] = {str(i + 1): float(np.median(trace[:, i]))
                                                       for i in (0, 4, 9, 19, NUM_ITER - 2)}
            m["mc"]["r_cv_median"] = float(np.median([r["mc"]["r_cv_median"] for r in rows]))
            m["mc"]["r_plugin_over_mean_median"] = float(np.median([r["mc"]["r_plugin_over_mean_median"]
                                                                    for r in rows]))
            m["rel_diff_W_median"] = float(np.median([r["rel_diff_W"] for r in rows]))
            m["tests_plugin_vs_mc"] = {f: paired_test([r["plugin"][f] for r in rows], [r["mc"][f] for r in rows],
                                                      lower_is_better=(f != "auc"))
                                       for f in ("nmse", "lap_nmse", "auc")}
            e[str(M)] = m
        res[ds] = e
    with open(OUT, "w") as f:
        json.dump({"config": {"seed": SEED, "S": S, "num_iter": NUM_ITER, "n_trials": N_TRIALS}, "summary": res},
                  f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
