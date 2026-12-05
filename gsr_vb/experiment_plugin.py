"""Plug-in ablation of the signal variance in the edge update (Section 4.1,
difference (ii); Section 6.4.5, Table 8).

BS-GSR (full) uses E[(x_ti - x_tj)^2] = (mu_ti - mu_tj)^2 + Var(x_ti - x_tj) in
the edge-weight posterior; the plug-in variant drops the variance term, as a
joint MAP method does (gsr_vb.bsgsr_hmm, plug_in=True). Everything else is
identical, and both variants process the same data (Fig. 3 data, N=81, T=20).

The Weibull parameters of each variant are selected on the validation trials
of the prior ablation (experiment_ablation.py: indices 1000+, M=50, median
signal NMSE, same grid). For the full model this reproduces the tuned value of
the ablation, (k_w, lambda_w) = (0.5, 0.03).

Besides the signal NMSE, the Laplacian NMSE (after optimal scaling) and the
edge-detection AUC, the pairs of vertices are split by whether both, one or
none of the two vertices are observed, and for each group we report
  * the AUC within the group, and
  * the mean learned weight on the true non-edges of the group, relative to
    the mean learned weight on the true edges of the whole graph (scale free;
    large values = spurious connections).

Usage: python -m gsr_vb.experiment_plugin [--plot-only]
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
from scipy.stats import rankdata

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ablation import (N_TRIALS, N_VAL, NUM_ITER, OMEGA, SCALES, TUNE_M, VAL_OFFSET,
                                        laplacian_metrics)
from gsr_vb.experiment_fig3_signal_recovery import make_data
from gsr_vb.experiment_ground_truth_topology import M_GRID, N, RESULTS_DIR, SEED, nmse_per_timestep
from gsr_vb.stats import median_ci, paired_test

VARIANTS = {"full": False, "plugin": True}
TUNE_GRID = [{"k_w": k, "lam_w": s} for k in (0.5, 1.0, 2.0) for s in SCALES]
GROUPS = ("obs_obs", "obs_unobs", "unobs_unobs")
CKPT = RESULTS_DIR / "plugin_checkpoint.jsonl"
OUT = RESULTS_DIR / "plugin_results.json"


def _key(task):
    return "|".join(json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v) for v in task)


def _auc(score, label):
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def group_metrics(W_hat, L_true, observed):
    iu, ju = np.triu_indices(N, 1)
    score, edge = W_hat[iu, ju], L_true[iu, ju] < 0
    n_obs = observed[iu].astype(int) + observed[ju].astype(int)
    edge_mean = max(score[edge].mean(), 1e-300)
    out = {}
    for g, n in zip(GROUPS, (2, 1, 0)):
        sel = n_obs == n
        out[g] = {"auc": _auc(score[sel], edge[sel]),
                  "nonedge_rel_weight": float(score[sel & ~edge].mean() / edge_mean)}
    return out


def _run(task):
    warnings.filterwarnings("ignore")
    part, variant, kw, M, trial = task
    L, X, sai, Y, _, _ = make_data(OMEGA, M, trial)
    W, X_hat, _ = bsgsr_hmm(Y, sai, NUM_ITER, plug_in=VARIANTS[variant], **kw)
    out = {"nmse": nmse_per_timestep(X_hat, X)}
    if part == "test":
        out["lap_nmse"], out["auc"] = laplacian_metrics(W, L)
        out["groups"] = group_metrics(W, L, sai.sum(axis=0) > 0)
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
            print(f"  [{len(done)}] {key}: nmse={val['nmse']:.4f}", flush=True)


def tune_tasks():
    return [("tune", v, kw, TUNE_M, VAL_OFFSET + i) for v in VARIANTS for kw in TUNE_GRID for i in range(N_VAL)]


def tuned(done):
    best, grid = {}, []
    for v in VARIANTS:
        for kw in TUNE_GRID:
            med = float(np.median([done[_key(("tune", v, kw, TUNE_M, VAL_OFFSET + i))]["nmse"] for i in range(N_VAL)]))
            grid.append({"variant": v, **kw, "val_nmse_median": med})
            if v not in best or med < best[v][1]:
                best[v] = (kw, med)
    return {v: kw for v, (kw, _) in best.items()}, grid


def test_tasks(best):
    return [("test", v, best[v], M, t) for v in VARIANTS for M in M_GRID for t in range(N_TRIALS)]


def summarize(done, best):
    res = {"M_grid": M_GRID, "tuned": best}
    rows = {v: [[done[_key(("test", v, best[v], M, t))] for t in range(N_TRIALS)] for M in M_GRID] for v in VARIANTS}
    for v in VARIANTS:
        s = {m: [float(np.median([r[m] for r in rr])) for rr in rows[v]] for m in ("nmse", "lap_nmse", "auc")}
        s.update({m + "_ci": [list(median_ci([r[m] for r in rr])) for rr in rows[v]] for m in ("nmse", "lap_nmse", "auc")})
        s["groups"] = {g: {m: [float(np.nanmedian([r["groups"][g][m] for r in rr])) for rr in rows[v]]
                           for m in ("auc", "nonedge_rel_weight")} for g in GROUPS}
        res[v] = s
    # paired tests of the full model against the plug-in variant
    res["tests"] = {m: [paired_test([r[m] for r in rf], [r[m] for r in rp], lower_is_better=(m != "auc"))
                        for rf, rp in zip(rows["full"], rows["plugin"])] for m in ("nmse", "lap_nmse", "auc")}
    res["tests_groups"] = {g: {m: [paired_test([r["groups"][g][m] for r in rf], [r["groups"][g][m] for r in rp],
                                               lower_is_better=(m != "auc"))
                                   for rf, rp in zip(rows["full"], rows["plugin"])]
                               for m in ("auc", "nonedge_rel_weight")} for g in GROUPS}
    return res


def main():
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        _execute(tune_tasks(), done)
        _execute(test_tasks(tuned(done)[0]), done)
        print(f"Done in {time.time() - t0:.1f}s")
    best, grid = tuned(done)
    summary = summarize(done, best)
    config = {"seed": SEED, "N": N, "omega": OMEGA, "num_iter": NUM_ITER, "n_trials": N_TRIALS, "n_val": N_VAL,
              "tune_M": TUNE_M, "tune_grid": grid}
    with open(OUT, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("tuned", "full", "plugin")}, indent=1))


if __name__ == "__main__":
    main()
