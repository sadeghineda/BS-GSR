"""Reconstruction at permanently unobserved vertices (Section 6.4.12, Table 15;
Section 6.4.7, Table 11).

Under fixed sampling, the vertices that are never sampled enter the model only
through the graph. With the same (exchangeable) prior on all edge weights, the
joint distribution of the observations is invariant under any permutation of
the unobserved vertices, so the posterior is invariant as well: no estimator
without vertex-specific side information can distinguish them. BS-GSR starts
from a symmetric graph and all its updates are permutation-equivariant, so its
estimates at all unobserved vertices are identical at every time instant.

For every data set of the paper and the tuned BS-GSR parameters, this script
reports the signal NMSE separately at the observed and at the unobserved
vertices, the relative spread of the estimates across the unobserved vertices
(||x_U - mean_U||_F / ||x_U||_F), and the NMSE at the unobserved vertices of the
best estimate that is identical for all of them, i.e., the oracle mean of the
true values at the unobserved vertices at each time instant (a lower bound for
every estimator that does not distinguish them). As a counterpart, the case
with vertex positions as side information (random geometric graphs, d = 10
nearest-neighbor candidates, Section 6.4.14) breaks the symmetry.

The NMSE is the one of the paper, the mean over t of ||x_hat_t,S - x_t,S||^2 /
||x_t,S||^2, evaluated on all vertices, on the sampled vertices, or on the
unobserved vertices S.
Baseline "mean of sampled": the noisy observations at the sampled vertices and,
at every unobserved vertex, the average of the M observations at the same time
instant. For the data of Table 10 (VAR, regime switching, Intel), STSRGL is run
as well, with the parameters selected in experiment_stsrgl.py.

Usage: python -m gsr_vb.experiment_unobserved
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

from gsr_vb import experiment_electricity as elec
from gsr_vb import experiment_finance as fin
from gsr_vb import experiment_pemsd7 as pems
from gsr_vb import experiment_tradeoff as trade
from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_fig3_signal_recovery import make_data as make_iid_data
from gsr_vb.experiment_ground_truth_topology import RESULTS_DIR
from gsr_vb.experiment_stsrgl import get_data
from gsr_vb.stats import paired_test
from gsr_vb.stsrgl import stsrgl

OUT = RESULTS_DIR / "unobserved_results.json"
CKPT = RESULTS_DIR / "unobserved_checkpoint.jsonl"
SETTINGS = {  # data set: (M values, trials, BS-GSR parameters)
    "iid": ([20, 50, 70], list(range(20)), {"k_w": 0.5, "lam_w": 0.03}),
    "var": ([30, 50, 70], list(range(20)), {"k_w": 0.5, "lam_w": 0.001}),
    "regime": ([30, 50, 70], list(range(20)), {"k_w": 0.5, "lam_w": 0.1}),
    "intel": ([10, 20, 30, 40], list(range(20)), {"k_w": 0.5, "lam_w": 0.3}),
    "pemsd7": ([46, 91], list(range(5)), {"k_w": 0.5, "lam_w": 0.003}),
    "electricity": ([6, 11, 17], None, {"k_w": 1.0, "lam_w": 0.3}),
    "finance": ([10, 20, 29], None, {"k_w": 0.5, "lam_w": 0.1}),
    "rgg_positions": ([49], list(range(10)), None),
}


def trials(ds):
    if ds == "electricity":
        return elec.split()[0]
    if ds == "finance":
        return fin.TEST_YEARS
    return SETTINGS[ds][1]


def get(ds, M, trial):
    """Returns (X, sai, Y)."""
    if ds == "iid":
        _, X, sai, Y, _, _ = make_iid_data(15, M, trial)
    elif ds in ("var", "regime", "intel"):
        _, X, sai, Y = get_data(ds, M, trial)
    elif ds == "pemsd7":
        _, X, sai, Y = pems.day_data(trial, M, 0)
    elif ds == "electricity":
        _, X, sai, Y = elec.week_data(trial, M)
    elif ds == "finance":
        _, X, sai, Y = fin.year_data(trial, M)
    else:
        raise ValueError(ds)
    return X, sai, Y


def nmse(X_hat, X):
    return float(np.mean(np.sum((X_hat - X) ** 2, axis=0) / np.sum(X ** 2, axis=0)))


def metrics(X_hat, X, sai):
    obs = sai.sum(axis=0) > 0
    U = ~obs
    xu = X_hat[U]
    return {"nmse": nmse(X_hat, X), "nmse_obs": nmse(X_hat[obs], X[obs]), "nmse_unobs": nmse(xu, X[U]),
            "spread_unobs": float(np.linalg.norm(xu - xu.mean(axis=0, keepdims=True)) / max(np.linalg.norm(xu), 1e-300))}


def baselines(X, sai, Y):
    obs = sai.sum(axis=0) > 0
    U = ~obs
    X_mean = sai.T @ Y
    X_mean[U] = Y.mean(axis=0)[None, :]
    common = X[U].mean(axis=0, keepdims=True)
    return {"mean_sampled": {"nmse": nmse(X_mean, X), "nmse_unobs": nmse(X_mean[U], X[U])},
            "oracle_common_unobs": nmse(np.repeat(common, U.sum(), axis=0), X[U])}


ST_PARAMS = {ds: v["stsrgl_params"] for ds, v in
             json.load(open(RESULTS_DIR / "stsrgl_comparison_results.json"))["summary"].items() if ds != "iid"}


def _key(task):
    return "|".join(str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    ds, M, trial = task
    if ds == "rgg_positions":
        out = {}
        W, pos, X, s, sai, Y = trade.make_data("scale", 81, trial)
        for name, cand in (("all_pairs", None), ("d10", trade.knn_candidates(pos, 10))):
            lam = 0.03  # selected for N = 81 in experiment_tradeoff.py (both variants)
            _, X_hat, _ = bsgsr_hmm(Y, sai, 30, k_w=0.5, lam_w=lam, candidate=cand)
            out[name] = metrics(X_hat, X, sai)
        out.update(baselines(X, sai, Y))
        return _key(task), out
    X, sai, Y = get(ds, M, trial)
    _, X_hat, _ = bsgsr_hmm(Y, sai, 30, **SETTINGS[ds][2])
    out = {"hmm": metrics(X_hat, X, sai), **baselines(X, sai, Y)}
    if ds in ST_PARAMS:
        p = ST_PARAMS[ds]
        X_st, _, _ = stsrgl(Y, sai, sigma_n=p["sigma_n"], alpha0=p["alpha0_rel"] * Y.shape[1], alpha1=p["alpha1"])
        out["stsrgl"] = metrics(X_st, X, sai)
    return _key(task), out


def main():
    done = {}
    if CKPT.exists():
        for line in open(CKPT):
            r = json.loads(line)
            done[r["key"]] = r["value"]
    tasks = [(ds, M, t) for ds, (Ms, _, _) in SETTINGS.items() for M in Ms for t in trials(ds)]
    todo = [t for t in tasks if _key(t) not in done]
    todo.sort(key=lambda t: t[0] != "pemsd7")  # longest first
    t0 = time.time()
    with Pool(6) as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}", flush=True)
    print(f"Done in {time.time() - t0:.1f}s")
    res = {}
    for ds, (Ms, _, _) in SETTINGS.items():
        e = {}
        for M in Ms:
            rows = [done[_key((ds, M, t))] for t in trials(ds)]
            methods = [m for m in ("hmm", "stsrgl", "all_pairs", "d10") if m in rows[0]]
            m_e = {m: {f: float(np.median([r[m][f] for r in rows])) for f in rows[0][m]} for m in methods}
            for m in methods:
                m_e[m]["spread_unobs_max"] = float(np.max([r[m]["spread_unobs"] for r in rows]))
            m_e["mean_sampled"] = {f: float(np.median([r["mean_sampled"][f] for r in rows]))
                                   for f in ("nmse", "nmse_unobs")}
            m_e["oracle_common_unobs"] = float(np.median([r["oracle_common_unobs"] for r in rows]))
            base = [r["mean_sampled"]["nmse_unobs"] for r in rows]
            base_all = [r["mean_sampled"]["nmse"] for r in rows]
            m_e["tests"] = {}
            for m in methods:
                m_e["tests"][m + "_vs_mean_unobs"] = paired_test([r[m]["nmse_unobs"] for r in rows], base)
                m_e["tests"][m + "_vs_mean_all"] = paired_test([r[m]["nmse"] for r in rows], base_all)
                m_e["tests"][m + "_vs_mean_unobs"]["median_diff_signed"] = float(
                    np.median([r[m]["nmse_unobs"] - b for r, b in zip(rows, base)]))
            if "stsrgl" in methods:
                m_e["tests"]["hmm_vs_stsrgl_unobs"] = paired_test([r["hmm"]["nmse_unobs"] for r in rows],
                                                                  [r["stsrgl"]["nmse_unobs"] for r in rows])
            e[str(M)] = m_e
        res[ds] = e
    with open(OUT, "w") as f:
        json.dump({"summary": res}, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
