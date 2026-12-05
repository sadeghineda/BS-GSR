"""Selection of the number of states (Section 5, Table 4).

Two criteria are compared for R = 1..5:

  scalar : the procedure of the first version of the paper: a scalar
           Gaussian HMM fitted by EM to the M*T observations, each row of Y
           (sensor) being a separate sequence with its own state path;
           n_params = R^2 + 2R - 1, penalty ln(MT)
           (gsr_vb.experiment_ablation.scalar_hmm_bic).
  graph  : the BIC of the proposed graph-HMM. BS-GSR is fitted with R states,
           and the marginal likelihood of the observations under the fitted
           model (posterior means plugged in) is evaluated exactly by the
           forward algorithm:
             y_t | s_t = k ~ N(0, C_k),  C_k = Psi (<lambda_k> B)^-1 Psi^T + <alpha_n>^-1 I,
           with B = <L> + eps I, transition matrix <A>, and its stationary
           distribution as initial distribution. The parameters that depend
           on R are the R state precisions, the R(R-1) free transition
           probabilities, and the R-1 initial probabilities, i.e.,
           R^2 + R - 1; the edge weights and the noise precision are common to
           all R and cancel in the comparison. Penalty ln(T) (T vector
           observations); ln(MT) is reported as a variant.

Data with a known number of regimes (true R): the data of Fig. 3 (independent
time instants with a single amplitude, true R = 1; T = 20, M = 50), and the
regime-switching data with two and three regimes of Section 6.4.5 (T = 100,
M = 50), 20 trials each. Real data without ground truth: Intel temperatures
(M = 20), electricity load (M = 11), industry returns (M = 20).

Usage: python -m gsr_vb.experiment_bic
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.special import logsumexp

from gsr_vb import experiment_electricity as elec
from gsr_vb import experiment_finance as fin
from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_ablation import make_regime3_data, scalar_hmm_bic
from gsr_vb.experiment_fig3_signal_recovery import make_data as make_iid_data
from gsr_vb.experiment_ground_truth_topology import RESULTS_DIR
from gsr_vb.experiment_hmm_temporal import make_regime_data
from gsr_vb.experiment_stsrgl import get_data

R_GRID = [1, 2, 3, 4, 5]
EPS = 1e-3
DATASETS = {  # name: (true R or None, trials, BS-GSR parameters)
    "iid": (1, list(range(20)), {"k_w": 0.5, "lam_w": 0.03}),
    "regime2": (2, list(range(20)), {"k_w": 0.5, "lam_w": 0.1}),
    "regime3": (3, list(range(20)), {"k_w": 0.5, "lam_w": 0.1}),
    "intel": (None, list(range(20)), {"k_w": 0.5, "lam_w": 0.3}),
    "electricity": (None, None, {"k_w": 1.0, "lam_w": 0.3}),
    "finance": (None, None, {"k_w": 0.5, "lam_w": 0.1}),
}
CKPT = RESULTS_DIR / "bic_checkpoint.jsonl"
OUT = RESULTS_DIR / "bic_results.json"


def trials(ds):
    if ds == "electricity":
        return elec.split()[0]
    if ds == "finance":
        return fin.TEST_YEARS
    return DATASETS[ds][1]


def get(ds, trial):
    """Returns (Y, sai)."""
    if ds == "iid":
        _, _, sai, Y, _, _ = make_iid_data(15, 50, trial)
    elif ds == "regime2":
        _, _, sai, Y = make_regime_data(100, 50, trial)
    elif ds == "regime3":
        _, _, sai, Y = make_regime3_data(100, 50, trial)
    elif ds == "intel":
        _, _, sai, Y = get_data("intel", 20, trial)
    elif ds == "electricity":
        _, _, sai, Y = elec.week_data(trial, 11)
    else:
        _, _, sai, Y = fin.year_data(trial, 20)
    return Y, sai


def graph_hmm_loglik(Y, sai, W, info):
    """Exact log p(Y) of the fitted graph-HMM by the forward algorithm."""
    M, T = Y.shape
    N = W.shape[0]
    B = np.diag(W.sum(axis=1)) - W + EPS * np.eye(N)
    S = sai @ np.linalg.solve(B, sai.T)  # Psi B^-1 Psi^T
    lam = np.asarray(info["E_lambda"])
    R = lam.size
    log_e = np.empty((T, R))
    for k in range(R):
        C = S / lam[k] + np.eye(M) / info["noise_precision"]
        Lc = np.linalg.cholesky(C)
        z = np.linalg.solve(Lc, Y)
        log_e[:, k] = -0.5 * (M * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(Lc))) + np.sum(z ** 2, axis=0))
    if R == 1:
        return float(log_e.sum())
    A = np.asarray(info["A_mean"])
    evals, evecs = np.linalg.eig(A.T)
    pi = np.abs(np.real(evecs[:, np.argmin(np.abs(evals - 1))]))
    pi /= pi.sum()
    la = np.log(pi) + log_e[0]
    logA = np.log(np.maximum(A, 1e-300))
    for t in range(1, T):
        la = log_e[t] + logsumexp(la[:, None] + logA, axis=0)
    return float(logsumexp(la))


def _key(task):
    return "|".join(str(v) for v in task)


def _run(task):
    warnings.filterwarnings("ignore")
    ds, trial = task
    Y, sai = get(ds, trial)
    M, T = Y.shape
    out = {"scalar_bic": [scalar_hmm_bic(Y, R) for R in R_GRID], "loglik": [], "states_used": []}
    for R in R_GRID:
        W, _, info = bsgsr_hmm(Y, sai, 30, R=R, **DATASETS[ds][2])
        out["loglik"].append(graph_hmm_loglik(Y, sai, W, info))
        out["states_used"].append(int(np.sum(info["gamma"].sum(axis=0) > 0.01 * T)))
    k = np.array([R * R + R - 1 for R in R_GRID])
    ll = np.array(out["loglik"])
    out["graph_bic_lnT"] = (-2 * ll + k * np.log(T)).tolist()
    out["graph_bic_lnMT"] = (-2 * ll + k * np.log(M * T)).tolist()
    return _key(task), out


def main():
    done = {}
    if CKPT.exists():
        for line in open(CKPT):
            r = json.loads(line)
            done[r["key"]] = r["value"]
    tasks = [(ds, t) for ds in DATASETS for t in trials(ds)]
    todo = [t for t in tasks if _key(t) not in done]
    t0 = time.time()
    with Pool() as pool:
        for key, val in pool.imap_unordered(_run, todo):
            done[key] = val
            with open(CKPT, "a") as f:
                f.write(json.dumps({"key": key, "value": val}) + "\n")
            print(f"  [{len(done)}] {key}: graph BIC choice {R_GRID[int(np.argmin(val['graph_bic_lnT']))]}, "
                  f"scalar {R_GRID[int(np.argmin(val['scalar_bic']))]}", flush=True)
    print(f"Done in {time.time() - t0:.1f}s")
    res = {}
    for ds, (true_R, _, _) in DATASETS.items():
        rows = [done[_key((ds, t))] for t in trials(ds)]
        e = {"true_R": true_R, "n_trials": len(rows)}
        for crit in ("scalar_bic", "graph_bic_lnT", "graph_bic_lnMT"):
            ch = [R_GRID[int(np.argmin(r[crit]))] for r in rows]
            e[crit] = {str(R): ch.count(R) for R in R_GRID}
        e["states_used_mean"] = np.mean([r["states_used"] for r in rows], axis=0).tolist()
        res[ds] = e
    with open(OUT, "w") as f:
        json.dump({"config": {"R_grid": R_GRID, "eps": EPS}, "summary": res}, f, indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
