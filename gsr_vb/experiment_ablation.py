"""Ablation study (Section 6.4.5: Figs. 8 and 9).

All variants are BS-GSR of Section 4 (gsr_vb/bsgsr_hmm.py);
in every trial all variants process exactly the same data. Three parts:

  tune  : hyperparameters of each edge-weight prior, selected on validation
          trials (trial indices 1000+, disjoint from the test trials 0..19) of the
          Fig. 3 data at M=50 by the median signal NMSE. The Weibull grid doubles
          as the sensitivity analysis of (k_w, lambda_w).
  prior : Weibull vs. Gaussian (real line, as in Torkamani & Zayyani 2020) vs.
          half-Gaussian (Gaussian restricted to w >= 0) vs. flat prior, each with
          its tuned hyperparameters, on the Fig. 3 data for all M. Reports the
          signal NMSE, the Laplacian NMSE (after the optimal scaling of the
          estimate, since the scale of W is absorbed by lambda_k) and the AUC of
          the learned weights for detecting the true edges.
  R     : number of states R = 1..5 on regime-switching data with 2 and with 3
          true regimes (T=100, M=50), with the R selected by the BIC procedure of
          Section 5 (scalar Gaussian HMM on the M*T observations) and the number
          of states that VB actually uses.

The temporal ablation (single state / stationary mixture / learned A) is in
experiment_hmm_temporal.py. Each result is checkpointed.

Usage: python -m gsr_vb.experiment_ablation [tune|prior|R ...] [--plot-only]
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
from scipy.special import logsumexp
from scipy.stats import rankdata

from gsr_vb.bsgsr_hmm import bsgsr_hmm
from gsr_vb.experiment_fig3_signal_recovery import make_data as make_iid_data
from gsr_vb.experiment_ground_truth_topology import FIGURE_DIR, M_GRID, N, RESULTS_DIR, SEED, make_graph, nmse_per_timestep
from gsr_vb.experiment_hmm_temporal import make_regime_data
from gsr_vb.stats import errorbar_args, median_ci, paired_test

OMEGA = 15
NUM_ITER = 30
N_TRIALS = 20
N_VAL = 10
VAL_OFFSET = 1000
TUNE_M = 50
SCALES = [0.01, 0.03, 0.1, 0.3, 1.0]
TUNE_GRID = ([("weibull", {"k_w": k, "lam_w": s}) for k in (0.5, 1.0, 2.0) for s in SCALES]
             + [("halfgauss", {"lam_w": s}) for s in SCALES]
             + [("gauss", {"lam_w": s}) for s in SCALES]
             + [("flat", {})])
PRIORS = ["weibull", "gauss", "halfgauss", "flat"]
R_GRID = [1, 2, 3, 4, 5]
R_T, R_M = 100, 50
A3_TRUE = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]])
AMP3 = np.array([1.0, 2.0, 4.0])
PAPER_WEIBULL = {"k_w": 0.5, "lam_w": 0.1}  # used in Section 6.4.4

CKPT = RESULTS_DIR / "ablation_checkpoint.jsonl"
OUT = RESULTS_DIR / "ablation_results.json"


def _key(task):
    return "|".join(json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v) for v in task)


def laplacian_metrics(W_hat, L_true):
    L_hat = np.diag(W_hat.sum(axis=1)) - W_hat
    c = np.sum(L_hat * L_true) / max(np.sum(L_hat * L_hat), 1e-300)
    nmse = float(np.sum((c * L_hat - L_true) ** 2) / np.sum(L_true ** 2))
    iu = np.triu_indices(N, 1)
    score, label = W_hat[iu], (L_true[iu] < 0)
    n1, n0 = label.sum(), (~label).sum()
    auc = float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))  # Mann-Whitney
    return nmse, auc


def make_regime3_data(T, M, trial):
    rng = np.random.RandomState([SEED, 79, T, M, trial])
    W, L = make_graph(rng)
    _, U = np.linalg.eigh(L)
    evals, evecs = np.linalg.eig(A3_TRUE.T)
    p = np.real(evecs[:, np.argmin(np.abs(evals - 1))])
    p /= p.sum()
    s = np.empty(T, int)
    s[0] = rng.choice(3, p=p)
    for t in range(1, T):
        s[t] = rng.choice(3, p=A3_TRUE[s[t - 1]])
    X = (U[:, :OMEGA] @ rng.randn(OMEGA, T)) * AMP3[s][None, :]
    idx = np.sort(rng.choice(N, size=M, replace=False))
    sai = np.zeros((M, N))
    sai[np.arange(M), idx] = 1.0
    clean = sai @ X
    sigma = np.sqrt(np.mean(clean ** 2) / 10 ** (6.0 / 10))
    return X, s, sai, clean + sigma * rng.randn(M, T)


def scalar_hmm_bic(Y, R, n_iter=200, tol=1e-6):
    """BIC of Section 5: a scalar Gaussian HMM fitted by EM to the M*T observations
    (each row of Y is one sequence over time); n_params = R^2 + 2R - 1."""
    M, T = Y.shape
    y = Y.ravel()
    if R == 1:
        ll = -0.5 * np.sum(np.log(2 * np.pi * y.var()) + (y - y.mean()) ** 2 / y.var())
    else:
        mu = np.zeros(R)
        var = np.quantile(y ** 2, (np.arange(R) + 0.5) / R) + 1e-6
        A = np.full((R, R), 0.1 / (R - 1))
        np.fill_diagonal(A, 0.9)
        pi = np.full(R, 1.0 / R)
        prev = -np.inf
        for _ in range(n_iter):
            # forward-backward over all M sequences at once, in the log domain
            log_e = -0.5 * (np.log(2 * np.pi * var)[None, None, :]
                            + (Y[:, :, None] - mu[None, None, :]) ** 2 / var[None, None, :])  # (M, T, R)
            log_A = np.log(A)
            la = np.empty((M, T, R))
            lb = np.zeros((M, T, R))
            la[:, 0] = np.log(pi)[None, :] + log_e[:, 0]
            for t in range(1, T):
                la[:, t] = log_e[:, t] + logsumexp(la[:, t - 1, :, None] + log_A[None], axis=1)
            for t in range(T - 2, -1, -1):
                lb[:, t] = logsumexp(log_A[None] + (log_e[:, t + 1] + lb[:, t + 1])[:, None, :], axis=2)
            ll_m = logsumexp(la[:, -1], axis=1)
            ll = float(ll_m.sum())
            g = np.exp(la + lb - ll_m[:, None, None])  # (M, T, R)
            log_xi = (la[:, :-1, :, None] + log_A[None, None] + (log_e[:, 1:] + lb[:, 1:])[:, :, None, :]
                      - ll_m[:, None, None, None])
            xi_sum = np.exp(log_xi).sum(axis=(0, 1))
            G = g.reshape(-1, R)
            w = G.sum(axis=0) + 1e-12
            mu = G.T @ y / w
            var = np.maximum((G * (y[:, None] - mu[None, :]) ** 2).sum(axis=0) / w, 1e-8)
            A = np.maximum(xi_sum / xi_sum.sum(axis=1, keepdims=True), 1e-12)
            pi = np.maximum(g[:, 0].mean(axis=0), 1e-12)
            if ll - prev < tol * abs(ll):
                break
            prev = ll
    return float((R ** 2 + 2 * R - 1) * np.log(M * T) - 2 * ll)


def _run(task):
    warnings.filterwarnings("ignore")
    part = task[0]
    if part in ("tune", "prior"):
        _, prior, kw, M, trial = task
        L, X, sai, Y, _, _ = make_iid_data(OMEGA, M, trial)
        W, X_hat, _ = bsgsr_hmm(Y, sai, NUM_ITER, prior=prior, **kw)
        out = {"nmse": nmse_per_timestep(X_hat, X)}
        if part == "prior":
            out["lap_nmse"], out["auc"] = laplacian_metrics(W, L)
        return _key(task), out
    _, n_regimes, trial = task  # part == "R"
    X, s, sai, Y = (make_regime_data if n_regimes == 2 else make_regime3_data)(R_T, R_M, trial)
    out = {"bic": [scalar_hmm_bic(Y, R) for R in R_GRID]}
    for R in R_GRID:
        _, X_hat, info = bsgsr_hmm(Y, sai, NUM_ITER, R=R, **PAPER_WEIBULL)
        out[f"R{R}"] = {"nmse": nmse_per_timestep(X_hat, X),
                        "states_used": int(np.sum(info["gamma"].sum(axis=0) > 0.01 * R_T))}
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


def tune_tasks():
    return [("tune", p, kw, TUNE_M, VAL_OFFSET + v) for p, kw in TUNE_GRID for v in range(N_VAL)]


def tuned(done):
    """Best hyperparameters of each prior (median validation NMSE) and the full grid."""
    grid, best = [], {}
    for p, kw in TUNE_GRID:
        med = float(np.median([done[_key(("tune", p, kw, TUNE_M, VAL_OFFSET + v))]["nmse"] for v in range(N_VAL)]))
        grid.append({"prior": p, **kw, "val_nmse_median": med})
        if p not in best or med < best[p][1]:
            best[p] = (kw, med)
    return {p: kw for p, (kw, _) in best.items()}, grid


def prior_tasks(best):
    return [("prior", p, best[p], M, t) for p in PRIORS for M in M_GRID for t in range(N_TRIALS)]


def r_tasks():
    return [("R", n, t) for n in (2, 3) for t in range(N_TRIALS)]


def summarize(done, best, grid):
    summary = {"tuned": best, "tune_grid": grid}
    if all(_key(t) in done for t in prior_tasks(best)):
        pr = {}
        for p in PRIORS:
            rows = [[done[_key(("prior", p, best[p], M, t))] for t in range(N_TRIALS)] for M in M_GRID]
            pr[p] = {m: [float(np.median([r[m] for r in rr])) for rr in rows] for m in ("nmse", "lap_nmse", "auc")}
            pr[p].update({m + "_ci": [list(median_ci([r[m] for r in rr])) for rr in rows]
                          for m in ("nmse", "lap_nmse", "auc")})
            # paired comparison with the Weibull prior: fraction of trials in which Weibull is better
            if p != "weibull":
                pr[p]["weibull_better_frac"] = [
                    float(np.mean([done[_key(("prior", "weibull", best["weibull"], M, t))]["nmse"]
                                   < done[_key(("prior", p, best[p], M, t))]["nmse"] for t in range(N_TRIALS)]))
                    for M in M_GRID]
                # Wilcoxon signed-rank tests of the Weibull prior against this prior
                pr[p]["tests"] = {m: [paired_test([done[_key(("prior", "weibull", best["weibull"], M, t))][m]
                                                   for t in range(N_TRIALS)],
                                                  [done[_key(("prior", p, best[p], M, t))][m] for t in range(N_TRIALS)],
                                                  lower_is_better=(m != "auc")) for M in M_GRID]
                                  for m in ("nmse", "lap_nmse", "auc")}
        summary["prior"] = {"M_grid": M_GRID, **pr}
    if all(_key(t) in done for t in r_tasks()):
        rs = {}
        for n in (2, 3):
            rows = [done[_key(("R", n, t))] for t in range(N_TRIALS)]
            bic_choice = [R_GRID[int(np.argmin(r["bic"]))] for r in rows]
            rs[f"{n}_regimes"] = {
                "nmse_median": [float(np.median([r[f"R{R}"]["nmse"] for r in rows])) for R in R_GRID],
                "nmse_iqr": [[float(q) for q in np.percentile([r[f"R{R}"]["nmse"] for r in rows], [25, 75])] for R in R_GRID],
                "nmse_ci": [list(median_ci([r[f"R{R}"]["nmse"] for r in rows])) for R in R_GRID],
                # Wilcoxon signed-rank tests of each R against the true number of regimes
                "tests_vs_true_R": [paired_test([r[f"R{n}"]["nmse"] for r in rows], [r[f"R{R}"]["nmse"] for r in rows])
                                    for R in R_GRID],
                "states_used_mean": [float(np.mean([r[f"R{R}"]["states_used"] for r in rows])) for R in R_GRID],
                "bic_choice_counts": {R: int(bic_choice.count(R)) for R in R_GRID},
            }
        summary["R"] = {"R_grid": R_GRID, "T": R_T, "M": R_M, **rs}
    return summary


def plot(summary):
    labels = {"weibull": "Weibull (proposed)", "gauss": "Gaussian", "halfgauss": "Half-Gaussian ($w\\geq0$)",
              "flat": "Flat ($w\\geq0$)"}
    styles = {"weibull": ("black", "v", "-"), "gauss": ("tab:red", "s", "--"), "halfgauss": ("tab:blue", "o", "-."),
              "flat": ("tab:gray", "x", ":")}
    if "prior" in summary:
        s = summary["prior"]
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        for ax, (m, title) in zip(axes, [("nmse", "Signal NMSE"), ("lap_nmse", "Laplacian NMSE (scaled)"),
                                         ("auc", "Edge-detection AUC")]):
            for p, dx in zip(PRIORS, (-1.5, -0.5, 0.5, 1.5)):
                c, mk, ls = styles[p]
                med, yerr = errorbar_args([{"median": a, "ci_low": b[0], "ci_high": b[1]}
                                           for a, b in zip(s[p][m], s[p][m + "_ci"])])
                ax.errorbar(np.array(s["M_grid"]) + dx, med, yerr=yerr, color=c, marker=mk, linestyle=ls,
                            label=labels[p], capsize=2, elinewidth=0.8)
            ax.set_xlabel("Sample Size(M)")
            ax.set_title(title)
            ax.grid(True)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "ablation_prior.png", dpi=200)
        plt.close(fig)
    if "R" in summary:
        s = summary["R"]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        for n, (c, mk) in zip((2, 3), [("black", "v"), ("tab:orange", "s")]):
            e = s[f"{n}_regimes"]
            med, yerr = errorbar_args([{"median": a, "ci_low": b[0], "ci_high": b[1]}
                                       for a, b in zip(e["nmse_median"], e["nmse_ci"])])
            ax.errorbar(np.array(s["R_grid"]) + (0.05 if n == 3 else -0.05), med, yerr=yerr, color=c, marker=mk,
                        capsize=3, label=f"{n} true regimes")
        ax.set_xlabel("Number of states $R$")
        ax.set_ylabel("NMSE")
        ax.set_xticks(s["R_grid"])
        ax.grid(True)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / "ablation_R.png", dpi=200)
        plt.close(fig)


def main():
    parts = [a for a in sys.argv[1:] if a in ("tune", "prior", "R")] or ["tune", "prior", "R"]
    done = _load()
    if "--plot-only" not in sys.argv:
        t0 = time.time()
        if "tune" in parts or "prior" in parts:
            _execute(tune_tasks(), done)
        if "prior" in parts:
            _execute(prior_tasks(tuned(done)[0]), done)
        if "R" in parts:
            _execute(r_tasks(), done)
        print(f"Done in {time.time() - t0:.1f}s")
    best, grid = tuned(done)
    summary = summarize(done, best, grid)
    config = {"seed": SEED, "N": N, "omega": OMEGA, "num_iter": NUM_ITER, "n_trials": N_TRIALS, "n_val": N_VAL,
              "tune_M": TUNE_M, "R_T": R_T, "R_M": R_M, "A3_true": A3_TRUE.tolist(), "amp3": AMP3.tolist(),
              "R_experiment_weibull": PAPER_WEIBULL}
    with open(OUT, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    plot(summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "tune_grid"}, indent=1))


if __name__ == "__main__":
    main()
