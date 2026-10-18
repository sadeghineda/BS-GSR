"""JISG (non-dynamic component): Joint Inference of Signals and Graphs via a
linear Structural Equation Model (SEM), from Ioannidis, Shen & Giannakis,
"Semi-Blind Inference of Topologies and Dynamical Processes over Graphs",
IEEE TSP 2019 (arXiv:1805.06095), Sec. III, Algorithm 1 (Eqs. 7-11).

No official code was released for this paper; this is a from-equations
reimplementation. The "non-dynamic component" refers to the static SEM
estimator (as opposed to the SVARM-based JISGoT for time-varying topologies)
-- appropriate here since the sensor network's topology is static.

y_t = A y_t + eta_t,  z_t = M_t y_t + eps_t
min_{A, {y_t}} sum_t ||y_t - A y_t||^2 + sum_t (mu/M_t)||z_t - M_t y_t||^2
               + lambda1 ||A||_1 + lambda2 ||A||_F^2,  diag(A) = 0

solved by block-coordinate descent: closed-form y-step (Eq. 9's stationary
point, solved exactly rather than via the paper's inner gradient-descent
loop since N is small here) and a per-row elastic-net A-step (Eq. 11).
"""
import numpy as np
from sklearn.linear_model import ElasticNet


def _y_step(z, sai, A, mu):
    """Closed-form solve of Eq. 9's stationary point for every time column.

    z: (Mt, T) observations. sai: (Mt, N) sampling/selection matrix (same
    convention as gsr_vb/bsgsr_hmm.py). A: (N, N)
    current topology estimate. Returns y: (N, T).
    """
    N = A.shape[0]
    Mt = sai.shape[0]
    IminusA = np.eye(N) - A
    lhs = (Mt / mu) * (IminusA.T @ IminusA) + sai.T @ sai
    rhs = sai.T @ z  # (N, T)
    y = np.linalg.solve(lhs, rhs)
    return y


def _a_step(y, candidate_mask, lambda1, lambda2):
    """Per-row elastic-net regression (Eq. 11), restricted to the candidate
    neighbor set given by `candidate_mask` (N, N boolean, symmetric, zero
    diagonal) -- the same assumed neighborhood structure given to BS-GSR.

    y: (N, T). Returns A: (N, N) with zero diagonal and zero outside the mask.
    """
    N, T = y.shape
    A = np.zeros((N, N))
    alpha = (lambda1 + 2 * lambda2) / (2 * T)
    l1_ratio = lambda1 / (lambda1 + 2 * lambda2) if (lambda1 + 2 * lambda2) > 0 else 0.0

    for n in range(N):
        neighbors = np.where(candidate_mask[n])[0]
        if len(neighbors) == 0:
            continue
        X = y[neighbors, :].T  # (T, n_neighbors)
        target = y[n, :]  # (T,)
        if alpha <= 0:
            coef, *_ = np.linalg.lstsq(X, target, rcond=None)
        else:
            model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=False, max_iter=50000, tol=1e-5)
            model.fit(X, target)
            coef = model.coef_
        A[n, neighbors] = coef
    return A


def fit(z, sai, candidate_mask, mu=1e4, lambda1=0.5, lambda2=0.1, max_iter=50, tol=1e-4):
    """Run the JISG block-coordinate descent.

    z: (Mt, T) noisy observations at the sampled nodes (same subset for all
    T, matching this project's experimental convention). sai: (Mt, N)
    sampling matrix. candidate_mask: (N, N) boolean, allowed nonzero support
    of A (symmetric, zero diagonal) -- the assumed neighborhood structure.

    Returns (A, y) with A: (N, N), y: (N, T) the full-graph signal estimate.
    """
    N = sai.shape[1]
    T = z.shape[1]
    A = np.zeros((N, N))
    y = sai.T @ z  # initialize with zero-filled unobserved entries

    for _ in range(max_iter):
        y = _y_step(z, sai, A, mu)
        A_new = _a_step(y, candidate_mask, lambda1, lambda2)
        if np.linalg.norm(A_new - A) < tol * max(1.0, np.linalg.norm(A)):
            A = A_new
            break
        A = A_new

    y = _y_step(z, sai, A, mu)
    return A, y


def select_hyperparameters(z, sai, candidate_mask, theta_full_at_sampled, mu_grid=None,
                            lambda1_grid=None, lambda2_grid=None, holdout_frac=0.3, seed=0):
    """Small cross-validation grid search over (mu, lambda1, lambda2), per the
    original paper's stated tuning approach: hold out a subset of the
    sampled nodes' true values, fit on the rest, and pick the combination
    minimizing reconstruction error on the held-out nodes.

    theta_full_at_sampled: (Mt, T) true values at the sampled nodes (used
    only for hyperparameter selection, not given to the estimator).
    """
    if mu_grid is None:
        mu_grid = [1e2, 1e3, 1e4]
    if lambda1_grid is None:
        lambda1_grid = [0.1, 0.5, 1.0]
    if lambda2_grid is None:
        lambda2_grid = [0.01, 0.1]

    rng = np.random.RandomState(seed)
    Mt = sai.shape[0]
    n_holdout = max(1, int(round(holdout_frac * Mt)))
    holdout_idx = rng.choice(Mt, size=n_holdout, replace=False)
    fit_idx = np.setdiff1d(np.arange(Mt), holdout_idx)

    sai_fit = sai[fit_idx, :]
    z_fit = z[fit_idx, :]

    best_score, best_params = np.inf, (mu_grid[0], lambda1_grid[0], lambda2_grid[0])
    for mu in mu_grid:
        for lambda1 in lambda1_grid:
            for lambda2 in lambda2_grid:
                A, y = fit(z_fit, sai_fit, candidate_mask, mu=mu, lambda1=lambda1,
                           lambda2=lambda2, max_iter=30)
                pred_holdout = sai[holdout_idx, :] @ y
                true_holdout = theta_full_at_sampled[holdout_idx, :]
                score = np.sum((pred_holdout - true_holdout) ** 2) / np.sum(true_holdout ** 2)
                if score < best_score:
                    best_score, best_params = score, (mu, lambda1, lambda2)
    return best_params
