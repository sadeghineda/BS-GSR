"""BS-GSR (Algorithm 1 of the paper): Bayesian spatiotemporal graph signal
recovery with a hidden Markov model over the latent states and a data-driven
graph update.

Implements the variational updates derived in Appendix A of the paper:

  y_t = Psi x_t + n_t,  n_t ~ N(0, alpha_n^-1 I)
  x_t | s_t = k ~ N(0, (lambda_k B)^-1),  B = L + eps I
  s_t | s_{t-1} = j ~ Cat(A_j.),  s_1 ~ Cat(pi)

with structured mean-field q(s_1:T) q(A) q(pi) prod_k q(lambda_k) prod_t q(x_t)
q(W) q(alpha_n). One VB iteration runs, in this order: (iv) signal, (v) noise,
(iii) state precisions, (i) forward-backward, (ii) transition matrix,
(vi) edge weights.

Ablations: stationary=True ties both rows of A (stationary mixture of the
states, see Appendix A.8); R=1 gives a single state.
"""
import time

import numpy as np
from scipy.special import digamma, logsumexp

A0 = B0 = 1e-6  # non-informative Gamma priors, as in the paper


def _forward_backward(log_e, log_pi, log_A):
    """Log-domain forward-backward. log_e: (T, R) expected emission log-likelihoods.
    Returns gamma (T, R) and xi (T-1, R, R) with xi[t-1, j, k] = q(s_{t-1}=j, s_t=k)."""
    T, R = log_e.shape
    log_alpha = np.empty((T, R))
    log_beta = np.zeros((T, R))
    log_alpha[0] = log_pi + log_e[0]
    for t in range(1, T):
        log_alpha[t] = log_e[t] + logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)
    for t in range(T - 2, -1, -1):
        log_beta[t] = logsumexp(log_A + (log_e[t + 1] + log_beta[t + 1])[None, :], axis=1)
    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    log_xi = (log_alpha[:-1, :, None] + log_A[None, :, :]
              + (log_e[1:] + log_beta[1:])[:, None, :])
    log_xi -= logsumexp(log_xi.reshape(T - 1, -1), axis=1)[:, None, None]
    return np.exp(log_gamma), np.exp(log_xi)


def _dirichlet_log_mean(eta):
    """E[ln p] under Dir(eta), row-wise."""
    return digamma(eta) - digamma(eta.sum(axis=-1, keepdims=True))


def _edge_prior(prior, grid, lam_w, k_w):
    """Log prior of an edge weight on the grid (up to a constant)."""
    if prior == "weibull":
        return (k_w - 1) * np.log(grid) - (grid / lam_w) ** k_w
    if prior in ("gauss", "halfgauss"):  # N(0, lam_w^2), on the real line / truncated to w >= 0
        return -0.5 * (grid / lam_w) ** 2
    if prior == "flat":
        return np.zeros_like(grid)
    raise ValueError(prior)


def bsgsr_hmm(Y, sai, num_iter=30, R=2, stationary=False, W_known=None, candidate=None,
              lam_w=0.1, k_w=0.5, eta=1.0, eps=1e-3, grid_size=400, w_max=4.0, prior="weibull",
              profile=None):
    """Y: (M, T) observations; sai: (M, N) sampling matrix.

    W_known: true adjacency (ground-truth-topology baseline) or None to learn it.
    candidate: (N, N) boolean mask of allowed edges (default: all pairs).
    lam_w, k_w: scale and shape of the Weibull prior on the edge weights.
    prior: "weibull" (proposed), "gauss" (zero-mean Gaussian with standard
    deviation lam_w on the real line, the prior of Torkamani & Zayyani 2020;
    each weight is restricted to 1 + r_ij w_ij > 0, where det(B) stays
    positive), "halfgauss" (the same Gaussian truncated to w >= 0) or "flat"
    (uniform on [0, w_max]); k_w is used only by "weibull".
    eta: Dirichlet concentration of the priors on pi and on each row of A.
    profile: optional dict; if given, the time spent in each step is accumulated in it
    (keys signal, noise, precisions, states, edges).

    Returns (W, X_hat, info); info holds the posterior mean and standard
    deviation of A, the state marginals gamma, and E[lambda_k], with states
    ordered by decreasing E[lambda_k] (state 1 = lowest signal energy).
    """
    M, T = Y.shape
    N = sai.shape[1]
    StS = sai.T @ sai
    StY = sai.T @ Y
    if candidate is None:
        candidate = ~np.eye(N, dtype=bool)
    iu, ju = np.where(np.triu(candidate, 1))
    W = np.array(W_known, dtype=float) if W_known is not None else 0.5 * np.triu(candidate, 1).astype(float)
    W = np.maximum(W, W.T)
    grid = np.geomspace(1e-4, w_max, grid_size)
    if prior == "gauss":  # mirror the log-spaced grid onto the negative weights
        grid = np.concatenate([-grid[::-1], grid])
    dgrid = np.gradient(grid)
    log_prior_w = _edge_prior(prior, grid, lam_w, k_w)

    # initialization: k-means (R clusters) on the log-energy of the observations,
    # lowest-energy cluster -> state 0; soft labels 0.9 / 0.1
    energy = np.sum(Y ** 2, axis=0)
    gamma = np.full((T, R), 1.0 / R)
    if R > 1:
        le = np.log(energy + 1e-12)
        centers = np.quantile(le, (np.arange(R) + 0.5) / R)
        for _ in range(100):
            labels = np.argmin(np.abs(le[:, None] - centers[None, :]), axis=1)
            new = np.array([le[labels == k].mean() if np.any(labels == k) else centers[k] for k in range(R)])
            if np.allclose(new, centers):
                break
            centers = new
        labels = np.argsort(np.argsort(centers))[labels]  # relabel by increasing energy
        gamma[:] = 0.1 / (R - 1)
        gamma[np.arange(T), labels] = 0.9
    xi = np.einsum("tj,tk->tjk", gamma[:-1], gamma[1:])
    # initial precisions inversely proportional to the mean observation energy of each
    # initial state group (mean 1), so that the states start apart
    E_lam = (gamma.sum(axis=0) / (gamma.T @ energy)) if R > 1 else np.ones(1)
    E_lam = E_lam / E_lam.mean()
    E_alpha = 1.0
    eta_A = eta + xi.sum(axis=0)
    eta_pi = eta + gamma[0]

    clock = [time.perf_counter()]

    def tick(step):
        if profile is not None:
            now = time.perf_counter()
            profile[step] = profile.get(step, 0.0) + now - clock[0]
            clock[0] = now

    for _ in range(num_iter):
        tick("other")
        B = np.diag(W.sum(axis=1)) - W + eps * np.eye(N)
        lam_bar = gamma @ E_lam  # (T,)

        # (iv) signal: q(x_t) = N(mu_t, Sigma_t)
        mu = np.empty((N, T))
        Sig = np.empty((T, N, N))
        for t in range(T):
            Sig[t] = np.linalg.inv(E_alpha * StS + lam_bar[t] * B)
            mu[:, t] = E_alpha * Sig[t] @ StY[:, t]
        tick("signal")

        # (v) noise precision
        resid = Y - sai @ mu
        tr = sum(np.trace(sai @ Sig[t] @ sai.T) for t in range(T))
        E_alpha = (A0 + 0.5 * M * T) / (B0 + 0.5 * (np.sum(resid ** 2) + tr))
        tick("noise")

        # (iii) state precisions
        quad = np.array([mu[:, t] @ B @ mu[:, t] + np.sum(B * Sig[t]) for t in range(T)])  # E[x_t^T B x_t]
        a_hat = A0 + 0.5 * N * gamma.sum(axis=0)
        b_hat = B0 + 0.5 * gamma.T @ quad
        E_lam = a_hat / b_hat
        E_lnlam = digamma(a_hat) - np.log(b_hat)
        tick("precisions")

        # (i) forward-backward and (ii) transition matrix
        if R > 1:
            log_e = 0.5 * N * E_lnlam[None, :] - 0.5 * np.outer(quad, E_lam)
            log_pi = _dirichlet_log_mean(eta_pi)
            if stationary:  # tied rows: states independent over time (stationary mixture)
                log_rho = _dirichlet_log_mean(eta_A[0])
                log_q = log_rho[None, :] + log_e
                gamma = np.exp(log_q - logsumexp(log_q, axis=1, keepdims=True))
                eta_A = np.tile(eta + gamma.sum(axis=0), (R, 1))
                xi = np.einsum("tj,tk->tjk", gamma[:-1], gamma[1:])
            else:
                gamma, xi = _forward_backward(log_e, log_pi, _dirichlet_log_mean(eta_A))
                eta_A = eta + xi.sum(axis=0)
            eta_pi = eta + gamma[0]
        tick("states")

        # (vi) edge weights (data-driven), unless the graph is given
        if W_known is None:
            lam_bar = gamma @ E_lam
            d = mu[iu] - mu[ju]  # (P, T)
            var_d = Sig[:, iu, iu] + Sig[:, ju, ju] - 2 * Sig[:, iu, ju]  # (T, P)
            data = (lam_bar[None, :] * d ** 2).sum(axis=1) + var_d.T @ lam_bar
            Binv = np.linalg.inv(B)
            r_with = Binv[iu, iu] + Binv[ju, ju] - 2 * Binv[iu, ju]
            r = r_with / np.maximum(1 - W[iu, ju] * r_with, 1e-12)
            with np.errstate(invalid="ignore", divide="ignore"):
                logq = (0.5 * T * np.log1p(np.outer(r, grid)) + log_prior_w[None, :]
                        - 0.5 * np.outer(data, grid))
            logq = np.where(np.isfinite(logq), logq, -np.inf)  # 1 + r w <= 0 (negative weights only)
            logq -= logq.max(axis=1, keepdims=True)
            q = np.exp(logq) * dgrid[None, :]
            W_new = np.zeros((N, N))
            W_new[iu, ju] = (q @ grid) / q.sum(axis=1)
            W_new = W_new + W_new.T
            if prior == "gauss":
                # negative weights can make B indefinite jointly although each weight
                # satisfies 1 + r_ij w_ij > 0; the GMRF requires B > 0, so step from the
                # previous (positive definite) graph towards W_new only as far as B stays
                # positive definite (halving the step)
                step = 1.0
                while step > 1e-3:
                    W_try = W + step * (W_new - W)
                    try:
                        np.linalg.cholesky(np.diag(W_try.sum(axis=1)) - W_try + eps * np.eye(N))
                        break
                    except np.linalg.LinAlgError:
                        step /= 2
                W_new = W_try if step > 1e-3 else W
            W = W_new
        tick("edges")

    # final signal estimate with the last state and graph posteriors
    B = np.diag(W.sum(axis=1)) - W + eps * np.eye(N)
    lam_bar = gamma @ E_lam
    for t in range(T):
        mu[:, t] = E_alpha * np.linalg.solve(E_alpha * StS + lam_bar[t] * B, StY[:, t])

    order = np.argsort(-E_lam)  # state 1 = largest precision = lowest energy
    eta_sorted = eta_A[np.ix_(order, order)]
    tot = eta_sorted.sum(axis=1, keepdims=True)
    A_mean = eta_sorted / tot
    A_std = np.sqrt(eta_sorted * (tot - eta_sorted) / (tot ** 2 * (tot + 1)))
    info = {"A_mean": A_mean, "A_std": A_std, "gamma": gamma[:, order], "E_lambda": E_lam[order],
            "noise_precision": E_alpha}
    return W, mu, info
