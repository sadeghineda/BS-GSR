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
states, see Appendix A.9); R=1 gives a single state.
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


def joint_w_mcmc(data, T, iu, ju, N, lam_w, k_w, eps, w0, n_samples, rng, step0=0.3, burn=None):
    """Mean of the joint graph factor q(W) ~ det(L(W) + eps I)^(T/2) prod_ij p(w_ij)
    exp(-w_ij data_ij / 2) (Weibull prior, w >= 0), i.e., without factorizing q(W)
    over the edges, by random-walk Metropolis on log w with all edges updated
    jointly and the step size adapted during burn-in. Returns (mean, last sample,
    step size, acceptance rate)."""
    burn = n_samples // 4 if burn is None else burn

    def logp(lw):
        w = np.exp(lw)
        W = np.zeros((N, N))
        W[iu, ju] = w
        W = W + W.T
        sign, ld = np.linalg.slogdet(np.diag(W.sum(axis=1)) - W + eps * np.eye(N))
        if sign <= 0:
            return -np.inf
        # Weibull log-density in log-coordinates: k_w ln w - (w / lam_w)^k_w (Jacobian included)
        return 0.5 * T * ld + np.sum(k_w * lw - (w / lam_w) ** k_w) - 0.5 * np.dot(data, w)

    lw = np.log(np.maximum(w0, 1e-6))
    cur = logp(lw)
    step = step0 / np.sqrt(lw.size)
    total = np.zeros_like(lw)
    acc_b = acc = 0
    for it in range(burn + n_samples):
        prop = lw + step * rng.randn(lw.size)
        new = logp(prop)
        if np.log(rng.rand()) < new - cur:
            lw, cur = prop, new
            if it < burn:
                acc_b += 1
            else:
                acc += 1
        if it < burn and (it + 1) % 200 == 0:  # adapt towards an acceptance rate of about 0.25
            step *= np.exp(acc_b / 200 - 0.25)
            acc_b = 0
        if it >= burn:
            total += np.exp(lw)
    return total / n_samples, np.exp(lw), step, acc / n_samples


def bsgsr_hmm(Y, sai, num_iter=30, R=2, stationary=False, W_known=None, candidate=None,
              lam_w=0.1, k_w=0.5, eta=1.0, eps=1e-3, grid_size=400, w_max=4.0, prior="weibull",
              profile=None, plug_in=False, logdet_mc=0, mc_seed=0, history=None, joint_mcmc=0):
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
    plug_in: ablation of Section 4.1 (ii) and Table 8; if True, the edge-weight update uses
    the plug-in differences (mu_ti - mu_tj)^2 instead of E[(x_ti - x_tj)^2],
    i.e., it drops the posterior variance of the signal, as a joint MAP method
    does. Sigma_t is still used in all other updates.
    logdet_mc: Appendix A.8 (Table 20). With q(W) = prod_ij q(w_ij), the exact
    mean-field update of w_ij contains <ln(1 + r_ij(W_-ij) w_ij)> over the other
    weights. By default (0), r_ij is evaluated at the posterior means of the
    other weights (plug-in). With logdet_mc = S > 0, the expectation is
    estimated by Monte Carlo: S graphs are drawn from the current edge
    posteriors q(w_lm) (inverse-CDF sampling on the grid), and for every
    sample, r_ij without the edge (i, j) follows from one inverse by
    Sherman-Morrison. The same uniform numbers are used in every iteration
    (common random numbers), so that the iteration is a deterministic map. The
    first iteration has no edge posteriors yet and uses the plug-in. mc_seed:
    seed of these draws.
    joint_mcmc: Appendix A.8 (Table 21). With joint_mcmc = S > 0, q(W) is not
    factorized over the edges: the posterior mean of the joint graph factor
    (Weibull prior) is computed by Metropolis sampling with S samples per
    iteration, warm-started from the previous iteration (for small graphs).
    history: optional list; per iteration, a dict with the relative change of
    <W> and, for logdet_mc > 0, the coefficient of variation of r_ij over the
    samples (median over the edges) is appended.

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

    q_edges = None  # normalized edge posteriors on the grid, (P, G)
    mcmc_state = {"w": None, "step": 0.3, "rng": np.random.RandomState(mc_seed)}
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
            data = (lam_bar[None, :] * d ** 2).sum(axis=1)
            if not plug_in:
                data = data + var_d.T @ lam_bar
            if joint_mcmc:
                w0 = W[iu, ju] if mcmc_state["w"] is None else mcmc_state["w"]
                mean, last, step, _ = joint_w_mcmc(data, T, iu, ju, N, lam_w, k_w, eps, w0, joint_mcmc,
                                                   mcmc_state["rng"], step0=mcmc_state["step"] * np.sqrt(iu.size))
                mcmc_state.update(w=last, step=step)
                W_new = np.zeros((N, N))
                W_new[iu, ju] = mean
                W_new = W_new + W_new.T
                if history is not None:
                    history.append({"rel_change_W": float(np.linalg.norm(W_new - W) / max(np.linalg.norm(W), 1e-300))})
                W = W_new
                tick("edges")
                continue
            Binv = np.linalg.inv(B)
            r_with = Binv[iu, iu] + Binv[ju, ju] - 2 * Binv[iu, ju]
            r = r_with / np.maximum(1 - W[iu, ju] * r_with, 1e-12)
            rec = {}
            if logdet_mc and q_edges is not None:
                # Monte Carlo estimate of <ln(1 + r_ij(W_-ij) w)> over the other weights
                cdf = np.cumsum(q_edges, axis=1)
                rng_mc = np.random.RandomState(mc_seed)  # common random numbers in every iteration
                logdet_term = np.zeros((iu.size, grid.size))
                r_samples = np.empty((logdet_mc, iu.size))
                for k in range(logdet_mc):
                    u = rng_mc.rand(iu.size, 1)
                    w_s = grid[np.minimum((cdf < u).sum(axis=1), grid.size - 1)]
                    W_s = np.zeros((N, N))
                    W_s[iu, ju] = w_s
                    W_s = W_s + W_s.T
                    Binv_s = np.linalg.inv(np.diag(W_s.sum(axis=1)) - W_s + eps * np.eye(N))
                    rw_s = Binv_s[iu, iu] + Binv_s[ju, ju] - 2 * Binv_s[iu, ju]
                    r_s = rw_s / np.maximum(1 - w_s * rw_s, 1e-12)  # edge (i, j) removed
                    r_samples[k] = r_s
                    with np.errstate(invalid="ignore", divide="ignore"):
                        logdet_term += np.log1p(np.outer(r_s, grid))
                logdet_term /= logdet_mc
                rec["r_cv_median"] = float(np.median(r_samples.std(axis=0) / r_samples.mean(axis=0)))
                rec["r_plugin_over_mean_median"] = float(np.median(r / r_samples.mean(axis=0)))
            else:
                with np.errstate(invalid="ignore", divide="ignore"):
                    logdet_term = np.log1p(np.outer(r, grid))
            with np.errstate(invalid="ignore", divide="ignore"):
                logq = (0.5 * T * logdet_term + log_prior_w[None, :]
                        - 0.5 * np.outer(data, grid))
            logq = np.where(np.isfinite(logq), logq, -np.inf)  # 1 + r w <= 0 (negative weights only)
            logq -= logq.max(axis=1, keepdims=True)
            q = np.exp(logq) * dgrid[None, :]
            q_edges = q / q.sum(axis=1, keepdims=True)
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
            if history is not None:
                rec["rel_change_W"] = float(np.linalg.norm(W_new - W) / max(np.linalg.norm(W), 1e-300))
                history.append(rec)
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
