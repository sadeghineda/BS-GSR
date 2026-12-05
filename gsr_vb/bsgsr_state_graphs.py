"""BS-GSR with a state-dependent graph (Section 4.2 of the paper).

Extension of gsr_vb.bsgsr_hmm in which every hidden state has its own graph:

  x_t | s_t = k ~ N(0, (lambda_k B_k)^-1),  B_k = L_k + eps I,

with independent Weibull priors on the weights of each L_k. The other priors
and the structured mean-field factorization are those of bsgsr_hmm, with
prod_k q(W_k) in place of q(W). The updates change as follows:

  * signal:      Sigma_t^-1 = alpha Psi^T Psi + sum_k gamma_t(k) <lambda_k> <B_k>
  * quadratic:   Q_t^k = mu_t^T <B_k> mu_t + tr(<B_k> Sigma_t), one per state
  * precisions:  b_k = b0 + 1/2 sum_t gamma_t(k) Q_t^k
  * states:      ln e_t(k) = N/2 <ln lambda_k> + 1/2 ln det <B_k> - <lambda_k>/2 Q_t^k;
                 with a shared graph the log-determinant is the same for all
                 states and cancels, here it does not (it is evaluated at the
                 posterior mean <B_k>, the usual plug-in approximation)
  * edges of graph k: Eq. (23) of the paper with T replaced by the effective
                 number of time instants T_k = sum_t gamma_t(k) in the
                 determinant term and lambda_bar_t replaced by
                 gamma_t(k) <lambda_k> in the data term.

The shared-graph model is kept unchanged in bsgsr_hmm so that all published
results remain reproducible.
"""
import numpy as np
from scipy.special import digamma, logsumexp

from gsr_vb.bsgsr_hmm import A0, B0, _dirichlet_log_mean, _edge_prior, _forward_backward


def bsgsr_state_graphs(Y, sai, num_iter=30, R=2, lam_w=0.1, k_w=0.5, eta=1.0, eps=1e-3, grid_size=400,
                       w_max=4.0):
    """Y: (M, T) observations; sai: (M, N) sampling matrix.

    Returns (W, X_hat, info): W is (R, N, N), one adjacency per state; info as in
    bsgsr_hmm (A_mean, A_std, gamma, E_lambda), in the internal state order
    (state 0 = lowest-energy cluster of the initialization)."""
    M, T = Y.shape
    N = sai.shape[1]
    StS = sai.T @ sai
    StY = sai.T @ Y
    iu, ju = np.triu_indices(N, 1)
    W = np.full((R, N, N), 0.5)
    W[:, np.arange(N), np.arange(N)] = 0.0
    grid = np.geomspace(1e-4, w_max, grid_size)
    dgrid = np.gradient(grid)
    log_prior_w = _edge_prior("weibull", grid, lam_w, k_w)

    # initialization as in bsgsr_hmm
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
        labels = np.argsort(np.argsort(centers))[labels]
        gamma[:] = 0.1 / (R - 1)
        gamma[np.arange(T), labels] = 0.9
    xi = np.einsum("tj,tk->tjk", gamma[:-1], gamma[1:])
    E_lam = (gamma.sum(axis=0) / (gamma.T @ energy)) if R > 1 else np.ones(1)
    E_lam = E_lam / E_lam.mean()
    E_alpha = 1.0
    eta_A = eta + xi.sum(axis=0)
    eta_pi = eta + gamma[0]

    def precisions(W):
        return np.array([np.diag(Wk.sum(axis=1)) - Wk + eps * np.eye(N) for Wk in W])

    for _ in range(num_iter):
        B = precisions(W)
        coef = gamma * E_lam[None, :]  # (T, R): gamma_t(k) <lambda_k>

        # signal
        mu = np.empty((N, T))
        Sig = np.empty((T, N, N))
        for t in range(T):
            Sig[t] = np.linalg.inv(E_alpha * StS + np.tensordot(coef[t], B, axes=1))
            mu[:, t] = E_alpha * Sig[t] @ StY[:, t]

        # noise precision
        resid = Y - sai @ mu
        tr = sum(np.trace(sai @ Sig[t] @ sai.T) for t in range(T))
        E_alpha = (A0 + 0.5 * M * T) / (B0 + 0.5 * (np.sum(resid ** 2) + tr))

        # state precisions, one quadratic form per state
        quad = np.array([[mu[:, t] @ B[k] @ mu[:, t] + np.sum(B[k] * Sig[t]) for k in range(R)]
                         for t in range(T)])  # (T, R)
        a_hat = A0 + 0.5 * N * gamma.sum(axis=0)
        b_hat = B0 + 0.5 * np.sum(gamma * quad, axis=0)
        E_lam = a_hat / b_hat
        E_lnlam = digamma(a_hat) - np.log(b_hat)

        # states: the log-determinant of B_k no longer cancels
        if R > 1:
            logdet = np.array([np.linalg.slogdet(B[k])[1] for k in range(R)])
            log_e = 0.5 * N * E_lnlam[None, :] + 0.5 * logdet[None, :] - 0.5 * quad * E_lam[None, :]
            gamma, xi = _forward_backward(log_e, _dirichlet_log_mean(eta_pi), _dirichlet_log_mean(eta_A))
            eta_A = eta + xi.sum(axis=0)
            eta_pi = eta + gamma[0]

        # edge weights of each state's graph
        d2 = (mu[iu] - mu[ju]) ** 2  # (P, T)
        var_d = Sig[:, iu, iu] + Sig[:, ju, ju] - 2 * Sig[:, iu, ju]  # (T, P)
        W_new = np.zeros_like(W)
        for k in range(R):
            c = gamma[:, k] * E_lam[k]  # (T,)
            T_k = gamma[:, k].sum()
            data = d2 @ c + var_d.T @ c
            Binv = np.linalg.inv(B[k])
            r_with = Binv[iu, iu] + Binv[ju, ju] - 2 * Binv[iu, ju]
            r = r_with / np.maximum(1 - W[k, iu, ju] * r_with, 1e-12)
            logq = 0.5 * T_k * np.log1p(np.outer(r, grid)) + log_prior_w[None, :] - 0.5 * np.outer(data, grid)
            logq -= logq.max(axis=1, keepdims=True)
            q = np.exp(logq) * dgrid[None, :]
            W_new[k, iu, ju] = (q @ grid) / q.sum(axis=1)
            W_new[k] = W_new[k] + W_new[k].T
        W = W_new

    B = precisions(W)
    coef = gamma * E_lam[None, :]
    for t in range(T):
        mu[:, t] = E_alpha * np.linalg.solve(E_alpha * StS + np.tensordot(coef[t], B, axes=1), StY[:, t])

    tot = eta_A.sum(axis=1, keepdims=True)
    info = {"A_mean": eta_A / tot, "A_std": np.sqrt(eta_A * (tot - eta_A) / (tot ** 2 * (tot + 1))),
            "gamma": gamma, "E_lambda": E_lam, "noise_precision": E_alpha}
    return W, mu, info
