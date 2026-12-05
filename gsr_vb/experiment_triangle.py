"""Triangle check of the edge update (Appendix A.8).

Three-vertex graph with fixed signal moments: T = 20, zero means, identity
covariances, lambda_bar_t = 1 (so sum_t <(x_i - x_j)^2> = 2T for every pair),
Weibull shape 0.5 and scale 0.03, ridge eps = 1e-3. Posterior mean of an edge
weight under
  (1) the joint graph factor q(W) ~ det(L(W) + eps I)^(T/2) prod p(w) exp(-w T),
      by direct three-dimensional quadrature,
  (2) the plug-in update of BS-GSR (edge-factorized, r_ij at the posterior
      means of the other weights, 30 simultaneous updates from w = 0.5),
  (3) the exact edge-factorized mean field (expectation of ln(1 + r_ij w) over
      the two other edge posteriors by two-dimensional quadrature, iterated to
      convergence).

Usage: python -m gsr_vb.experiment_triangle
"""
import numpy as np

T, K_W, LAM_W, EPS = 20, 0.5, 0.03, 1e-3
D = 2.0 * T
PAIRS = [(0, 1), (0, 2), (1, 2)]


def logprior(w):
    return (K_W - 1) * np.log(w) - (w / LAM_W) ** K_W


def precision(W3):
    """Batched B = L(W) + eps I for edge weights W3 of shape (..., 3)."""
    W3 = np.asarray(W3, dtype=float)
    B = np.zeros(W3.shape[:-1] + (3, 3))
    for e, (i, j) in enumerate(PAIRS):
        B[..., i, j] = B[..., j, i] = -W3[..., e]
        B[..., i, i] += W3[..., e]
        B[..., j, j] += W3[..., e]
    B[..., range(3), range(3)] += EPS
    return B


def joint_mean(G=160):
    g = np.geomspace(1e-5, 4, G)
    dg = np.gradient(g)
    w = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1)
    _, ld = np.linalg.slogdet(precision(w))
    lp = T / 2 * ld + logprior(w).sum(-1) - 0.5 * D * w.sum(-1)
    p = np.exp(lp - lp.max()) * dg[:, None, None] * dg[None, :, None] * dg[None, None, :]
    return float((p * w[..., 0]).sum() / p.sum())


def plugin(n_iter=30, G=400):
    g = np.geomspace(1e-4, 4, G)
    dg = np.gradient(g)
    w = np.full(3, 0.5)
    for _ in range(n_iter):
        Binv = np.linalg.inv(precision(w))
        new = np.empty(3)
        for e, (i, j) in enumerate(PAIRS):
            rw = Binv[i, i] + Binv[j, j] - 2 * Binv[i, j]
            r = rw / max(1 - w[e] * rw, 1e-12)
            lq = T / 2 * np.log1p(r * g) + logprior(g) - 0.5 * D * g
            q = np.exp(lq - lq.max()) * dg
            new[e] = (q @ g) / q.sum()
        w = new
    return w


def edge_factorized(G=100, max_iter=500):
    g = np.geomspace(1e-5, 4, G)
    dg = np.gradient(g)
    a, b = np.meshgrid(g, g, indexing="ij")
    L1p = {}
    for e, (i, j) in enumerate(PAIRS):
        others = [o for o in range(3) if o != e]
        w3 = np.zeros(a.shape + (3,))
        w3[..., others[0]], w3[..., others[1]] = a, b
        Bi = np.linalg.inv(precision(w3)).reshape(-1, 3, 3)
        r = Bi[:, i, i] + Bi[:, j, j] - 2 * Bi[:, i, j]
        L1p[e] = np.log1p(np.outer(r, g))
    base = logprior(g) - 0.5 * D * g
    # first step: plug-in from w = 0.5, as in BS-GSR
    q = []
    Binv = np.linalg.inv(precision(np.full(3, 0.5) * np.array([1, 1, 1])))
    w = np.full(3, 0.5)
    for e, (i, j) in enumerate(PAIRS):
        rw = Binv[i, i] + Binv[j, j] - 2 * Binv[i, j]
        lq = T / 2 * np.log1p(rw / (1 - 0.5 * rw) * g) + base
        p = np.exp(lq - lq.max()) * dg
        q.append(p / p.sum())
    for it in range(max_iter):
        newq = []
        for e in range(3):
            others = [o for o in range(3) if o != e]
            lq = T / 2 * (np.outer(q[others[0]], q[others[1]]).ravel() @ L1p[e]) + base
            p = np.exp(lq - lq.max()) * dg
            newq.append(p / p.sum())
        neww = np.array([qq @ g for qq in newq])
        if np.max(np.abs(neww - w)) < 1e-10:
            break
        q, w = newq, neww
    return neww, it


if __name__ == "__main__":
    print(f"(1) joint graph factor, direct quadrature:    {joint_mean():.4f}")
    print(f"(2) plug-in, 30 simultaneous updates (BS-GSR): {plugin()[0]:.4f}")
    w, it = edge_factorized()
    print(f"(3) exact edge-factorized mean field:          {w[0]:.4f} ({it} iterations)")
