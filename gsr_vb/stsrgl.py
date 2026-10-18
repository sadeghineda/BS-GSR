"""STSRGL: spatio-temporal signal recovery and graph learning, Javaheri, Amini,
Marvasti & Palomar, "Learning Spatiotemporal Graphical Models From Incomplete
Observations", IEEE TSP 72 (2024) 1361-1374.

No code was released; this is a from-equations implementation of Algorithm 1
of the paper. Model (Eq. 3, 6):

  x_t = A x_{t-1} + eps_t,   p(eps_t | L) ~ |L|^(1/2) exp(-eps_t^T L eps_t / 2),
  Y = M o (X + N),           N i.i.d. N(0, sigma_n^2),

with an exponential prior on the edge weights w of L = L(w) and a Laplace prior
on the entries of A. MAP estimation, Eq. (11):

  f(X, A, w) = ||Y_M - M o X||_F^2 / sigma_n^2 + 2 alpha1 ||A||_1
               + Tr(L(w) E E^T) - T log det(L(w) + J) + 2 alpha0 Tr(L(w) H_off),
  E = X - A X D,  J = 11^T / n,  H_off = I - 11^T,

minimized by BSUM: a gradient step on X with step 1/(2 theta) (Eq. 17), a
proximal (soft-thresholding) step on A (Eq. 21) and the multiplicative MM update
of w (Eq. 26), in this order.

Adaptations, both forced by the setting of our experiments and documented here:
  * The data are divided by the RMS of the observed entries before the
    algorithm (the paper normalizes the data matrix) and the estimate is scaled
    back; sigma_n refers to the normalized data.
  * Initialization w0 = P_{w>=0}(S_Y^+) (Algorithm 1) plus a floor w_floor.
    With a fixed set of sampled vertices, S_Y has zero rows at the unobserved
    vertices, so all their edges would start at zero; the multiplicative update
    (26) can never move a zero weight, and L(w) + J would be singular.
"""
import numpy as np


def _lap(w, iu, ju, n):
    W = np.zeros((n, n))
    W[iu, ju] = w
    W = W + W.T
    return np.diag(W.sum(axis=1)) - W


def _lap_adj(Mat, iu, ju):
    """Adjoint L*: <L(w), Mat> = <w, L*(Mat)>."""
    return Mat[iu, iu] + Mat[ju, ju] - Mat[iu, ju] - Mat[ju, iu]


def _shift(X):
    """X D: column t holds x_{t-1}, with x_0 = 0."""
    XD = np.zeros_like(X)
    XD[:, 1:] = X[:, :-1]
    return XD


def _shift_back(E):
    """E D^T: column t holds e_{t+1}, last column zero."""
    ED = np.zeros_like(E)
    ED[:, :-1] = E[:, 1:]
    return ED


def cost(YM, Mask, X, A, w, iu, ju, sigma_n, alpha0, alpha1):
    n, T = X.shape
    L = _lap(w, iu, ju, n)
    E = X - A @ _shift(X)
    sign, logdet = np.linalg.slogdet(L + np.ones((n, n)) / n)
    return (np.sum((YM - Mask * X) ** 2) / sigma_n ** 2 + 2 * alpha1 * np.abs(A).sum()
            + np.sum(L * (E @ E.T)) - T * logdet + 2 * alpha0 * w.sum() * 2)


def stsrgl_masked(YM, Mask, sigma_n=0.1, alpha0=None, alpha1=20.0, tau=50.0, max_iter=500, tol=1e-6,
                  w_floor=1e-3, return_trace=False):
    """YM: (n, T) observations with zeros at the missing entries; Mask: (n, T) 0/1.
    alpha0 defaults to 0.1 T (the paper's setting). Returns (X_hat, A, L)."""
    n, T = YM.shape
    if alpha0 is None:
        alpha0 = 0.1 * T
    scale = np.sqrt(np.sum(YM ** 2) / max(Mask.sum(), 1))
    YM = YM / scale
    iu, ju = np.triu_indices(n, 1)
    J = np.ones((n, n)) / n
    H_off = np.eye(n) - np.ones((n, n))

    X = YM.copy()
    A = np.zeros((n, n))
    S = YM @ YM.T / T
    w = np.maximum(-np.linalg.pinv(S)[iu, ju], 0.0) + w_floor
    trace = []
    for _ in range(max_iter):
        X_old = X
        L = _lap(w, iu, ju, n)
        normL = np.linalg.norm(L, 2)

        # X-step (17): gradient step with theta > 1/sigma^2 + 2 ||L|| (1 + ||A||^2)
        E = X - A @ _shift(X)
        LE = L @ E
        grad = 2 * (LE - A.T @ _shift_back(LE) - (YM - Mask * X) / sigma_n ** 2)
        theta = 1.0001 * (1 / sigma_n ** 2 + 2 * normL * (1 + np.linalg.norm(A, 2) ** 2))
        X = X - grad / (2 * theta)

        # A-step (21): soft thresholding with beta > ||X D||^2 ||L||
        XD = _shift(X)
        beta = max(1.0001 * np.linalg.norm(XD, 2) ** 2 * normL, 1e-12)
        V = A - L @ (A @ XD - X) @ XD.T / beta
        A = np.sign(V) * np.maximum(np.abs(V) - alpha1 / beta, 0.0)

        # w-step (26): multiplicative MM update
        E = X - A @ XD
        K = (E @ E.T + 2 * alpha0 * H_off) / T
        r = _lap_adj(K, iu, ju)
        q = _lap_adj(np.linalg.inv(L + J), iu, ju)
        w = w * np.sqrt((tau * w * q + q) / (tau * w * q + r))

        if return_trace:
            trace.append(cost(YM, Mask, X, A, w, iu, ju, sigma_n, alpha0, alpha1))
        if np.linalg.norm(X - X_old) <= tol * max(np.linalg.norm(X_old), 1e-12):
            break
    out = (X * scale, A, _lap(w, iu, ju, n))
    return out + (trace,) if return_trace else out


def stsrgl(Y, sai, **kw):
    """Same interface as the other methods: Y (M, T) observations at the sampled
    vertices, sai (M, N) sampling matrix (the same vertices at every time)."""
    T = Y.shape[1]
    YM = sai.T @ Y
    Mask = np.repeat((sai.sum(axis=0) > 0).astype(float)[:, None], T, axis=1)
    return stsrgl_masked(YM, Mask, **kw)
