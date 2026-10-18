"""VB-based graph signal recovery (Torkamani & Zayyani, 2020), a line-by-line
port of the original MATLAB code GSP_VB_matrix_parallel0.m (GSR_VB_letter), with the
settings of main_GSP_VB.m (30-neighbor Harary candidate graph, 10 iterations).

Kept as in the MATLAB code: the exact truncated Humbert series phi1 (m, n <= 10,
symbolic sum in MATLAB, high-precision here), DET2 (_det2), the case analysis of the
edge update, the row normalization of the weights with beta on the diagonal,
the noise update and the joint signal solve over all time steps. The unused
cofactor computation (a0, a1) and the diagonal weights, which are discarded
before use, are not computed.
"""
from functools import lru_cache

import mpmath as mp
import numpy as np

mp.mp.dps = 50
TRUNC = 10  # phi1.m sums m, n = 0..10


def _det2(L, m, n):
    """DET2.m: det(L) as a quadratic in the symmetric entry L[m, n] = L[n, m] = w,
    det = a w^2 + b w + c. Returns (a, b, c)."""
    def det_with(w):
        Lw = np.copy(L)
        Lw[m, n] = Lw[n, m] = w
        return np.linalg.det(Lw)

    c = det_with(0)
    t1, t2 = det_with(1), det_with(-1)
    return (t1 + t2) / 2 - c, (t1 - t2) / 2, c


@lru_cache(maxsize=None)
def _phi1_coeffs(a, b, c):
    """C[m][n] = (a)_{m+n} (b)_n / ((c)_{m+n} m! n!) for m, n = 0..TRUNC."""
    return [[mp.rf(a, m + n) * mp.rf(b, n) / (mp.rf(c, m + n) * mp.factorial(m) * mp.factorial(n))
             for n in range(TRUNC + 1)] for m in range(TRUNC + 1)]


def phi1(a, b, c, x, y):
    """phi1.m: truncated Humbert Phi_1 double series."""
    C = _phi1_coeffs(a, b, c)
    x, y = mp.mpf(x), mp.mpf(y)
    total = mp.mpf(0)
    xm = mp.mpf(1)
    for m in range(TRUNC + 1):
        yn = mp.mpf(1)
        row = mp.mpf(0)
        for n in range(TRUNC + 1):
            row += C[m][n] * yn
            yn *= y
        total += row * xm
        xm *= x
    return total


def vb_based(v, adj, B, num_iter=10, lam=0.01, beta=0.001, c=1e-6, d=1e-6, rng=None):
    """v: (N, nsig) observations; adj: (M, M) as in main_GSP_VB.m
    (nNei*eye(M) - Harary adjacency); B: (N, M) sampling matrix.
    Returns (L, moy_x) with moy_x: (M, nsig)."""
    rng = np.random if rng is None else rng
    N, nsig = v.shape
    M = adj.shape[0]
    a_b = 1e6

    moy_x = B.T @ v
    alpha_x = np.eye(M * nsig)
    W = rng.exponential(lam, size=(M, M)) * adj  # exprnd(lambda, [M, M]) .* adj
    L = -W
    IK = np.eye(nsig)
    B0 = np.kron(IK, B)
    B1 = B0.T @ B0
    y0 = v.flatten(order="F")  # v(:)
    B0y = B0.T @ y0

    for _ in range(num_iter):
        cnew = c + 0.5 * nsig + 1
        L0 = L.copy()
        W1 = np.zeros((M, M))
        varx0 = np.stack([np.linalg.inv(alpha_x[j * M:(j + 1) * M, j * M:(j + 1) * M]) for j in range(nsig)], axis=2)

        for i in range(M):
            for j in range(i):  # i > j
                d11 = 0.5 * np.sum(moy_x[i] * moy_x[j]) + 0.5 * np.sum(varx0[i, j, :])
                t0, t1, t2 = _det2(L0, i, j)
                dnew = d - d11
                if t0 != 0:
                    t3 = t2 / t0
                    t4 = t1 / t0
                    t50 = t4 / 2
                    t51 = t50 ** 2 - t3
                    if t51 > 0:
                        t52 = t51 ** (-0.5)
                        aa1 = phi1(cnew, 0, cnew + 2, dnew / t52, 0.5)
                        aa2 = phi1(cnew, 0, cnew + 1, dnew / t52, 0.5)
                        W1[i, j] = t50 + (0.5 / (0.5 + cnew)) * (1 / t52) * float(aa1 / aa2)
                    elif t51 < 0:
                        t52 = 1 / (1 - t51)
                        aa1 = phi1(1, -0.5 * nsig, 3, dnew / t52, 1 + t51)
                        aa2 = phi1(1, -0.5 * nsig, 2, dnew / t52, 1 + t51)
                        W1[i, j] = t50 + (1 - t51) * float(aa1 / aa2) / 3
                    else:
                        W1[i, j] = t50 + (c + nsig + 1) / dnew
                elif t1 != 0 or t2 != 0:
                    W1[i, j] = 1 / dnew
                else:
                    W1[i, j] = 0.0

        W1 = np.tril(W1, -1)
        W1 = W1 + W1.T
        W0 = W1 - np.diag(np.diag(W1))
        W0 = W0 / W0.sum(axis=1, keepdims=True)
        L = -W0  # L(i,j) = -W0(i,j) for all i, j (W0 row-normalized, not symmetric)
        np.fill_diagonal(L, 0.0)
        np.fill_diagonal(L, -L.sum(axis=1) + beta)

        r = v - B @ moy_x
        var_n = (np.linalg.norm(r, "fro") ** 2 + np.trace(B0 @ alpha_x @ B0.T)) / (nsig * N)
        a_b = 1 / var_n

        Q = np.kron(IK, L)
        alpha_x = Q + a_b * B1
        moy_x1 = a_b * np.linalg.solve(alpha_x, B0y)
        moy_x = moy_x1.reshape((M, nsig), order="F")

    return L, moy_x
