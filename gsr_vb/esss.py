"""ESSS: Efficient Sampling Set Selection for bandlimited graph signals,
using graph spectral proxies (Anis, Gadde & Ortega, IEEE TSP 2016,
arXiv:1510.00297). Assumes the graph (Laplacian) is known a priori; used as
the known-topology upper-bound baseline.

Implements Algorithm 1 (greedy sampling via spectral proxies, Eqs. 22/25) and
the consistent bandlimited reconstruction of Eq. 14.
"""
import numpy as np


def select_sampling_set(L: np.ndarray, M: int, k: int = 4) -> list:
    """Greedily select M nodes to sample, given the known Laplacian L.

    At each step, among the not-yet-sampled nodes S^c, find the eigenvector
    of the smallest eigenvalue of ((L^T)^k L^k) restricted to S^c (i.e. the
    "smoothest" signal supported outside S), and add the node where that
    eigenvector has maximum squared magnitude (Anis et al., Algorithm 1).
    """
    N = L.shape[0]
    Lk = np.linalg.matrix_power(L, k)
    A_full = Lk.T @ Lk

    sampled: list = []
    remaining = list(range(N))
    for _ in range(M):
        idx = np.array(remaining)
        A_sub = A_full[np.ix_(idx, idx)]
        # smallest-eigenvalue eigenvector of the restricted operator
        eigvals, eigvecs = np.linalg.eigh(A_sub)
        phi = eigvecs[:, 0]
        v_local = int(np.argmax(phi ** 2))
        v = idx[v_local]
        sampled.append(int(v))
        remaining.remove(v)
    return sampled


def choose_bandwidth(L: np.ndarray, signals: np.ndarray, energy_ratio: float = 0.9) -> int:
    """Smallest bandwidth Omega whose eigenvectors capture >= energy_ratio of
    the average signal energy in the graph spectral domain of L, estimated
    from real example signals (columns of `signals`, shape (N, K))."""
    eigvals, eigvecs = np.linalg.eigh(L)
    gft = eigvecs.T @ signals  # (N, K)
    energy_per_freq = np.mean(gft ** 2, axis=1)
    cumulative = np.cumsum(energy_per_freq)
    total = cumulative[-1]
    omega = int(np.searchsorted(cumulative, energy_ratio * total) + 1)
    return max(1, min(omega, L.shape[0]))


def reconstruct(L: np.ndarray, S: list, f_S: np.ndarray, omega: int) -> np.ndarray:
    """Consistent bandlimited reconstruction (Eq. 14): f_hat = U_VR (U_SR)^+ f_S.

    L: known (N,N) Laplacian. S: sampled node indices (len M). f_S: (M,) or
    (M, T) observed values at S. omega: assumed bandwidth. Returns (N,) or
    (N, T) reconstructed signal.
    """
    eigvals, eigvecs = np.linalg.eigh(L)
    U_VR = eigvecs[:, :omega]
    U_SR = U_VR[S, :]
    U_SR_pinv = np.linalg.pinv(U_SR)
    return U_VR @ (U_SR_pinv @ f_S)
