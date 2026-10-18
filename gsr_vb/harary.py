"""k-regular Harary graphs, used as the candidate neighborhood of the edge-weight
updates (BS-GSR, VB-based, JISG): every vertex is connected to its k nearest
vertices on a ring, plus the diametrically opposite vertex when k is odd.
"""
import numpy as np


def k_regular_harary(n, k):
    """Adjacency matrix (n, n) of the k-regular Harary graph on n vertices."""
    if k > n - 1:
        raise ValueError(f"a simple graph with n={n} vertices and k={k} > n-1 does not exist")

    if k % 2 == 0:
        adj = _harary_even(n, k)
    else:
        adj = _harary_odd(n, _harary_even(n, k - 1))
    return np.maximum(adj, adj.T)


def _harary_even(n, k):
    """Connect every vertex to its k/2 nearest neighbors on each side of the ring."""
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(1, k // 2 + 1):
            for nb in ((i + j) % n, (i - j) % n):
                adj[i, nb] = 1
                adj[nb, i] = 1
    return adj


def _harary_odd(n, adj):
    """Add the edge from every vertex to the (nearly) opposite vertex of the ring."""
    half = n // 2 if n % 2 == 0 else (n + 1) // 2
    for i in range(n):
        nb = (i + half) % n
        adj[i, nb] = 1
        adj[nb, i] = 1
    return adj
