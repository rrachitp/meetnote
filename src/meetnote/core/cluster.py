"""Agglomerative clustering (average linkage, cosine distance) with the nearest-neighbour-chain algorithm.

NN-chain builds the full dendrogram in O(n^2) time and memory, so an hour of audio (a few thousand
embedding windows) clusters in seconds without SciPy. The tree can then be cut either at a distance
threshold (unknown number of speakers) or at exactly ``k`` clusters (number of speakers given).
"""
from __future__ import annotations

import numpy as np


def cosine_distances(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    d = 1.0 - x @ x.T
    np.fill_diagonal(d, 0.0)
    return np.clip(d, 0.0, 2.0)


def linkage_average(dist: np.ndarray) -> list[tuple[int, int, float, int]]:
    """Average-linkage dendrogram. Returns merges (a, b, distance, new_size) in SciPy's id convention:
    leaves are 0..n-1 and the i-th merge creates cluster n+i. Merges are sorted by distance."""
    n = len(dist)
    if n < 2:
        return []
    d = np.array(dist, dtype=np.float64)
    np.fill_diagonal(d, np.inf)
    size = np.ones(n, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    raw: list[tuple[int, int, float]] = []  # slot-based merges (slot a absorbs slot b)
    chain: list[int] = []
    remaining = n
    while remaining > 1:
        if not chain:
            chain.append(int(np.flatnonzero(active)[0]))
        while True:
            a = chain[-1]
            row = np.where(active, d[a], np.inf)
            row[a] = np.inf
            b = int(np.argmin(row))
            if len(chain) > 1 and row[chain[-2]] <= row[b]:
                b = chain[-2]
            if len(chain) > 1 and b == chain[-2]:
                break
            chain.append(b)
        b = chain.pop()
        a = chain.pop()
        dist_ab = d[a, b]
        # Lance-Williams update for average linkage, store the merged cluster in slot a
        na, nb = size[a], size[b]
        new = (na * d[a] + nb * d[b]) / (na + nb)
        d[a, :] = new
        d[:, a] = new
        d[a, a] = np.inf
        active[b] = False
        d[b, :] = np.inf
        d[:, b] = np.inf
        size[a] = na + nb
        raw.append((a, b, float(dist_ab)))
        remaining -= 1
    # Re-label in order of distance (NN-chain finds merges out of order)
    order = sorted(range(len(raw)), key=lambda i: raw[i][2])
    # replay with union-find on slots to produce scipy-style ids
    slot_label = {i: i for i in range(n)}
    slot_size = {i: 1 for i in range(n)}
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merges = []
    for k, i in enumerate(order):
        a, b, dd = raw[i]
        ra, rb = find(a), find(b)
        la, lb = slot_label[ra], slot_label[rb]
        parent[rb] = ra
        slot_size[ra] += slot_size[rb]
        slot_label[ra] = n + k
        merges.append((min(la, lb), max(la, lb), dd, slot_size[ra]))
    return merges


def cut(merges: list[tuple[int, int, float, int]], n: int, threshold: float | None = None,
        k: int | None = None) -> np.ndarray:
    """Flat cluster labels (0..c-1, ordered by first appearance) from a dendrogram."""
    if n == 0:
        return np.zeros(0, dtype=int)
    if k is not None:
        n_apply = max(0, n - max(1, k))
    else:
        lim = threshold if threshold is not None else np.inf
        n_apply = sum(1 for m in merges if m[2] <= lim)  # merges are sorted, so this is a prefix
    parent = list(range(n + len(merges)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, (a, b, _d, _s) in enumerate(merges[:n_apply]):
        parent[find(a)] = n + i
        parent[find(b)] = n + i
    roots = [find(i) for i in range(n)]
    remap: dict[int, int] = {}
    return np.array([remap.setdefault(r, len(remap)) for r in roots], dtype=int)


def cluster(emb: np.ndarray, threshold: float = 0.5, k: int | None = None, max_k: int | None = None) -> np.ndarray:
    """Cluster embeddings. ``k`` fixes the number of clusters; otherwise cut at ``threshold`` (cosine
    distance), capped at ``max_k`` clusters."""
    n = len(emb)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    merges = linkage_average(cosine_distances(emb))
    labels = cut(merges, n, threshold=None if k else threshold, k=k)
    if k is None and max_k and labels.max() + 1 > max_k:
        labels = cut(merges, n, k=max_k)
    return labels
