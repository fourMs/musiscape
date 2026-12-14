"""Categorisation that can explain itself.

Tracks are clustered in the standardised feature space (k-means, k chosen
by silhouette unless given), and every cluster is described by the features
that most distinguish it from the rest of the corpus—so a category is
never just "cluster 3", it is "sparse, dark, drone-like". This is the
interpretable counterpart to embedding-space clustering: fewer dimensions,
weaker similarity, but every axis has a musical name.
"""
from __future__ import annotations

import numpy as np

from .corpus import feature_matrix
from .features import FEATURES


def _silhouette(Z: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient (euclidean), tiny-corpus friendly."""
    D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
    vals = []
    for i in range(len(Z)):
        own = labels == labels[i]
        own[i] = False
        if not own.any():
            continue
        a = D[i, own].mean()
        b = min(D[i, labels == c].mean()
                for c in set(labels) if c != labels[i])
        vals.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(vals)) if vals else 0.0


def cluster(feats: list[dict], k: int | None = None, seed: int = 0) -> dict:
    """K-means clustering with named-feature descriptions per cluster.

    Returns labels aligned with ``feats``, the silhouette score, and for
    each cluster its size, member tracks, and the three most distinguishing
    features as signed z-scores (e.g. ``onset_rate -1.2`` = far sparser
    than the corpus norm).
    """
    from scipy.cluster.vq import kmeans2
    Z = feature_matrix(feats)
    ks = [k] if k else list(range(2, min(9, len(feats))))
    best = None
    for kk in ks:
        cents, labels = kmeans2(Z, kk, minit="++", seed=seed)
        if len(set(labels)) < kk:                    # empty cluster: skip
            continue
        s = _silhouette(Z, labels)
        if best is None or s > best[0]:
            best = (s, kk, labels)
    if best is None:
        raise ValueError("clustering failed for every k tried")
    sil, kk, labels = best

    clusters = []
    for c in range(kk):
        idx = np.where(labels == c)[0]
        zmean = Z[idx].mean(axis=0)
        top = np.argsort(-np.abs(zmean))[:3]
        clusters.append({
            "size": int(len(idx)),
            "tracks": [f"{feats[i]['album']}/{feats[i]['track']}"
                       for i in idx],
            "signature": {FEATURES[j]: round(float(zmean[j]), 2)
                          for j in top},
        })
    return {"k": kk, "silhouette": round(sil, 3),
            "labels": [int(x) for x in labels], "clusters": clusters}


def cluster_vectors(vectors, k: int = 20, *, seed: int = 0, names=None, name_vectors=None,
                    tags=None, top: int = 3, iterations: int = 50,
                    relative: bool = False) -> dict:
    """K-means on unit embedding vectors, each category named by words and by its tags.

    The embedding counterpart to `cluster`: categories of sound rather than of named features.
    Clustering runs on the unit vectors (spherical k-means: the centres are scaled back to unit
    length each round, so that nearness is cosine similarity). ``k`` is given rather than
    chosen, since on tens of thousands of recordings the silhouette rarely has a clear peak and
    the number is a choice about how coarse the categories should be.

    Args:
        vectors: array (n, dim) of unit vectors, such as CLAP vectors (`musiscape.embed`).
        k: number of categories.
        seed: random state of the initialisation.
        names: optional words to name the categories with, such as the genre names the
            collection's tags use.
        name_vectors: their unit vectors in the same space, (len(names), dim), such as
            ``ClapEmbedder().text(names)``.
        tags: optional label per recording (``""`` or ``None`` for none), to describe each
            category by its most common tags.
        top: how many names and tags to give per category.
        iterations: rounds of k-means.
        relative: rank the names by their cosine to a centre minus their mean cosine to all
            centres. Some words lie near every centre (in CLAP, "christmas music" and "world
            music" among them) and then name every mixed category; ranked relative to the
            other categories, a name says what sets this one apart.

    Returns:
        ``k``, ``labels`` (one category per vector) and ``clusters``: per category its
        ``size``, ``centre`` (unit vector), and with names, ``names`` as ``[name, cosine]``
        nearest the centre first; with tags, ``tags`` as ``[tag, share]`` among the tagged
        members and ``tagged``, how many members carry a tag.
    """
    X = np.asarray(vectors, dtype=np.float64)
    if X.ndim != 2 or len(X) < k:
        raise ValueError("vectors must be (n, dim) with at least k rows")
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    # k-means++ on cosine distance
    C = [X[rng.integers(len(X))]]
    d = 1 - X @ C[0]
    for _ in range(1, k):
        p = np.maximum(d, 0) ** 2
        C.append(X[rng.choice(len(X), p=p / p.sum())])
        d = np.minimum(d, 1 - X @ C[-1])
    C = np.asarray(C)
    labels = np.zeros(len(X), dtype=int)
    for it in range(iterations):
        new = np.argmax(X @ C.T, axis=1)
        if it and np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            m = labels == c
            if m.any():
                v = X[m].sum(axis=0)
                C[c] = v / max(np.linalg.norm(v), 1e-12)
            else:                                  # an empty category takes the farthest point
                far = int(np.argmin(np.max(X @ C.T, axis=1)))
                C[c] = X[far]
    if names is not None:
        if name_vectors is None or len(name_vectors) != len(names):
            raise ValueError("names need name_vectors, one per name")
        N = np.asarray(name_vectors, dtype=np.float64)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        S = C @ N.T
        if relative:
            S = S - S.mean(axis=0, keepdims=True)
    if tags is not None:
        tags = np.asarray(["" if t is None else str(t) for t in tags], dtype=object)
        if len(tags) != len(X):
            raise ValueError("tags need one entry per vector")
    clusters = []
    for c in range(k):
        m = labels == c
        entry = {"size": int(m.sum()), "centre": [round(float(x), 6) for x in C[c]]}
        if names is not None:
            order = np.argsort(-S[c])[:top]
            entry["names"] = [[str(names[j]), round(float(S[c, j]), 4)] for j in order]
        if tags is not None:
            t = tags[m]
            t = t[t != ""]
            entry["tagged"] = int(len(t))
            if len(t):
                vals, counts = np.unique(t, return_counts=True)
                o = np.argsort(-counts)[:top]
                entry["tags"] = [[str(vals[j]), round(float(counts[j] / len(t)), 3)] for j in o]
        clusters.append(entry)
    return {"k": k, "labels": [int(x) for x in labels], "clusters": clusters}
