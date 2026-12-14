"""Spherical k-means on embedding vectors, named by words and by tags."""
import numpy as np
import pytest

from musiscape import categorize


def _three(n_per=40, dim=16, seed=2):
    rng = np.random.default_rng(seed)
    centres = np.eye(dim)[:3]
    X = np.vstack([c * 10 + rng.normal(size=(n_per, dim)) for c in centres])
    return X / np.linalg.norm(X, axis=1, keepdims=True), np.repeat(["jazz", "rock", "folk"], n_per)


def test_recovers_clusters_and_names_them():
    X, tags = _three()
    names = ["jazz", "rock", "folk", "polka"]
    nv = np.vstack([np.eye(16)[:3], np.eye(16)[5]])        # each name points at its cluster
    r = categorize.cluster_vectors(X, 3, names=names, name_vectors=nv, tags=tags)
    assert r["k"] == 3 and len(r["labels"]) == len(X)
    for c in r["clusters"]:
        assert c["size"] == 40 and c["tagged"] == 40
        assert c["tags"][0][1] == 1.0                       # one tag per cluster
        assert c["names"][0][0] == c["tags"][0][0]          # the nearest name is the tag
        assert np.isclose(np.linalg.norm(c["centre"]), 1, atol=1e-5)


def test_repeatable_and_untagged_left_out():
    X, tags = _three()
    tags = tags.astype(object)
    tags[:10] = ""
    a = categorize.cluster_vectors(X, 3, seed=1, tags=tags)
    assert a["labels"] == categorize.cluster_vectors(X, 3, seed=1, tags=tags)["labels"]
    assert sum(c["tagged"] for c in a["clusters"]) == len(X) - 10


def test_rejects_bad_input():
    X, _ = _three()
    with pytest.raises(ValueError):
        categorize.cluster_vectors(X[:2], 3)
    with pytest.raises(ValueError):
        categorize.cluster_vectors(X, 3, names=["a"])


def test_relative_names_drop_a_name_near_every_centre():
    X, tags = _three()
    hub = np.eye(16)[:3].sum(axis=0)                        # near all three centres alike
    nv = np.vstack([np.eye(16)[:3] * 0.3 + np.eye(16)[10], hub])  # each name weakly its own
    names = ["jazz", "rock", "folk", "hub"]
    plain = categorize.cluster_vectors(X, 3, names=names, name_vectors=nv, tags=tags)
    rel = categorize.cluster_vectors(X, 3, names=names, name_vectors=nv, tags=tags, relative=True)
    assert all(c["names"][0][0] == "hub" for c in plain["clusters"])
    assert all(c["names"][0][0] == c["tags"][0][0] for c in rel["clusters"])
