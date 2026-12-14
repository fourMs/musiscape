"""The 2-D map of a collection: projection, the neighbour check and the page."""
import json
import re

import numpy as np
import pytest

pytest.importorskip("sklearn")
from musiscape import soundmap  # noqa: E402


def _clusters(n_per=60, dim=32, seed=1):
    """Three well-separated clusters of unit vectors, each split over two albums."""
    rng = np.random.default_rng(seed)
    centres = np.eye(dim)[:3] * 4
    X = np.vstack([c + rng.normal(size=(n_per, dim)) for c in centres]).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    labels = np.repeat(["jazz", "rock", "folk"], n_per)
    groups = [f"{lab}-{i % 2}" for i, lab in enumerate(labels)]
    return X, labels, groups


def test_project_is_repeatable_and_separates_clusters():
    X, labels, _ = _clusters()
    a = soundmap.project(X, seed=0)
    assert a.shape == (len(X), 2) and a.dtype == np.float32
    assert np.allclose(a, soundmap.project(X, seed=0))
    c = soundmap.neighbour_check(X, a, labels)
    assert c["label_map"] > 0.9 and c["label_full"] > 0.9


def test_check_has_a_control_that_can_fail():
    X, labels, groups = _clusters()
    xy = soundmap.project(X, seed=0)
    c = soundmap.neighbour_check(X, xy, labels, groups)
    assert c["label_chance"] < 0.5 < c["label_map"]
    assert 0 <= c["same_group"] <= 1 and c["label_other_groups"] > 0.9
    assert c["n_labelled"] == len(X) and c["n_other_groups"] == len(X)
    # a map that ignores the vectors keeps no neighbours and no genres
    rand = np.random.default_rng(0).normal(size=xy.shape).astype(np.float32)
    r = soundmap.neighbour_check(X, rand, labels)
    assert r["kept"] < 0.2 and r["label_map"] < 0.5


def test_unlabelled_recordings_are_left_out():
    X, labels, _ = _clusters()
    lab = list(labels)
    lab[:30] = [""] * 30
    c = soundmap.neighbour_check(X, soundmap.project(X), lab)
    assert c["n_labelled"] == len(X) - 30


def test_main_labels():
    labels, named = soundmap.main_labels(
        [["rock", "pop"], ["rock"], ["jazz"], ["pop", "rock"], ["polka"], None, [], "jazz"], 2)
    assert named == ["rock", "jazz"]
    assert labels == ["rock", "rock", "jazz", "rock", "other", "", "", "jazz"]


def test_project_rejects_too_few():
    with pytest.raises(ValueError):
        soundmap.project(np.zeros((3, 4)))


def test_collection_map_writes_page_and_reuses_coordinates(tmp_path):
    pytest.importorskip("duckdb")
    from musiscape import collection
    X, labels, groups = _clusters(n_per=20)
    keys = [f"r{i:03d}" for i in range(len(X))]
    recs = [{"audio_sha256": k, "title": f"T{i} </script>", "genre": str(g), "album": a,
             "path": f"{a}/{i}.flac",
             "features": {"duration_s": 60.0, "pulse_R": 0.5, "pulse_R_null": 0.1}}
            for i, (k, g, a) in enumerate(zip(keys, labels, groups))]
    f = tmp_path / "f.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    db = tmp_path / "c.duckdb"
    collection.build_database(db, f)
    collection.add_embeddings(db, keys, X, model="test")
    out = tmp_path / "map"
    c = soundmap.collection_map(db, out, audio_root="/music", title="Test <map>")
    assert c["label_column"] == "genre" and c["group_column"] == ["album"]
    assert set(c["named"]) == {"jazz", "rock", "folk"} and c["label_map"] > 0.9
    html = (out / "map.html").read_text()
    assert not re.search(r"__[A-Z]+__", html)                    # every placeholder filled
    assert html.count("</script>") == 1                          # titles cannot close the script
    assert "Test &lt;map>" in html and '"/music"' in html
    data = json.loads(re.search(r"const D = (\[.*?\]);", html, re.S).group(1))
    assert len(data) == len(X) and all(0 <= d[0] <= 1 and 0 <= d[1] <= 1 for d in data)
    assert json.loads((out / "map-check.json").read_text())["n"] == len(X)
    assert (out / "map.png").stat().st_size > 0
    assert c["group_spread"]["n_groups"] == 6 and c["group_spread"]["ratio"] < 1
    graph = json.loads(re.search(r"const GRAPH = (\{.*?\});", html, re.S).group(1))
    assert graph["k"] == 10 and len(graph["i"]) == len(X) * 10
    assert {d[12] for d in data} == set(range(6))                # every album has an outline
    big = soundmap.collection_map(db, tmp_path / "mbig", group_column="genre", max_group=5)
    assert "same_group" in big and big["group_spread"] == {}      # groups of 20 are no groups
    soundmap.collection_map(db, tmp_path / "m0", path_k=0)
    assert "const GRAPH = null" in (tmp_path / "m0" / "map.html").read_text()
    two = soundmap.collection_map(db, out, group_column=("album", "genre"))
    assert two["group_column"] == ["album", "genre"] and "same_group" in two
    assert "same_group" not in soundmap.collection_map(db, out, group_column="nope")
    before = (out / "coords.npz").stat().st_mtime_ns
    soundmap.collection_map(db, out)
    assert (out / "coords.npz").stat().st_mtime_ns == before     # coordinates reused


def test_cli_map(tmp_path, capsys):
    pytest.importorskip("duckdb")
    from musiscape import cli, collection
    X, labels, _ = _clusters(n_per=10)
    keys = [f"r{i}" for i in range(len(X))]
    f = tmp_path / "f.jsonl"
    f.write_text("".join(json.dumps({"audio_sha256": k, "genre": str(g), "features": {
        "duration_s": 60.0, "pulse_R": 0.5, "pulse_R_null": 0.1}}) + "\n"
        for k, g in zip(keys, labels)))
    db = tmp_path / "c.duckdb"
    collection.build_database(db, f)
    collection.add_embeddings(db, keys, X)
    cli.main(["map", str(db)])
    assert (tmp_path / "map" / "map.html").exists()
    assert "neighbours kept" in capsys.readouterr().out


def test_group_spread_against_random_sets():
    X, labels, groups = _clusters()
    xy = soundmap.project(X, seed=0)
    by_genre = soundmap.group_spread(xy, list(labels))
    assert by_genre["n_groups"] == 3 and by_genre["ratio"] < 0.5
    # groups that ignore the map spread like random sets
    shuffled = soundmap.group_spread(xy, list(np.random.default_rng(0).permutation(labels)))
    assert 0.8 < shuffled["ratio"] < 1.2
    assert soundmap.group_spread(xy, [None] * len(xy)) == {}
    # recordings without a group are not one shared group
    none = soundmap.neighbour_check(X, xy, None, [None] * len(xy))
    assert none["same_group"] == 0


def test_sound_path_takes_small_steps():
    # points on a line, plus one far point that is a neighbour of both ends
    t = np.linspace(0, 1, 30)
    X = np.c_[np.cos(t), np.sin(t)].astype(np.float32)
    idx, dist = soundmap.neighbour_graph(X, k=3)
    assert idx.shape == (30, 3) and (idx != np.arange(30)[:, None]).all()
    assert (np.diff(dist, axis=1) >= 0).all()
    p = soundmap.sound_path(idx, dist, 0, 29)
    assert p == list(range(30))                                   # every step to the next point
    assert soundmap.sound_path(idx, dist, 5, 5) == [5]
    # two separate islands have no path
    Y = np.vstack([X[:10], -X[:10]])
    i2, d2 = soundmap.neighbour_graph(Y, k=3)
    assert soundmap.sound_path(i2, d2, 0, 15) == []
