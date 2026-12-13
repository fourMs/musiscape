"""CLAP windows and vectors, and their storage and search in a collection database."""
import asyncio
import json

import numpy as np
import pytest

from musiscape import embed


def test_window_starts():
    assert embed.window_starts(5.0) == [0.0]
    assert embed.window_starts(10.0) == [0.0]
    assert np.allclose(embed.window_starts(25.0), [25 / 3 - 5, 50 / 3 - 5])  # two fit
    s = embed.window_starts(240.0)
    assert s == [55.0, 115.0, 175.0]                          # centred at 1/4, 1/2, 3/4
    s = embed.window_starts(10000.0, n=5)
    assert len(s) == 5 and all(0 <= t <= 10000 - 10 for t in s)


def test_mean_unit():
    v = embed.mean_unit([[1, 0, 0], [0, 1, 0]])
    assert np.isclose(np.linalg.norm(v), 1.0) and np.allclose(v[:2], 2 ** -0.5)


@pytest.fixture()
def db(tmp_path):
    pytest.importorskip("duckdb")
    from musiscape import collection
    recs = [{"audio_sha256": k, "title": t, "genre": g,
             "features": {"duration_s": 60.0, "pulse_R": 0.5, "pulse_R_null": 0.1}}
            for k, t, g in [("a", "A", "Jazz"), ("b", "B", "Jazz"), ("c", "C", "Rock")]]
    f = tmp_path / "f.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    path = tmp_path / "c.duckdb"
    collection.build_database(path, f)
    vecs = np.array([[1, 0, 0], [0.8, 0.6, 0], [0, 0, 1]], dtype=np.float32)
    assert collection.add_embeddings(path, ["a", "b", "c"], vecs, model="test-model",
                                      windows="3 x 10 s") == 3
    return path


def test_similar_and_vector_of(db):
    from musiscape import collection
    con = collection.connect(db)
    r = collection.similar(con, [1, 0, 0], k=3)
    assert [row[0] for row in r["rows"]] == ["a", "b", "c"]
    assert r["columns"] == ["audio_sha256", "title", "genre", "similarity"]
    assert r["rows"][0][-1] == 1.0 and r["rows"][1][-1] == 0.8
    r = collection.similar(con, [1, 0, 0], k=3, where="t.genre = 'Rock'")
    assert [row[0] for row in r["rows"]] == ["c"]
    assert np.allclose(collection.vector_of(con, "b"), [0.8, 0.6, 0])
    assert collection.vector_of(con, "zz") is None
    assert collection.query(con, "SELECT model, dim, n FROM embedding_models")["rows"] == \
        [["test-model", 3, 3]]
    with pytest.raises(ValueError):
        collection.similar(con, [1, 0, 0], columns=["nope"])


def test_mcp_similar_by_recording(db):
    pytest.importorskip("mcp")
    from musiscape.mcp_server import make_server
    server = make_server(db)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert "similar" in names

    def call(args):
        return json.loads(asyncio.run(server.call_tool("similar", args)).content[0].text)

    assert [row[0] for row in call({"like": "a", "k": 2})["rows"]] == ["a", "b"]
    assert "error" in call({})
    assert "error" in call({"like": "zz"})


def test_no_similar_without_vectors(tmp_path):
    pytest.importorskip("mcp")
    from musiscape import collection
    from musiscape.mcp_server import make_server
    f = tmp_path / "f.jsonl"
    f.write_text(json.dumps({"audio_sha256": "a", "features": {"duration_s": 1.0}}) + "\n")
    collection.build_database(tmp_path / "c.duckdb", f)
    names = {t.name for t in asyncio.run(make_server(tmp_path / "c.duckdb").list_tools())}
    assert "similar" not in names
