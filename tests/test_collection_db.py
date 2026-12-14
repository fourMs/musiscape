"""The collection database and its read-only query surface."""
import asyncio
import json

import pytest

duckdb = pytest.importorskip("duckdb")

from musiscape import collection  # noqa: E402


def _records():
    base = {"onset_rate": 2.0, "centroid_hz": 900.0, "flatness": 0.001, "zcr": 0.05,
            "flux": 1.0, "perc_ratio": 0.2, "dyn_range_db": 14.0, "chroma_entropy": 3.4,
            "key": "C major", "key_conf": 0.7, "chroma": [1 / 12] * 12, "tempo_bpm": 120.0,
            "tartyp": {"N": 0.5, "N'": 0.3, "N''": 0.2}, "track": "01 a"}
    return [
        {"audio_sha256": "a", "path": "X/A/01 a.mp3", "title": "A", "year": "1999",
         "duration_s": "90.35", "track": "1/2",
         "features": {**base, "duration_s": 90.3, "pulse_R": 0.5, "pulse_R_null": 0.1}},
        {"audio_sha256": "b", "path": "X/A/02 b.mp3", "title": "B", "year": "",
         "duration_s": "60.00", "track": "2/2",
         "features": {**base, "duration_s": 60.0, "key": "A minor", "pulse_R": 0.15,
                      "pulse_R_null": 0.1}},
    ]


@pytest.fixture()
def db(tmp_path):
    feats = tmp_path / "f.jsonl"
    feats.write_text("".join(json.dumps(r) + "\n" for r in _records()))
    crest = tmp_path / "crest.jsonl"
    crest.write_text(json.dumps({"audio_sha256": "a", "crest_db": 15.5, "rms_dbfs": -20.0}) + "\n"
                     + json.dumps({"audio_sha256": "zz", "crest_db": 1.0}) + "\n")
    cat = tmp_path / "cat.tsv"
    cat.write_text('path\tgenre\tnote\nX/A/01 a.mp3\tRock\tsays "hi"\nX/A/02 b.mp3\tJazz\t\n')
    path = tmp_path / "c.duckdb"
    counts = collection.build_database(
        path, [feats, crest], tables={"catalogue": cat},
        views={"tracks": "SELECT r.*, c.genre FROM recordings r JOIN catalogue c USING (path)"},
        comments={"catalogue.genre": "genre tag"})
    assert counts == {"recordings": 2, "catalogue": 2, "tracks": 2}
    return path


def test_flatten_types_and_names():
    row = collection.flatten_record(_records()[0])
    assert row["duration_s"] == 90.3 and row["duration_s_tag"] == "90.35"
    assert row["track"] == "01 a" and row["track_tag"] == "1/2"
    assert row["year"] == "1999" and row["title"] == "A"
    assert row["tartyp_N"] == 0.5 and row["tartyp_Np"] == 0.3 and row["tartyp_Npp"] == 0.2
    assert row["has_pulse"] is True
    assert collection.flatten_record(_records()[1])["has_pulse"] is False
    assert collection.flatten_record({"audio_sha256": "x", "year": ""}) == \
        {"audio_sha256": "x", "year": None, "has_pulse": None}


def test_numeric_columns_need_every_value():
    rows = [{"y": "1999", "f": "1990", "d": "90.35", "m": 1},
            {"y": None, "f": "!!!", "d": "60", "m": 2.5}]
    assert collection._numeric_columns(rows) == {"y": int, "d": float, "m": float}


def test_database_contents(db):
    con = collection.connect(db)
    types = {c["name"]: c["type"] for t in collection.schema(con) if t["name"] == "recordings"
             for c in t["columns"]}
    assert types["year"] == "BIGINT" and types["duration_s_tag"] == "DOUBLE"
    assert types["title"] == "VARCHAR"
    r = collection.query(con, "SELECT audio_sha256, year, crest_db, genre, chroma "
                              "FROM tracks ORDER BY 1")
    assert r["columns"] == ["audio_sha256", "year", "crest_db", "genre", "chroma"]
    assert r["rows"][0][:4] == ["a", 1999, 15.5, "Rock"]
    assert r["rows"][1][:4] == ["b", None, None, "Jazz"]
    assert len(r["rows"][0][4]) == 12
    assert collection.query(con, "SELECT note FROM catalogue WHERE genre='Rock'")["rows"] == \
        [['says "hi"']]
    # a backfill row whose recording is not in the main file is not added
    assert collection.query(con, "SELECT count(*) FROM recordings")["rows"] == [[2]]


def test_schema_carries_comments(db):
    s = {t["name"]: t for t in collection.schema(collection.connect(db))}
    assert s["recordings"]["kind"] == "table" and s["tracks"]["kind"] == "view"
    cols = {c["name"]: c for c in s["recordings"]["columns"]}
    assert "steady grid" in cols["pulse_R"]["comment"]
    assert "TARTYP" in cols["tartyp_Np"]["comment"]
    assert "comment" not in cols["path"]
    assert {c["name"]: c for c in s["catalogue"]["columns"]}["genre"]["comment"] == "genre tag"


@pytest.mark.parametrize("sql", [
    "DROP TABLE recordings",
    "INSERT INTO catalogue VALUES ('p', 'g', 'n')",
    "SELECT 1; SELECT 2",
    "SET enable_external_access = true",
    "ATTACH ':memory:' AS m",
    "COPY recordings TO 'out.csv'",
])
def test_query_refuses_anything_but_one_select(db, sql):
    with pytest.raises(Exception):
        collection.query(collection.connect(db), sql)


def test_no_files_from_a_select(db, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n")
    with pytest.raises(Exception):
        collection.query(collection.connect(db), f"SELECT * FROM read_csv('{secret}')")


def test_row_limit_and_timeout(db):
    con = collection.connect(db)
    r = collection.query(con, "SELECT * FROM range(10)", max_rows=3)
    assert r["n_rows"] == 3 and r["truncated"] is True
    assert collection.query(con, "SELECT * FROM range(3)", max_rows=3)["truncated"] is False
    with pytest.raises(TimeoutError):
        collection.query(con, "SELECT count(*) FROM range(1000000000) a, range(1000) b",
                         timeout_s=0.5)


def test_mcp_tools(db):
    pytest.importorskip("mcp")
    from musiscape.mcp_server import make_server
    server = make_server(db)

    def call(name, args):
        res = asyncio.run(server.call_tool(name, args))
        return json.loads(res.content[0].text)

    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"schema", "sql", "describe_column"}
    assert any(t["name"] == "recordings" for t in call("schema", {}))
    assert call("sql", {"query": "SELECT count(*) AS n FROM recordings WHERE has_pulse"}) \
        ["rows"] == [[1]]
    assert "error" in call("sql", {"query": "DELETE FROM recordings"})
    d = call("describe_column", {"table": "recordings", "column": "duration_s"})
    assert d["rows"] == 2 and d["min"] == 60.0 and d["max"] == 90.3
    k = call("describe_column", {"table": "recordings", "column": "key"})
    assert sorted(v for v, _ in k["commonest"]) == ["A minor", "C major"]
    assert "error" in call("describe_column", {"table": "recordings; --", "column": "x"})


def test_results_agree():
    ref = {"rows": [["Rock", 12], ["Jazz", 3]]}
    assert collection.results_agree(ref, {"rows": [["jazz", 3], ["rock", 12]]})
    assert not collection.results_agree(ref, {"rows": [["jazz", 3], ["rock", 12]]}, ordered=True)
    assert collection.results_agree(ref, {"rows": [[12, "Rock", 0.8], [3, "Jazz", 0.2]]})
    assert not collection.results_agree(ref, {"rows": [["Rock", 12]]})
    assert collection.results_agree({"rows": [[2359.43]]}, {"rows": [[2359.0]]})
    assert not collection.results_agree({"rows": [[0.43]]}, {"rows": [[43.0]]})


def test_musiscape_features_json(feats, tmp_path):
    """The features.json of musiscape extract builds a database of the same tracks."""
    path = tmp_path / "features.json"
    path.write_text(json.dumps(feats))
    counts = collection.build_database(tmp_path / "d.duckdb", path)
    assert counts["recordings"] == len(feats)
    con = collection.connect(tmp_path / "d.duckdb")
    got = collection.query(con, "SELECT album, track, centroid_hz FROM recordings ORDER BY 1, 2")
    want = sorted((f["album"], f["track"], f["centroid_hz"]) for f in feats)
    assert [tuple(r) for r in got["rows"]] == want


def test_result_notes(db):
    con = collection.connect(db)
    r = collection.query(con, "SELECT year, count(*) FROM recordings GROUP BY 1 ORDER BY 2 DESC, 1")
    assert any("missing (NULL)" in n for n in r["notes"])
    r = collection.query(con, "SELECT year, count(*) FROM recordings WHERE year IS NOT NULL "
                              "GROUP BY 1")
    assert "notes" not in r
    r = collection.query(con, "SELECT count(*) FROM recordings WHERE key = 'D minor'")
    assert any("zero" in n for n in r["notes"])
    r = collection.query(con, "SELECT title FROM recordings WHERE key = 'D minor'")
    assert any("empty" in n for n in r["notes"])
    assert "notes" not in collection.query(con, "SELECT count(*) FROM recordings")
    # an ungrouped NULL (a missing year in a plain list) is not flagged
    assert "notes" not in collection.query(con, "SELECT title, year FROM recordings")


def test_fifths_steps_filled_from_chroma_for_older_records():
    from musiscape.music import fifths_center
    g_major = [0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1]          # D, E, G, B
    old = collection.flatten_record({"audio_sha256": "a", "features": {"chroma": g_major}})
    assert old["fifths_steps"] == fifths_center(g_major)["center_fifths"]
    assert 0 <= old["fifths_steps"] < 12
    new = collection.flatten_record({"audio_sha256": "b", "features": {
        "chroma": g_major, "fifths_steps": 5.0}})
    assert new["fifths_steps"] == 5.0                          # a stored value is kept
    assert "fifths_steps" not in collection.flatten_record({"audio_sha256": "c", "features": {}})
