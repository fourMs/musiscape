"""A collection as one DuckDB database, and read-only questions to it.

`build_database` writes the features of every recording (the JSON lines of an extraction run)
into a table ``recordings``, one row per recording, with each descriptor as a column. Catalogue,
metadata and lookup tables from elsewhere (TSV, CSV or JSON lines) are loaded beside it as tables
of their own, and views can join them. Each descriptor column carries a comment saying what it
measures, so that a reader of the schema, a person or a language model, knows how to use it.

`connect`, `schema` and `query` are the read side. The connection is read-only, cannot reach
files or the network, and cannot change its own settings; a query is one SELECT statement, cut
off at a row limit and a time limit. These three functions are what `musiscape.mcp_server`
exposes to a language model, so that a question about the collection is answered with SQL run
against the measurements rather than from the model's memory.

Requires the ``qa`` extra (``pip install musiscape[qa]``).
"""
from __future__ import annotations

import datetime as _dt
import decimal
import json
import os
import re
import tempfile
import threading
from pathlib import Path

from .features import has_pulse

#: What each descriptor column of ``recordings`` measures. Comments on the columns in the
#: database; `schema` returns them.
DESCRIPTORS = {
    "duration_s": "duration of the decoded recording, seconds",
    "onset_rate": "detected note onsets per second of the trimmed recording",
    "centroid_hz": "mean spectral centroid, Hz: brightness",
    "flatness": "mean spectral flatness, 0 (tonal) to 1 (noise-like)",
    "zcr": "mean zero-crossing rate per sample",
    "flux": "mean onset strength (spectral flux): how much the spectrum changes frame to frame",
    "perc_ratio": "percussive share of the energy after harmonic-percussive separation, 0 to 1",
    "crest_db": "peak-to-RMS ratio of the whole recording, dB; falls with heavy peak limiting",
    "rms_dbfs": "RMS level of the whole recording, dB relative to full scale",
    "dyn_range_db": "95th minus 10th percentile of frame levels, dB: the spread between quiet "
                    "and loud passages, which peak limiting leaves largely in place",
    "chroma_entropy": "entropy of the mean chroma, bits (maximum 3.585 for 12 equal classes); "
                      "near the maximum the key estimate is an artefact",
    "key": "Krumhansl-Schmuckler key estimate of the mean chroma with Temperley's key profile "
           "(musiscape.features.KEY_PROFILE), e.g. 'C major', 'A minor'; "
           "it always returns a key, and where chroma_entropy is near its maximum the key is an "
           "artefact of a flat chroma rather than of the music",
    "key_conf": "correlation of the mean chroma with the best key profile, -1 to 1",
    "chroma": "mean chroma, 12 values from C to B",
    "pulse_R": "how strongly onsets lock to one steady grid, 0 to 1",
    "pulse_R_null": "pulse_R of the same number of onsets at random times: the chance level",
    "pulse_bpm": "period of the steady grid behind pulse_R, beats per minute",
    "has_pulse": "true when pulse_R is at least twice pulse_R_null (musiscape.features."
                 "has_pulse); tempo values of a recording without a pulse may be the "
                 "estimator's prior, not the music",
    "tempo_bpm": "tempo, BPM, by musiscape.features.estimate_tempo: a flat prior, folded by "
                 "octaves into 80 to 160 BPM, so faster music is reported at half its tempo; it "
                 "always returns a value, so read it only where has_pulse is true",
    "key_windowed": "most common key across windows of the recording",
    "key_agreement": "share of windows whose key equals key_windowed, 0 to 1",
    "key_windows": "number of windows behind key_windowed",
    "tempo_windowed_bpm": "median tempo across windows, BPM",
    "tempo_agreement": "share of windows whose tempo agrees with tempo_windowed_bpm, 0 to 1",
    "fifths_center": "pitch class at the centre of mass of the chroma on the circle of fifths",
    "fifths_steps": "the same centre as a position on the circle of fifths, 0 to 12 steps from C "
                    "(1 is G, 11 is F); circular, so average it with circular statistics; filled "
                    "from the chroma for records extracted before the field existed",
    "fifths_R": "concentration of the chroma on the circle of fifths, 0 (spread) to 1 (one class)",
    "tartyp_": "prefix: share of the recording in each of Schaeffer's TARTYP sound-object "
               "classes, by musiscape.music.tartyp_profile; Np is N', Npp is N'', "
               "and so on; a recording's shares sum to 1",
}

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _require_duckdb():
    try:
        import duckdb
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("musiscape.collection needs the qa extra: "
                          "pip install 'musiscape[qa]'") from e
    return duckdb


def _column_name(key: str) -> str:
    """A key as an SQL identifier: primes become "p", anything else not a word character "_"; case is kept."""
    name = re.sub(r"\W", "_", key.replace("'", "p"))
    return name if _IDENT.match(name) else f"c_{name}"


_INT = re.compile(r"[+-]?\d{1,18}")
_NUM = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")


def _scalar(v):
    """A tag value with surrounding space removed; an empty string is None."""
    if isinstance(v, str):
        s = v.strip()
        return s if s else None
    return v


def _numeric_columns(rows) -> dict:
    """Columns whose text values are all numbers: ``{column: int or float}``.

    A tag column becomes a number only when every value in it is one, so that a folder named
    "1990" stays text beside one named "!!!", and a year column of "1999" and "2003" becomes
    integers."""
    kinds = {}
    for row in rows:
        for c, v in row.items():
            if v is None or kinds.get(c, int) is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (str, int, float)):
                kinds[c] = None
            elif isinstance(v, str):
                if _INT.fullmatch(v):
                    kinds.setdefault(c, int)
                elif _NUM.fullmatch(v):
                    kinds[c] = float
                else:
                    kinds[c] = None
            else:
                kinds[c] = float if isinstance(v, float) else kinds.get(c, int)
    return {c: k for c, k in kinds.items() if k is not None}


def flatten_record(rec: dict) -> dict:
    """One extraction record as a flat row.

    The top-level fields (path, tags, the extraction time) keep their names; the descriptors under
    ``features`` are lifted to the top. A dict descriptor (``tartyp``) becomes one column per key
    with the descriptor name as prefix; a list (``chroma``) stays a list. Where a descriptor and a
    top-level field share a name, the descriptor keeps the name and the field gets ``_tag``
    (``duration_s`` measured against ``duration_s_tag`` read from the container). A record whose
    extraction failed has no ``features`` and is kept with its tags only. ``has_pulse`` is added
    from `musiscape.features.has_pulse`, and ``fifths_steps`` from the chroma where an older
    record lacks it.
    """
    feats = rec.get("features") or {}
    row = {}
    for k, v in rec.items():
        if k == "features" or isinstance(v, (dict, list)):
            continue
        name = _column_name(k)
        row[f"{name}_tag" if k in feats else name] = _scalar(v)
    for k, v in feats.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                row[f"{_column_name(k)}_{_column_name(kk)}"] = vv
        else:
            row[_column_name(k)] = v
    if feats and "fifths_steps" not in feats and feats.get("chroma"):
        from .music import fifths_center
        row["fifths_steps"] = fifths_center(feats["chroma"])["center_fifths"]
    row["has_pulse"] = has_pulse(feats) if feats else None
    return row


def _literal(text: str) -> str:
    """A string as an SQL literal (COMMENT ON takes no parameters)."""
    return "'" + str(text).replace("'", "''") + "'"


def _read_records(path):
    """Records of a feature file: JSON lines, or the list in a ``features.json`` of
    `musiscape.features.extract_collection`, whose flat records are wrapped as features."""
    if str(path).endswith(".json"):
        for rec in json.loads(Path(path).read_text(encoding="utf-8")):
            yield rec if "features" in rec else {"features": rec}
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_database(db, features, tables=None, views=None, comments=None, key="audio_sha256",
                   overwrite=True) -> dict:
    """Write a collection's features, and tables beside them, into one DuckDB file.

    Args:
        db: path of the database file to write.
        features: the ``features.json`` of ``musiscape extract``, or JSON lines with one record
            per recording, each holding a ``features`` dict beside its tags.
            Several files may be given as a list; a record also present in an extra file (by
            ``key``) is joined column by column, so a backfill run adds its columns.
        tables: ``{name: path}`` of further tables, TSV, CSV or JSON lines by extension, loaded
            as they are with types inferred from every row. A file without a header row is given
            as ``{"path": path, "names": [column, ...]}``.
        views: ``{name: sql}`` of views to create after the tables, to join them.
        comments: ``{"table.column": text}``, comments for columns of the extra tables and views.
            The descriptor columns of ``recordings`` get theirs from `DESCRIPTORS`.
        key: the field that identifies a recording across the feature files. A record without
            it is kept, but cannot be joined by a later file.
        overwrite: replace an existing database file. With False an existing file is an error.

    Returns:
        ``{table: rows}`` for every table and view written.
    """
    duckdb = _require_duckdb()
    db = Path(db)
    if db.exists():
        if not overwrite:
            raise FileExistsError(db)
        db.unlink()
    files = [features] if isinstance(features, (str, os.PathLike)) else list(features)
    rows, order = {}, []
    for i, f in enumerate(files):
        for n, rec in enumerate(_read_records(f)):
            k = rec.get(key)
            if k is None:
                if i:
                    continue
                k = ("#", n)
            flat = flatten_record(rec) if "features" in rec or i == 0 else \
                {_column_name(c): _scalar(v) for c, v in rec.items()
                 if not isinstance(v, (dict, list))}
            if k in rows:
                rows[k].update({c: v for c, v in flat.items() if v is not None or c not in rows[k]})
            elif i == 0:
                rows[k] = flat
                order.append(k)
    columns = list(dict.fromkeys(c for k in order for c in rows[k]))
    numeric = _numeric_columns(rows[k] for k in order)
    for k in order:
        for c, kind in numeric.items():
            v = rows[k].get(c)
            if isinstance(v, str):
                rows[k][c] = kind(v)
    db.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    con = duckdb.connect(str(db))
    try:
        # Through a temporary JSON-lines file beside the database, so that DuckDB infers each
        # column's type from every value; /tmp may be memory.
        fd, tmp = tempfile.mkstemp(suffix=".jsonl", dir=db.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for k in order:
                    fh.write(json.dumps({c: rows[k].get(c) for c in columns}) + "\n")
            con.execute("CREATE TABLE recordings AS SELECT * FROM read_json(?, "
                        "format='newline_delimited', sample_size=-1)", [tmp])
        finally:
            os.unlink(tmp)
        present = {r[0] for r in con.execute(
            "SELECT column_name FROM duckdb_columns() WHERE table_name='recordings'").fetchall()}
        for col in present:
            text = DESCRIPTORS.get(col)
            if text is None and col.startswith("tartyp_"):
                text = DESCRIPTORS["tartyp_"]
            if text:
                con.execute(f'COMMENT ON COLUMN recordings."{col}" IS {_literal(text)}')
        counts["recordings"] = len(order)
        for name, spec in (tables or {}).items():
            if not _IDENT.match(name):
                raise ValueError(f"table name {name!r} is not a plain identifier")
            names = spec.get("names") if isinstance(spec, dict) else None
            path = str(spec["path"] if isinstance(spec, dict) else spec)
            if path.endswith((".jsonl", ".ndjson")):
                src, params = "read_json(?, format='newline_delimited', sample_size=-1)", [path]
            else:
                opts = "sample_size=-1" + (", delim='\\t'" if path.endswith(".tsv") else "")
                if names:
                    opts += ", header=false, names=?"
                    params = [path, list(names)]
                else:
                    opts += ", header=true"
                    params = [path]
                src = f"read_csv(?, {opts})"
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM {src}", params)
            counts[name] = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        for name, sql in (views or {}).items():
            if not _IDENT.match(name):
                raise ValueError(f"view name {name!r} is not a plain identifier")
            con.execute(f"CREATE VIEW {name} AS {sql}")
            counts[name] = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        for target, text in (comments or {}).items():
            t, c = target.split(".", 1)
            con.execute(f'COMMENT ON COLUMN {t}."{c}" IS {_literal(text)}')
    finally:
        con.close()
    return counts


def connect(db):
    """A read-only connection to a collection database that cannot reach files or the network.

    External access, extension loading and changes to the configuration are switched off when the
    connection opens, so a query can read the database and nothing else.
    """
    duckdb = _require_duckdb()
    return duckdb.connect(str(db), read_only=True, config={
        "enable_external_access": False,
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
        "lock_configuration": True,
    })


def schema(con) -> list[dict]:
    """Tables and views of a collection database, with row counts, column types and comments."""
    out = []
    objs = con.execute("SELECT table_name, 'table' FROM duckdb_tables() WHERE NOT internal "
                       "UNION ALL SELECT view_name, 'view' FROM duckdb_views() "
                       "WHERE NOT internal ORDER BY 1").fetchall()
    for name, kind in objs:
        cols = con.execute("SELECT column_name, data_type, comment FROM duckdb_columns() "
                           "WHERE table_name = ? ORDER BY column_index", [name]).fetchall()
        n = con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
        out.append({"name": name, "kind": kind, "rows": n,
                    "columns": [{"name": c, "type": t, **({"comment": m} if m else {})}
                                for c, t, m in cols]})
    return out


def _jsonable(v):
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (_dt.date, _dt.datetime, _dt.time, _dt.timedelta)):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (bytes, bytearray)):
        return v.hex()
    return v


def query(con, sql: str, max_rows: int = 500, timeout_s: float = 30.0) -> dict:
    """Run one SELECT statement and return its columns and up to ``max_rows`` rows.

    Anything other than a single SELECT (or a WITH ... SELECT) is refused before it runs. A query
    still running after ``timeout_s`` is interrupted. ``truncated`` says whether rows were left
    out; aggregate in SQL rather than raising the limit.

    Returns:
        ``{"columns": [...], "rows": [[...], ...], "n_rows": int, "truncated": bool}``, with
        ``"notes"`` from `result_notes` when the result looks like the answer to another question
    """
    duckdb = _require_duckdb()
    statements = con.extract_statements(sql)
    if len(statements) != 1:
        raise ValueError(f"one statement expected, got {len(statements)}")
    if statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError(f"only SELECT is allowed, got {statements[0].type.name}")
    cur = con.cursor()
    timer = threading.Timer(timeout_s, cur.interrupt)
    timer.start()
    try:
        res = cur.execute(sql)
        columns = [d[0] for d in res.description]
        got = res.fetchmany(max_rows + 1)
    except duckdb.InterruptException as e:
        raise TimeoutError(f"query interrupted after {timeout_s} s") from e
    finally:
        timer.cancel()
        cur.close()
    rows = [[_jsonable(v) for v in r] for r in got[:max_rows]]
    out = {"columns": columns, "rows": rows, "n_rows": len(rows), "truncated": len(got) > max_rows}
    notes = result_notes(sql, columns, rows)
    if notes:
        out["notes"] = notes
    return out


def result_notes(sql: str, columns: list, rows: list) -> list[str]:
    """Warnings about a result that is probably not the answer to the question asked.

    Two cases, both of which a small language model accepts without noticing:

    - a grouped result with a row whose group is missing (NULL), usually an absent tag ranked as
      if it were a value, so that the commonest composer comes out as no composer;
    - an empty result, or one row of zeros and NULLs, usually a filter the question did not ask
      for.

    The notes are advice, returned beside the rows; they change nothing in the result.
    """
    notes = []
    if re.search(r"\bgroup\s+by\b", sql, re.I):
        for i, row in enumerate(rows):
            missing = [c for c, v in zip(columns, row) if v is None]
            present = [v for v in row if v is not None]
            if missing and present:
                where = "the first row" if i == 0 else f"row {i + 1}"
                notes.append(f"{where} is a group whose {', '.join(missing)} is missing (NULL): "
                             f"recordings without that value, counted as if it were one. Leave "
                             f"it out (WHERE ... IS NOT NULL) unless the question is about what "
                             f"is missing.")
                break
    if not rows:
        notes.append("The result is empty. Check whether a filter excludes more than the "
                     "question asks.")
    elif len(rows) == 1 and all(v is None or (isinstance(v, (int, float)) and not
                                               isinstance(v, bool) and v == 0) for v in rows[0]):
        notes.append("The result is zero or missing. Check whether a filter excludes more than "
                     "the question asks.")
    return notes


def _norm(v, digits: int):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        if v == 0:
            return 0.0
        return float(f"{float(v):.{digits}g}")
    if isinstance(v, str):
        return v.strip().casefold()
    return v


def results_agree(reference: dict, answer: dict, digits: int = 3, ordered: bool = False) -> bool:
    """Whether a query result holds the reference result.

    Numbers are compared to ``digits`` significant figures and text without case. Each reference
    row must be found in a row of the answer that holds all of its values, so an answer may carry
    extra columns (a count beside a name) but not extra or missing rows. With ``ordered`` the rows
    must also come in the reference order, as for a "top five".
    """
    ref = [[_norm(v, digits) for v in row] for row in reference["rows"]]
    got = [[_norm(v, digits) for v in row] for row in answer["rows"]]
    if len(ref) != len(got):
        return False

    def holds(g, r):
        g = list(g)
        for v in r:
            if v in g:
                g.remove(v)
            else:
                return False
        return True

    if ordered:
        return all(holds(g, r) for g, r in zip(got, ref))
    free = list(range(len(got)))
    for r in ref:
        hit = next((i for i in free if holds(got[i], r)), None)
        if hit is None:
            return False
        free.remove(hit)
    return True


def add_embeddings(db, keys, vectors, name: str = "clap", model: str = "", windows: str = "",
                   key: str = "audio_sha256") -> int:
    """Store one vector per recording in a collection database, as table ``<name>_vectors``.

    Args:
        db: a database written by `build_database`; opened for writing.
        keys: the recording identifiers, the values of ``key`` in ``recordings``.
        vectors: array (n, dim), one unit vector per key (`musiscape.embed`).
        name: the name of this set of vectors; a second model gets a second name.
        model: the model that made them, recorded in ``embedding_models`` so that the server
            embeds a text query with the same model.
        windows: how a recording was sampled, recorded beside the model.

    Returns:
        The number of vectors stored. An existing table of the same name is replaced.
    """
    duckdb = _require_duckdb()
    import numpy as np
    if not _IDENT.match(name):
        raise ValueError(f"name {name!r} is not a plain identifier")
    vectors = np.asarray(vectors, dtype=np.float32)
    keys = [str(k) for k in keys]
    if vectors.ndim != 2 or len(keys) != len(vectors):
        raise ValueError("vectors must be (n, dim) with one key per row")
    dim = vectors.shape[1]
    db = Path(db)
    con = duckdb.connect(str(db))
    try:
        fd, tmp = tempfile.mkstemp(suffix=".jsonl", dir=db.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for k, v in zip(keys, vectors):
                    fh.write(json.dumps({key: k, "vec": [round(float(x), 6) for x in v]}) + "\n")
            con.execute(f"CREATE OR REPLACE TABLE {name}_vectors AS SELECT {key}, "
                        f"CAST(vec AS FLOAT[{dim}]) AS vec FROM read_json(?, "
                        f"format='newline_delimited', columns={{'{key}': 'VARCHAR', "
                        f"'vec': 'FLOAT[]'}})", [tmp])
        finally:
            os.unlink(tmp)
        con.execute("CREATE TABLE IF NOT EXISTS embedding_models (name VARCHAR PRIMARY KEY, "
                    "model VARCHAR, dim INTEGER, windows VARCHAR, n INTEGER)")
        con.execute("INSERT OR REPLACE INTO embedding_models VALUES (?, ?, ?, ?, ?)",
                    [name, model, dim, windows, len(keys)])
        con.execute(f'COMMENT ON COLUMN {name}_vectors.vec IS '
                    f'{_literal(f"unit vector of {dim} values from {model or name}; the dot product of two is their cosine similarity. Search it with the similar tool, not by hand")}')
    finally:
        con.close()
    return len(keys)


def similar(con, vector, k: int = 10, name: str = "clap", table: str = "recordings",
            columns=None, where: str = "", key: str = "audio_sha256") -> dict:
    """The ``k`` recordings whose vectors lie nearest ``vector``, by cosine similarity.

    Args:
        con: a connection from `connect`.
        vector: a unit vector of the same model, from `musiscape.embed` for a text, or the vector
            of another recording (`vector_of`).
        k: how many to return.
        name: the set of vectors (`add_embeddings`).
        table: the table or view the recordings are described in.
        columns: columns of ``table`` to return beside the similarity; by default whichever of
            title, artist, album, genre, release_year and path it has.
        where: an SQL condition on ``table``, as alias ``t``, to search within, such as
            ``"t.genre = 'Jazz'"``.

    Returns:
        The result of `query`, ordered from the most similar.
    """
    import numpy as np
    if not (_IDENT.match(name) and _IDENT.match(table) and _IDENT.match(key)):
        raise ValueError("name, table and key must be plain identifiers")
    v = np.asarray(vector, dtype=np.float32).ravel()
    have = {r[0] for r in con.execute("SELECT column_name FROM duckdb_columns() "
                                      "WHERE table_name = ?", [table]).fetchall()}
    if columns is None:
        columns = [c for c in ("title", "artist", "album", "genre", "release_year", "path")
                   if c in have]
    bad = [c for c in columns if c not in have]
    if bad:
        raise ValueError(f"no column {', '.join(bad)} in {table}")
    cols = "".join(f', t."{c}"' for c in columns)
    lit = "[" + ", ".join(f"{x:.7g}" for x in v) + f"]::FLOAT[{len(v)}]"
    cond = f"WHERE {where}" if where.strip() else ""
    sql = (f"SELECT t.{key}{cols}, round(CAST(array_cosine_similarity(e.vec, {lit}) AS DOUBLE), 4) AS similarity "
           f"FROM {name}_vectors e JOIN {table} t USING ({key}) {cond} "
           f"ORDER BY similarity DESC LIMIT {int(k)}")
    return query(con, sql, max_rows=int(k))


def vector_of(con, recording: str, name: str = "clap", key: str = "audio_sha256"):
    """The stored vector of one recording, or None."""
    import numpy as np
    if not (_IDENT.match(name) and _IDENT.match(key)):
        raise ValueError("name and key must be plain identifiers")
    row = con.execute(f"SELECT vec FROM {name}_vectors WHERE {key} = ?", [recording]).fetchone()
    return None if row is None else np.asarray(row[0], dtype=np.float32)


def recording_file(con, recording: str, audio_root, table: str = "recordings",
                   key: str = "audio_sha256"):
    """The audio file of one recording and its duration, from the ``path`` column under
    ``audio_root``; ``(None, None)`` when the recording is unknown. A path that leads outside
    ``audio_root`` raises ValueError."""
    if not (_IDENT.match(table) and _IDENT.match(key)):
        raise ValueError("table and key must be plain identifiers")
    row = con.execute(f"SELECT path, duration_s FROM {table} WHERE {key} = ?",
                      [recording]).fetchone()
    if row is None or not row[0]:
        return None, None
    root = Path(audio_root).expanduser().resolve()
    f = (root / row[0]).resolve()
    if not f.is_relative_to(root):
        raise ValueError(f"the path of {recording} leads outside {root}")
    return f, (float(row[1]) if row[1] is not None else None)
