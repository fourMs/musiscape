"""A Model Context Protocol server that answers questions about a collection with SQL.

The server opens a database written by `musiscape.collection.build_database`, read-only, and
offers a language model three tools: ``schema`` (tables, columns and what each column measures),
``sql`` (one SELECT, with its rows) and ``describe_column`` (the distribution of one column), and
a fourth, ``similar``, when the database holds vectors from `collection.add_embeddings`: search
by a description in words or by another recording. Given ``--audio-root``, the folder the
``path`` column is relative to, it also offers ``clip``: up to 30 s of a recording as MP3, so
that an answer can be listened to. A clip goes to whatever model the client uses; leave
``--audio-root`` out where the audio must not leave the machine.
Any MCP client can use it: Claude Code, Claude Desktop, or a local open model behind a client
that speaks MCP. The model writes the query; the numbers in the answer come from the database.

    musiscape-mcp --db collection.duckdb

Register it with Claude Code for one folder:

    claude mcp add collection -- musiscape-mcp --db /path/to/collection.duckdb

Requires the ``qa`` extra (``pip install musiscape[qa]``).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from . import collection

INSTRUCTIONS = """\
This server holds one music collection as a DuckDB database: one row per recording in the table
`recordings`, with measured audio descriptors as columns, and catalogue or lookup tables beside it.

Answer every question from query results, never from memory. Call `schema` first and read the
column comments: they say what each descriptor measures and when it can be trusted. Then run
`sql`. Aggregate in SQL (count, median, quantile_cont, corr) rather than fetching rows to count
them. In the answer, give the numbers the queries returned, the query or queries behind them, and
how many recordings each number rests on. Say when a question cannot be answered from the tables.

A missing tag is NULL. Leave NULL out when ranking or finding the commonest value, unless the
question is about what is missing. Where a view joins `recordings` to other tables, query the
view: it holds every column of `recordings` and the joined ones. A lookup table can hold several
rows per recording, so a join can repeat a recording: count recordings with
count(DISTINCT audio_sha256), or use a view's one-row-per-recording columns. Look for a table of
failures or exclusions before answering a question about them.

The column comments say what each measurement is and when it can be trusted. Answer the
question as asked, without filters it does not ask for, and mention a caveat from the comments
in the answer where it applies. A result may carry notes: read them before answering.
"""


#: The longest clip the ``clip`` tool returns, seconds.
MAX_CLIP_S = 30.0


def make_server(db, name: str = "musiscape-collection", max_rows: int = 200,
                timeout_s: float = 30.0, audio_root=None):
    """The MCP server for one collection database, not yet running. With ``audio_root``, the
    folder the ``path`` column is relative to, it offers the ``clip`` tool."""
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    con = collection.connect(db)
    server = MCPServer(name=name, instructions=INSTRUCTIONS)
    ro = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                         openWorldHint=False)

    @server.tool(annotations=ro)
    def schema() -> str:
        """Tables and views of the collection, their row counts, and each column's type and, for
        the measured descriptors, a comment saying what it measures."""
        return json.dumps(collection.schema(con), ensure_ascii=False)

    @server.tool(annotations=ro)
    def sql(query: str, max_rows: int = max_rows) -> str:
        """Run one read-only SELECT (DuckDB dialect) against the collection and return the
        columns and rows as JSON. Returns at most max_rows rows; 'truncated' says whether more
        were left out. Aggregate in SQL instead of fetching many rows."""
        try:
            res = collection.query(con, query, max_rows=min(int(max_rows), 2000),
                                   timeout_s=timeout_s)
        except Exception as e:  # the model reads the error and corrects its query
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
        return json.dumps(res, ensure_ascii=False)

    @server.tool(annotations=ro)
    def describe_column(table: str, column: str) -> str:
        """Distribution of one column: count, missing values, distinct values, and for numbers
        min, quartiles, median, mean and max; for text the twenty commonest values."""
        if not (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", column)):
            return json.dumps({"error": "table and column must be plain identifiers"})
        t, c = f'"{table}"', f'"{column}"'
        try:
            base = collection.query(con, f"SELECT count(*) AS n, count({c}) AS present, "
                                         f"count(DISTINCT {c}) AS distinct_values, "
                                         f"typeof(any_value({c})) AS type FROM {t}")
            n, present, distinct, typ = base["rows"][0]
            out = {"table": table, "column": column, "type": typ, "rows": n,
                   "missing": n - present, "distinct": distinct}
            if typ and re.match(r"(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|FLOAT|DOUBLE|DECIMAL)",
                                typ):
                q = collection.query(con, f"SELECT min({c}), quantile_cont({c}, 0.25), "
                                          f"median({c}), avg({c}), quantile_cont({c}, 0.75), "
                                          f"max({c}) FROM {t}")
                out.update(dict(zip(["min", "q25", "median", "mean", "q75", "max"],
                                    q["rows"][0])))
            else:
                q = collection.query(con, f"SELECT {c} AS value, count(*) AS n FROM {t} "
                                          f"GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 20")
                out["commonest"] = q["rows"]
        except Exception as e:
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
        return json.dumps(out, ensure_ascii=False)

    models = {}
    try:
        models = {n: m for n, m in con.execute(
            "SELECT name, model FROM embedding_models").fetchall()}
    except Exception:
        pass
    if models:
        embedders = {}
        default = "clap" if "clap" in models else next(iter(models))

        @server.tool(annotations=ro)
        def similar(text: str = "", like: str = "", k: int = 10, where: str = "",
                    table: str = "", name: str = default) -> str:
            """Recordings that sound like a description in words (text, e.g. "slow solo piano
            with a lot of reverb") or like another recording (like: its audio_sha256), nearest
            first, with their cosine similarity. A similarity says how close two recordings lie
            in the model's space, not how a listener would judge them; compare it between results
            rather than read it on its own. Describe the sound rather than name a genre: the
            model was trained on captions, and "salsa with brass, piano montuno and congas" finds
            Latin music where "latin music" does not. For a genre as the tags have it, filter
            with SQL instead (list_contains(t.genres, 'jazz')). where narrows the search with an
            SQL condition on the table as alias t, e.g. "t.release_year < 1970". The first text search loads the
            model, which takes about half a minute."""
            from . import embed
            try:
                if name not in models:
                    return json.dumps({"error": f"no vectors named {name}; have {list(models)}"})
                if bool(text) == bool(like):
                    return json.dumps({"error": "give exactly one of text and like"})
                if like:
                    vec = collection.vector_of(con, like, name=name)
                    if vec is None:
                        return json.dumps({"error": f"no vector for {like}"})
                else:
                    if name not in embedders:
                        embedders[name] = embed.ClapEmbedder(models[name] or embed.MODEL)
                    vec = embedders[name].text(text)[0]
                tbl = table or ("tracks" if con.execute(
                    "SELECT count(*) FROM duckdb_views() WHERE view_name = 'tracks'"
                ).fetchone()[0] else "recordings")
                res = collection.similar(con, vec, k=min(int(k), 100), name=name, table=tbl,
                                         where=where)
            except Exception as e:
                return json.dumps({"error": f"{type(e).__name__}: {e}"})
            return json.dumps(res, ensure_ascii=False)

    if audio_root is not None:
        from mcp.server.mcpserver import Audio

        @server.tool(annotations=ro)
        def clip(recording: str, start_s: float = -1.0, duration_s: float = 15.0) -> list:
            """Up to 30 s of one recording (its audio_sha256) as MP3, to listen to. start_s is
            seconds from the beginning; leave it out for a span from the middle of the
            recording. Returns a line saying which recording and span, then the audio."""
            from .io import clip_mp3
            try:
                path, dur = collection.recording_file(con, recording, audio_root)
                if path is None:
                    return [json.dumps({"error": f"no recording {recording} with a path"})]
                if not path.exists():
                    return [json.dumps({"error": f"{path.name} is not reachable; "
                                                 "is the audio folder mounted?"})]
                d = min(max(float(duration_s), 1.0), MAX_CLIP_S)
                if dur is not None:
                    d = min(d, dur)
                start = float(start_s)
                if start < 0:
                    start = max(0.0, ((dur or d) - d) / 2)
                data = clip_mp3(path, start, d)
            except Exception as e:
                return [json.dumps({"error": f"{type(e).__name__}: {e}"})]
            info = {"recording": recording, "file": path.name, "start_s": round(start, 2),
                    "duration_s": round(d, 2), "format": "mp3"}
            return [json.dumps(info, ensure_ascii=False), Audio(data=data, format="mpeg")]

    return server


def main(argv=None):
    """Entry point for the ``musiscape-mcp`` command: serve one database over stdio."""
    p = argparse.ArgumentParser(prog="musiscape-mcp",
                                description="Serve a musiscape collection database to an MCP "
                                            "client, read-only.")
    p.add_argument("--db", required=True, help="DuckDB file from collection.build_database")
    p.add_argument("--name", default="musiscape-collection", help="server name")
    p.add_argument("--max-rows", type=int, default=200, help="default row limit of sql")
    p.add_argument("--timeout", type=float, default=30.0, help="seconds before a query stops")
    p.add_argument("--audio-root", default=None,
                   help="folder the path column is relative to; offers the clip tool, which "
                        "sends audio to the client's model")
    args = p.parse_args(argv)
    db = Path(args.db).expanduser()
    if not db.exists():
        p.error(f"no database at {db}")
    make_server(db, name=args.name, max_rows=args.max_rows, timeout_s=args.timeout,
                audio_root=args.audio_root).run("stdio")


if __name__ == "__main__":
    main()
