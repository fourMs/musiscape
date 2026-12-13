# Questions to a collection

A collection of thousands of recordings raises questions that a table answers better than a
figure: how many tracks in D minor, the median level of rock records from the 1980s, the album
with the brightest sound. musiscape puts the features of a collection, and any catalogue beside
them, into one DuckDB database, and serves that database read-only to a language model through
the Model Context Protocol (MCP). The model writes SQL; the numbers in its answer come from the
measurements.

Install the extra first:

```bash
pip install "musiscape[qa]"
```

## Build the database

`collection.build_database` reads the `features.json` that `musiscape extract` writes, or JSON
lines with one record per recording, and writes a table `recordings` with one row per recording
and one column per descriptor:

```python
from musiscape import collection

collection.build_database("collection.duckdb", "analysis/features.json")
```

Tables from elsewhere go in beside it, and views join them:

```python
collection.build_database(
    "collection.duckdb",
    ["features.jsonl", "backfill.jsonl"],          # a backfill adds its columns by key
    tables={"catalogue": "catalogue.tsv",
            "failed": {"path": "failed.tsv", "names": ["audio_sha256", "path", "error"]}},
    views={"tracks": "SELECT r.*, c.label FROM recordings r LEFT JOIN catalogue c USING (path)"},
    comments={"catalogue.label": "record label from the catalogue"})
```

Each record is flattened: tags keep their names, descriptors are lifted to the top, `tartyp`
becomes `tartyp_N`, `tartyp_Np` (N′) and so on, `chroma` stays a list of 12, and `has_pulse` is
added from `features.has_pulse`. A tag column becomes numeric only when every value in it is a
number. Every descriptor column carries a comment from `collection.DESCRIPTORS` saying what it
measures and when it can be trusted, which is what a model reads before writing a query.

## Ask it

The read side is three functions:

```python
con = collection.connect("collection.duckdb")
collection.schema(con)                             # tables, columns, types, comments
collection.query(con, "SELECT key, count(*) FROM recordings "
                      "WHERE chroma_entropy < 3.4 GROUP BY 1 ORDER BY 2 DESC LIMIT 3")
```

The connection is read-only, cannot read files or reach the network, and cannot change its own
settings. `query` accepts one SELECT, returns at most `max_rows` rows with a `truncated` flag,
and stops a query after `timeout_s`. A result that looks like the answer to another question
carries `notes`: a grouped row whose group is missing (an absent composer tag ranked first as if
it were a composer), or an empty or zero result (usually a filter the question did not ask for).
The notes change nothing in the rows; they are there for a model that would otherwise accept the
result as it stands.

## Serve it to a model

```bash
musiscape-mcp --db collection.duckdb
```

starts an MCP server over stdio with three tools: `schema`, `sql` and `describe_column` (the
distribution of one column). Its instructions tell the model to answer from query results, to
give the query and the number of recordings behind each figure, to leave missing values out of
rankings, and to answer the question as asked. The caveats of each measurement (tempo without a
pulse, a key from a flat chroma) are in the column comments rather than in the instructions: a
small model given them as rules applies them as filters the question did not ask for. Register it
with Claude Code:

```bash
claude mcp add collection -- musiscape-mcp --db /path/to/collection.duckdb
```

Any client that speaks MCP can use it, including one in front of a local open model, so a
private collection need not leave the machine.

## Which model

A local model keeps a private collection on the machine. Qwen 3 14B through Ollama is the
default: it fits a 12 GB graphics card, calls the tools natively, and reasons before it answers,
which makes it slow (tens of seconds a question) but careful. Qwen 2.5 Coder 14B is the fast
alternative when it explores with the tools and reads the notes on its results; given only one
query per question it ranks missing values as values. Models of 7B and below write simple counts
well and little else. A hosted model such as Claude does best, and sees the schema, the queries
and their results, never the audio.

```bash
ollama pull qwen3:14b
```

## Check a model

`collection.results_agree(reference, answer)` compares two query results to three significant
figures, ignoring case and extra columns, and is the scoring step of an evaluation: a set of
questions, each with a reference query, put to a model and scored on whether its query returns
the reference result.
