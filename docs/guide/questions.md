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

Genre tags are what a ripper or an owner typed, and one genre has many spellings.
`musiscape.genres.normalise` maps a tag to MusicBrainz genre names, so that a table from tag to
names (`genres.normalise_all`) can be loaded beside the recordings and a view can carry a list of
names per recording:

```python
from musiscape import genres
genres.normalise("Hip Hop/Rap - New York (Def Jam)")   # ['hip hop']
genres.normalise("Alternative & Punk")                 # ['alternative rock', 'punk']
genres.normalise("Other")                              # []
```

The audio itself is a third route to a recording's identity, beside the tags and a match of the
album to a catalogue. `musiscape.link` looks up Chromaprint fingerprints at AcoustID, which links
them to MusicBrainz recordings, and compares the names each route gives:

```python
from musiscape import link
answer = link.acoustid_lookup(fingerprint, duration_s, key)   # AcoustID application key
link.same_title("Mass For The Feast Of St. Thomas Of Canterbury",
                ["Mass for the Feast of St Thomas of Canterbury: Sanctus"])   # True
link.same_artist("Yo-Yo Ma", ["Tanya Tomkins"])                             # False
```

A lookup sends the fingerprint and the duration and nothing else. AcoustID's score says how
alike two fingerprints are; its link to a MusicBrainz recording is a user's claim, so where the
tags and AcoustID disagree, either can be the one that is wrong.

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

## Search by sound

Questions about how recordings sound ("slow solo piano with a lot of reverb", "tracks like this
one") need a description of the sound that text can be compared with. `musiscape.embed` gives
each recording a CLAP vector: three 10-second windows at a quarter, a half and three quarters of
the recording, embedded by `laion/larger_clap_general` and averaged. Install the extra first:

```bash
pip install "musiscape[embed]"
```

```python
from musiscape import collection, embed

e = embed.ClapEmbedder()                       # the GPU when there is one
vec = embed.embed_recording(e, "track.flac", duration_s=241.0)
collection.add_embeddings("collection.duckdb", keys, vectors, model=embed.MODEL)
con = collection.connect("collection.duckdb")
collection.similar(con, e.text("solo piano, slow and quiet")[0], k=10)
collection.similar(con, collection.vector_of(con, key), where="t.genre = 'Jazz'")
```

With vectors in the database, `musiscape-mcp` offers a fourth tool, `similar`, which takes a
description in words or the identifier of another recording, and an SQL condition to search
within. A similarity is a distance in the model's space, not a listener's judgement; compare it
between results rather than read it alone.

Describe the sound rather than name a genre. CLAP was trained on captions of audio, and on the
first test collection a genre name alone often found little of that genre, where a description
of its sound found it well above chance: "salsa with brass, piano montuno and congas" against
"latin music". For a genre as the tags give it, filter on the tags instead.

`ClapEmbedder` refuses a model whose logit scale is that of an untrained one. LAION's music-only
model, `laion/larger_clap_music`, is such a case on Hugging Face: it scores every clip against
every text near zero, with transformers 4 and 5 alike.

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
