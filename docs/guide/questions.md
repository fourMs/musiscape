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

With `--audio-root`, the folder the `path` column is relative to, the server offers a `clip`
tool as well: up to 30 s of one recording as MP3, from the middle unless a start is given, so
that a client which plays audio can let the answer be heard, and a model that hears audio can
listen to it. The clip goes to whatever model the client uses, so leave `--audio-root` out
where the audio must not leave the machine. A path in the database that leads outside the
folder is refused.

```bash
musiscape-mcp --db collection.duckdb --audio-root /path/to/music
```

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

## Map the collection

With vectors in the database, `musiscape.soundmap` draws the whole collection on one page, so
that recordings which sound alike lie near each other. `project` places each recording by t-SNE
on its vector, after PCA to 50 dimensions; `neighbour_check` measures what the flattening keeps;
`collection_map` does both and writes the page. Install the extra first:

```bash
pip install "musiscape[map]"
musiscape map collection.duckdb --audio-root /path/to/music
```

```python
from musiscape import soundmap

c = soundmap.collection_map("collection.duckdb", "map", label_column="genres",
                            group_column=("folder_artist", "folder_album"),
                            audio_root="/path/to/music")
c["label_map"], c["label_chance"], c["kept"]
```

`map.html` holds every recording and loads nothing from the network. It zooms and pans, finds
titles, artists and albums, colours by genre tag, release decade, tempo, mode or pulse where the
database has those columns, and plays a recording on a click when `audio_root` is reachable.
`map.png` is the same map coloured by genre.

t-SNE keeps neighbourhoods and gives up global distances: the axes mean nothing, and the position
of one island relative to another is not to be read. The check says how much of the
neighbourhood survives. `kept` is the share of each recording's 10 nearest neighbours in the full
space that are among its 10 nearest on the map. `label_map` and `label_full` are the shares of
neighbours with the same label in the two spaces, and `label_chance` the share with the labels
shuffled, the control. Tracks of one album share a tag and a sound, so `same_group` counts the
neighbours from a recording's own group and `label_other_groups` the label agreement among the
neighbours from other groups. On a collection of 31,664 CD tracks with CLAP vectors, 63% of map
neighbours shared the genre tag, against 66% in 512 dimensions and 14% shuffled; 53% did among
neighbours from other albums, and 41% of neighbours were kept. The coordinates are cached in
`coords.npz` and reused while the recordings are the same.

Three tools on the page go beyond colour. Album outlines draw the hull of every group of 3 or
more recordings, and a click outlines the clicked recording's own; `group_spread` puts a number
on them, the median spread of a group against random sets of the same size. A group larger than
`max_group` (100) is no group, since such a folder is a placeholder of the ripping software
("Unknown Album") or several albums, not one. On the CD collection the 2,223 albums spread 0.24
times as much as random sets. A year slider, with a play button, shows only the recordings
released up to a year and marks that year's. A sound path joins two recordings by a chain of
near neighbours in the full space: `neighbour_graph` stores each recording's 10 nearest by
cosine in the page, and `sound_path` (run in the browser too) finds the chain with the least sum
of squared steps, which prefers many small steps to a few large jumps. Each step of the path
plays on a click. `path_k=0` leaves the graph out and the page smaller.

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
