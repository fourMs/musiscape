# Command line

The package runs from one command:

```
musiscape <verb> <collection-folder> [options]
```

A collection folder holds one subfolder per album, and `open_collection` reads it.
[Collections & tracks](guide/collections.md) defines what counts as a track. Output goes to
`<collection>/analysis/` unless `-o` says otherwise, and the folder is created if it does not
exist.

## The verbs

| verb | what it does | what it writes |
|---|---|---|
| `probe` | lists albums and their tracks, reading no audio | nothing, prints to the terminal |
| `extract` | computes per-track features; resumes after an interruption | `features.json` (`features.partial.jsonl` while it runs) |
| `fingerprint` | per-album profile bars from those features | `fingerprints.png`, `album_stats.json` |
| `landscape` | PCA map of the collection plus an affinity matrix | `landscape.png`, `affinity.png` |
| `categorize` | k-means over the features, with a named signature per category | `categories.json`, and the signatures to the terminal |
| `report` | runs the analysis end to end and writes the summary page | `README.md` in the output folder, with the figures beside it |
| `thumbnails` | one visual thumbnail per track | an image per track |
| `poster` | a single sheet of the whole collection | one image |
| `sonic` | a sonic thumbnail per track: about 12 s of audio summarising it | an audio file per track |
| `segment` | finds the songs in a continuous concert recording, video included, labels every second of it (by spectral flatness, or by AudioSet tags with `--method panns`), optionally aligns them to a setlist, and exports the non-music spans for a soundscape toolbox | `songs.json`, `regions.json`, `timeline.png`, `setlist.json`, one audio file per song under `songs/`, and the rest under `other/` |
| `figures` | labelled chromagram and tempogram per track, the readable counterpart to the thumbnail cards | two PNGs per track under `figures/` |
| `pdf` | summary table of every track's estimates, then a page of figures per track | `report.pdf` |
| `transcribe` | transcribes the piano in every recording of a folder to note events (optional extra `musiscape[transcribe]`; the 170 MB model downloads on first use) | `<name>_notes.csv` (onset, offset, MIDI pitch, velocity), `<name>_notes.mid`, `<name>_notes_1hz.csv` |
| `timecourse` | the per-second time-course of every recording in a folder: chroma and windowed keys, harmonic change, tempogram with pulse clarity, timbre, register, timbre novelty | `<name>_timecourse.csv`, `<name>_keys.csv`, and the chromagram, tempogram and time-course figures with raw strips |
| `map` | a 2-D map of a collection database by its stored vectors (t-SNE), with a check of the neighbours it keeps (extra `musiscape[map]`; `--vectors`, `--audio-root`, `--title`) | `map.html`, `map.png`, `map-check.json`, `coords.npz` in `<database folder>/map/` |

`extract` runs first inside any verb that needs features, so the verbs above it in the table can
be run on their own. `probe`, `thumbnails`, `poster` and `sonic` do not need `features.json` to
exist, though `thumbnails` uses it if it is there.

`map` reads a collection database rather than a folder: `musiscape map collection.duckdb`.

`segment`, `timecourse` and `transcribe` are the exceptions to the collection rule. They read a folder of *recordings*, not a
collection, because a folder of camera files holds no audio files at all. What `segment` writes is a
collection, which the other verbs then accept. See [Concerts & long recordings](guide/concerts.md).

## Options

| option | applies to | meaning |
|---|---|---|
| `-o`, `--out` | all | output folder; default `<collection>/analysis` |
| `--workers N` | everything that reads audio | parallel workers, default 4 |
| `--duration N` | `extract`, `report` and anything that extracts | analyse only the first N seconds of each track, which is how to try a large collection quickly |
| `-k N` | `categorize`, `report` | number of categories; chosen automatically when omitted |
| `--style NAME` | `thumbnails`, `poster` | which thumbnail to draw, default `mel` |
| `--min-song N` | `segment` | shortest span counted as a song, default 60 s |
| `--min-gap N` | `segment` | shortest break that ends a song, default 12 s |
| `--width N` | `figures`, `segment` | export width in pixels, default 1920 |
| `--method heuristic\|panns` | `segment` | how the seconds are labelled: spectral flatness (default) or AudioSet posteriors via `ambiscape[ml]` (`musiscape[tagging]`), which is right about loud rock and noise music and moves each song's start back to where the sound begins |
| `--device cpu\|cuda\|auto` | `segment --method panns` | where PANNs runs; `auto` takes a GPU when torch sees one |
| `--setlist FILE` | `segment` | a running order (`.json` list or the first table of a `.docx`) aligned to the songs; writes `setlist.json` and adds `setlist` to each song in `songs.json` |

`--style` accepts `mel`, `chroma`, `tempo`, `combo`, `barcode`, `ssm`, `trajectory`, `keyscape`,
`rhythm`, `wave`, `vinyl`, `spiral`, `tonnetz`, `arcs`, `schaeffer`, `tarsom` and `stereo`.
`poster` accepts only `barcode` and `vinyl`, and falls back to `barcode` for anything else. The
styles are shown in [Visual thumbnails & posters](guide/thumbnails.md).

## Figures vs. thumbnails

The two verbs are kept apart by design. `thumbnails` draws cards for *browsing*, with no axes, since
at card size axes are noise and the aim is to recognise a piece at a glance. `figures` draws the
same material to be *read*. Every axis carries its unit, time runs in `m:ss`, and the tempo axis is
logarithmic so that 60→120 occupies the same space as 120→240. Use the cards to find the track and
the figures to argue about it.

`pdf` puts both kinds of information in one document: a table of all estimates with the share of
analysis windows that agreed on them, then one page of figures per track. Nothing in it claims to say
whether a track has a pulse. [Concerts & long recordings](guide/concerts.md) explains why no measure
tried could answer that question.

![Tempogram of a synthetic track that speeds up from 100 to 130 BPM, as the figures verb draws it, with time in m:ss and a logarithmic tempo axis in BPM.](img/tempogram.png)

## The sonic thumbnail

`sonic` is the one verb with no visual output. It picks up to three segments from a track by the
track's own structure (the most representative passage, the peak-energy climax, and the most
contrasting section that still carries energy). It places them in chronological order and joins
them with equal-power crossfades, so the summary keeps the piece's own dramaturgy. Nothing is
learned, so the choice is deterministic and can be explained for any track.

## Examples

```
musiscape probe       ~/Music/my-collection
musiscape report      ~/Music/my-collection --workers 8
musiscape extract     ~/Music/my-collection --duration 60     # a quick pass over a big collection
musiscape segment     ~/video/concert                         # a live set, cut into songs
musiscape figures     ~/Music/my-collection --width 1920      # readable chromagrams and tempograms
musiscape pdf         ~/Music/my-collection                   # the hand-it-over report
musiscape categorize  ~/Music/my-collection -k 6
musiscape thumbnails  ~/Music/my-collection --style combo
musiscape sonic       ~/Music/my-collection
```

## The MCP server

`musiscape-mcp --db collection.duckdb` serves a database written by `collection.build_database`
to an MCP client over stdio, read-only; it needs the `qa` extra.
[Questions to a collection](guide/questions.md) describes the tools it offers.
