# Features, corpus statistics & categories

musiscape describes every track with a small set of named measurements, then compares tracks and
albums through them. These are the numbers behind the album table, the fingerprints, the landscape
and the categories that `musiscape report` writes. On the bundled synthetic collection:

```python
import musiscape as ms
from musiscape import features, corpus, categorize

coll = ms.open_collection(ms.examples.demo_collection("/tmp/demo"))
f = features.load_features(features.extract_collection(coll, "/tmp/demo/analysis"))
corpus.album_stats(f)
categorize.cluster(f)
```

## Per-track features

`features.extract_collection` computes an interpretable descriptor set per
track (cached in `features.json`, extracted in parallel):

| Feature | Musical reading |
|---|---|
| `onset_rate` | note density (plucked events per second) |
| `centroid_hz` | brightness (spectral centroid) |
| `flatness` | inharmonic texture (buzz, bowls, breath) |
| `zcr`, `flux` | surface noisiness, spectral change |
| `perc_ratio` | percussive share (harmonic/percussive separation) |
| `dyn_range_db` | loud-to-quiet span within the track |
| `chroma_entropy` | pitch-class spread |
| `key`, `key_conf` | Krumhansl–Schmuckler estimate + correlation, with Temperley's (2007) key profile by default (`features.KEY_PROFILE`; `"krumhansl"` is the other choice) |
| `crest_db`, `rms_dbfs` | peak-to-RMS ratio and RMS level: the micro dynamics that limiting flattens, where `dyn_range_db` is the spread between quiet and loud sections |
| `pulse_R`, `pulse_R_null`, `pulse_bpm` | circular pulse clarity, the score of onsets at random times, and the period |
| `tempo_bpm` | perceptually-weighted tempo (what cards display) |
| `fifths_center`, `fifths_R` | tonal centre and focus on the circle of fifths |
| `tartyp` | duration-shares of Schaeffer object types |

The set is small enough to explain, and it is the interpretable
counterpart to embedding models. We accept weaker raw similarity in return
for a musical name on every axis.

!!! note "Very long tracks"
    Analysing a track costs memory in proportion to its length: the
    spectrogram, the harmonic/percussive separation and the constant-Q
    chroma all hold the whole signal. Three quarters of an hour of audio
    needs several gigabytes in one worker. If the operating system kills
    that worker, the process is gone without an exception, and the pool it
    was running in breaks.

    `extract_collection` survives this. It records what completed, then
    retries the rest one at a time in their own process with the analysis
    window capped to `retry_cap_s` (default 600 s), so a track that has
    already proved fatal is analysed on a window that fits. Capped results
    carry `analysis_capped_s`, so a shortened window is visible in the
    output and does not pass for a short track. Nothing is capped on the
    first attempt, so ordinary collections are unaffected; pass
    `retry_cap_s=None` to retry at full length instead.

!!! note "Tempo, honestly"
    Beat trackers fail on rubato material, so two numbers are kept apart.
    `pulse_R` measures *metric lock* (circular concentration of onset
    phases, 0 = free, 1 = metronomic), while `tempo_bpm` is librosa's
    perceptually-weighted estimate targeting the felt beat. Cards display
    the latter, `~`-prefixed when `has_pulse()` is false.

    `pulse_R` is read against `pulse_R_null`, the R that the same number of
    onsets of the same strengths score at random times (about 0.05 to 0.15
    for a four-minute track). `has_pulse(feat)` is true where `pulse_R` is at
    least twice its null. A four-minute metronome scores above 0.95; on 24
    tracks from a private CD collection, pop, dance and electronic tracks
    scored 2 to 9 times their null, and rubato piano and free jazz about 1.
    The period is refined within half an autocorrelation frame, without
    which a four-minute metronome at 97.3 BPM scores 0.19, and is chosen
    among the beat, its double, and its half, third and quarter, so that
    eighths and sixteenths between the beats do not cancel the resultant.

## Corpus statistics

```python
corpus.album_stats(f)    # mean/std/min/max per feature, keys, minor share
corpus.similarity(f)     # cosine matrix + album affinity & consistency
corpus.landscape(f)      # PCA coords, explained variance, loadings
corpus.tonal_spread(f)   # circular concentration of tonal centres per album
```

The affinity diagonal holds the internal consistency of the albums. An album with
one instrument and one mood scores high, while an eclectic album scores near
zero. `tonal_spread` answers a question with no linear equivalent, since key
centres have no meaningful mean: a repertoire in neighbouring keys scores R
near 1, and one that wanders the whole circle near 0.

![PCA landscape of the synthetic demo collection: each track a dot coloured by album, the three drones and the three plucked tracks in two groups at opposite ends of the first component.](../img/landscape.png)

## Categories

`categorize.cluster(f, k=None)` runs k-means in the standardised feature
space (k chosen by silhouette unless given) and describes a cluster by
its three most distinguishing features as signed z-scores:

```
category 2 (15): centroid_hz +1.4, zcr +1.2, flatness +1.0
```

That reads as "bright, noisy, inharmonic": the textural tracks, wherever
their album membership put them. A category is never only "cluster 3".

### Categories of sound

`categorize.cluster_vectors(vectors, k=20)` groups recordings by their embedding vectors, such
as CLAP vectors (`musiscape.embed`), instead of by named features: spherical k-means, so that
nearness is cosine similarity. `k` is given, since on a large collection the number is a choice
of how coarse the categories should be. Each category can be named by words and by tags:

```python
from musiscape import categorize, embed

e = embed.ClapEmbedder()
names = ["jazz", "rock", "classical", "hip hop"]
r = categorize.cluster_vectors(vectors, 20, names=names,
                               name_vectors=e.text([f"{n} music" for n in names]),
                               tags=main_genre_per_recording)
r["clusters"][0]["names"], r["clusters"][0]["tags"]
```

`names` are the words whose text vectors lie nearest the category's centre; `tags` are the most
common tags among its members, with their share, which says how mixed the category is. Some words
lie near every centre and then name every mixed category; with `relative=True` the words are
ranked by their cosine to this centre minus their mean cosine to all centres, which names what
sets a category apart. On a collection of 31,664 CD tracks in 20 categories, CLAP's first name
was the most common genre tag for 8 categories, against 1 when names were paired with another
category's tags. Ranking relative left that count at 8, and moved the first name of the
category tagged mostly pop from "world music" to "pop".
