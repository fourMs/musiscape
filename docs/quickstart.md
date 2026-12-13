# Quickstart

## A first run with the bundled examples

The commands below point at `~/Music/my-collection`, a folder that may not exist.
This builds a stand-in:

```python
import musiscape as ms

root = ms.examples.demo_collection("/tmp/demo")   # 2 albums, 3 tracks each
```

```bash
musiscape report /tmp/demo
```

Two albums of synthetic tracks, one plucked and one drone, chosen so that the contrast
the analysis looks for is present. The folder takes about 1.3 MB. Every command on this
page works against `/tmp/demo`, which checks an installation and shows what a command
produces before it meets real music.

The tracks are sine tones with envelopes. They serve for learning the tools and support
no claim about music. The test suite builds its collection with the same
function.

## Collections

A *collection* is a folder tree, where every subfolder holding audio
files (wav/mp3/flac/ogg/m4a) becomes an album and every file a track. No
metadata tags are required, since the folder structure people already keep their
music in is the ground truth.

```bash
musiscape probe       ~/Music/my-collection    # list albums and tracks
musiscape report      ~/Music/my-collection    # everything → analysis/README.md
musiscape extract     ~/Music/my-collection    # features only → features.json
musiscape fingerprint ~/Music/my-collection    # per-album profile bars
musiscape landscape   ~/Music/my-collection    # PCA map + affinity matrix
musiscape categorize  ~/Music/my-collection    # k-means with named signatures
musiscape thumbnails  ~/Music/my-collection --style combo
musiscape poster      ~/Music/my-collection    # collection barcode poster
musiscape sonic       ~/Music/my-collection    # ~12 s audio summary per track
```

A large collection takes hours. `extract` can be stopped at any time, by Ctrl-C, a reboot or a drive that drops off: every finished track is saved at once in `features.partial.jsonl`, and the same command run again continues where it stopped.

Recordings longer than 5 minutes, such as DJ mixes, concerts or lectures, are analysed in 5-minute blocks, with the same descriptors as a whole-signal analysis, so memory depends on the block rather than the recording; the decoded audio itself, about 5 MB a minute, is the part that still grows.


Everything lands in `<collection>/analysis/` by default (`-o` overrides).
Feature extraction is cached in `features.json`. Delete the file to
force re-extraction. `--workers N` parallelises, `--duration S` analyses
only the first S seconds per track, and `-k` fixes the number of categories
(otherwise chosen by silhouette).

`report` produces a per-collection `README.md` with an album table,
overview figures, self-explaining categories, and the corpus extremes:

![PCA landscape of the synthetic demo collection: the drone album and the plucked album in two groups at opposite ends of the first component.](img/landscape.png)
![Album affinity of the synthetic demo collection: each album similar to itself on the diagonal and dissimilar to the other off it.](img/affinity.png)

## In Python

```python
import musiscape
from musiscape import features, corpus, categorize, thumbnails

coll = musiscape.open_collection("~/Music/my-collection")
f = features.load_features(features.extract_collection(coll, "analysis"))

corpus.album_stats(f)      # per-album fingerprints
corpus.similarity(f)       # track matrix + album affinity/consistency
corpus.landscape(f)        # PCA coords, variance, loadings
corpus.tonal_spread(f)     # key-space clustering per album (circular)
categorize.cluster(f)      # interpretable categories
thumbnails.render_collection(coll, "analysis", style="vinyl")
```
