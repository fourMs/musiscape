# Collections & tracks

Every analysis in musiscape starts from a collection: a folder of audio files in which each
subfolder is an album.

`open_collection(root)` scans a folder tree: every directory that directly
contains audio becomes an `Album` (named by its path relative to the root;
files sitting in the root itself form the album `"."`), and every audio file
a `Track` named by its stem.

```python
coll = musiscape.open_collection("~/Music/my-collection")
coll.album_names        # ["ebb tide", "inta", ...]
coll.tracks             # flat list across albums
```

Without a collection at hand, `musiscape.examples.demo_collection` writes a synthetic one of two
albums with three tracks each:

```python
root = musiscape.examples.demo_collection("/tmp/demo")
musiscape.open_collection(root).album_names    # ['drone album', 'plucked album']
```

The scan is tag-free by design: album membership comes from folders, titles
from filenames. This has two consequences:

- Duplicates count twice. If a collection holds both `mp3/` and lossless
  `wav/` copies, both are scanned. Point musiscape at the subset to be
  analysed (or build a symlink/copy tree).
- Nested folders are albums too. `wav cd quality/Album_wav/` becomes its
  own album named by the relative path.

Supported extensions: `.mp3 .wav .flac .ogg .m4a .aiff .aif`. Decoding goes
through librosa, and all analysis runs on a mono 22.05 kHz reference.
