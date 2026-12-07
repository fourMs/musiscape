"""Synthetic music, so the documentation runs with no recordings of the reader's own.

Every example in the guides points at `~/Music/my-collection`, which is a folder the
reader may not have and which certainly does not contain what the text assumes. This
module writes a small collection that does: two albums of three tracks, one plucked and
one drone, chosen so that the contrast the analysis is supposed to find is actually
there.

    >>> import musiscape as ms
    >>> root = ms.examples.demo_collection("/tmp/demo")
    >>> coll = ms.open_collection(root)
    >>> coll.album_names
    ['drone album', 'plucked album']

Then anything in the guides works against `root`, including the command line::

    musiscape report /tmp/demo

It is SYNTHETIC. The tracks are sine tones with envelopes, not music, so they are useful
for learning what each command produces and for checking an installation, and useless as
material for a claim about music. The test suite builds its collection with these same
functions, which is why they are worth trusting to run and not worth citing.

:func:`demo_concert` writes a synthetic live set for the concert guide, and
:func:`demo_piece` a synthetic piece in three sections for the time-course guide.
``scripts/generate_doc_figures.py`` draws the figures on those pages from the same
functions with the same seed, so the examples and the figures show one recording.
"""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np

__all__ = ["SR", "plucks", "drone", "demo_collection", "song", "applause", "talk", "quiet",
           "synthetic_concert", "synthetic_piece", "demo_concert", "demo_piece",
           "DEMO_SEED", "PIECE_BOUNDARIES_S"]

SR = 22050

# Two albums, three tracks each, at pitches far enough apart to be separable and close
# enough to sit in one key region. Frozen: the doctest above and the test suite's
# assertions about album separation both depend on these exact values.
_PLUCK_FREQS = (220.0, 294.0, 392.0)
_DRONE_FREQS = (110.0, 147.0, 196.0)


def plucks(dur: float, spacing: float, freq: float, seed: int = 0) -> np.ndarray:
    """A repeating plucked note: sharp onsets, fast decay, high onset rate."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros(len(t))
    for s in np.arange(0.2, dur - 0.3, spacing):
        i = int(s * SR)
        seg = np.arange(min(len(t) - i, int(0.25 * SR))) / SR
        y[i:i + len(seg)] += np.exp(-seg / 0.05) * np.sin(2 * np.pi * freq * seg)
    return 0.5 * y + 1e-4 * rng.standard_normal(len(t))


def drone(dur: float, freq: float, am: float = 0.3, seed: int = 0) -> np.ndarray:
    """A sustained tone with slow amplitude modulation: almost no onsets."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    y = np.sin(2 * np.pi * freq * t) * (1 + am * np.sin(2 * np.pi * 0.3 * t))
    return 0.4 * y + 1e-4 * rng.standard_normal(len(t))


def demo_collection(path, dur_s: float = 10.0) -> pathlib.Path:
    """Write the two-album demo collection under ``path`` and return that folder.

    Six WAV files of ``dur_s`` seconds each, about 1.3 MB at the default. Existing files
    are overwritten, so calling it twice is safe.

    Args:
        path (str | pathlib.Path): Folder to write into. Created if it does not exist.
        dur_s (float): Seconds per track. Shorten it to make a smoke test quick; the
            defaults in the guides assume 10.

    Returns:
        pathlib.Path: The collection root, ready for :func:`musiscape.open_collection`.
    """
    import soundfile as sf

    root = pathlib.Path(path).expanduser()
    plucked, droned = root / "plucked album", root / "drone album"
    plucked.mkdir(parents=True, exist_ok=True)
    droned.mkdir(parents=True, exist_ok=True)

    for i, f in enumerate(_PLUCK_FREQS):
        sf.write(plucked / f"0{i + 1} pluck {int(f)}.wav",
                 plucks(dur_s, 0.25, f, seed=i), SR)
    for i, f in enumerate(_DRONE_FREQS):
        sf.write(droned / f"0{i + 1} drone {int(f)}.wav",
                 drone(dur_s, f, seed=10 + i), SR)
    return root


# ---------------------------------------------------------------------------------------
# A concert and a piece: harmonic tones and plucks for music, dense noise bursts for
# applause, and alternating voiced and unvoiced bursts for talk.

DEMO_SEED = 20261206
PIECE_BOUNDARIES_S = (60, 120)

# MIDI note numbers of the chord tones
C_MAJOR = [(60, 64, 67), (65, 69, 72), (67, 71, 74), (60, 64, 67)]
A_MINOR = [(57, 60, 64), (62, 65, 69), (64, 68, 71), (57, 60, 64)]
G_MAJOR = [(55, 59, 62), (60, 64, 67), (62, 66, 69), (55, 59, 62)]
FS_MINOR = [(42, 45, 49), (47, 50, 54), (42, 45, 49), (49, 53, 56)]
A_MAJOR = [(69, 73, 76), (74, 78, 81), (76, 80, 83), (69, 73, 76)]


def _hz(midi):
    return 440.0 * 2 ** ((np.asarray(midi, float) - 69) / 12)


def _tone(f, n, partials=5):
    t = np.arange(n) / SR
    return sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, partials + 1))


def song(dur, bpm_from, bpm_to, chords, rng, pad=0.25, pluck=1.0) -> np.ndarray:
    """Plucked chord tones on a beat that runs from ``bpm_from`` to ``bpm_to``, over a pad."""
    n = int(dur * SR)
    y = np.zeros(n)
    bar = n // len(chords)
    for i, ch in enumerate(chords):
        a, b = i * bar, min((i + 1) * bar, n)
        for f in _hz(ch):
            y[a:b] += pad * _tone(f, b - a, 3) / 3
    t = 0.0
    k = 0
    while t < dur - 0.3:
        bpm = bpm_from + (bpm_to - bpm_from) * t / dur
        i = int(t * SR)
        ch = chords[min(i // bar, len(chords) - 1)]
        f = _hz(ch[k % len(ch)]) * 2
        m = min(n - i, int(0.4 * SR))
        env = np.exp(-np.arange(m) / SR / 0.08)
        y[i:i + m] += pluck * env * _tone(f, m, 6) / 2
        t += 60.0 / bpm
        k += 1
    y += 0.003 * rng.standard_normal(n)           # room tone under the band
    return y / np.max(np.abs(y)) * 0.3


def applause(dur, rng, level=0.3) -> np.ndarray:
    """Dense independent claps: short, bright noise bursts at random times."""
    n = int(dur * SR)
    y = np.zeros(n)
    m = int(0.012 * SR)
    env = np.exp(-np.arange(m) / (0.003 * SR))
    for i in rng.integers(0, n - m, int(dur * 250)):
        y[i:i + m] += env * rng.standard_normal(m)
    y = np.diff(y, prepend=0.0)                    # tilt towards the treble
    fade = np.minimum(1.0, np.linspace(0, 3, n)) * np.minimum(1.0, np.linspace(4, 0, n))
    return y / np.max(np.abs(y)) * level * fade


def talk(dur, rng, level=0.35) -> np.ndarray:
    """Syllables: a voiced vowel on a gliding pitch, then an unvoiced consonant, then a pause."""
    n = int(dur * SR)
    y = np.zeros(n)
    i = 0
    while i < n - SR // 2:
        v = int(rng.uniform(0.12, 0.22) * SR)
        f0 = rng.uniform(110, 160)
        t = np.arange(v) / SR
        ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.1 * np.sin(2 * np.pi * 3 * t))) / SR
        vow = sum(np.sin(k * ph) / k for k in range(1, 12)) * np.hanning(v)
        y[i:i + v] += vow
        i += v
        c = int(rng.uniform(0.05, 0.10) * SR)
        y[i:i + c] += 0.6 * np.diff(rng.standard_normal(c + 1)) * np.hanning(c)
        i += c + int(rng.uniform(0.03, 0.25) * SR)
    y += 0.002 * rng.standard_normal(n)
    return y / np.max(np.abs(y)) * level


def quiet(dur, rng) -> np.ndarray:
    """Room tone: faint white noise."""
    return 0.001 * rng.standard_normal(int(dur * SR))


def synthetic_concert(rng) -> np.ndarray:
    """365 s at :data:`SR`: three songs with applause after each, and a spoken introduction.

    The songs run from 15 to 95 s (C major, 118 BPM), 135 to 230 s (A minor, 84 BPM) and
    260 to 335 s (G major, 138 BPM). Talk fills 110 to 135 s.
    """
    parts = [
        quiet(15, rng),
        song(80, 118, 118, C_MAJOR, rng),
        applause(15, rng),
        talk(25, rng),
        song(95, 84, 84, A_MINOR, rng, pad=0.5, pluck=0.6),
        applause(18, rng),
        quiet(12, rng),
        song(75, 138, 138, G_MAJOR, rng),
        applause(20, rng),
        quiet(10, rng),
    ]
    return np.concatenate(parts).astype(np.float32)


def synthetic_piece(rng) -> np.ndarray:
    """180 s at :data:`SR` in three sections of 60 s, with :data:`PIECE_BOUNDARIES_S` between.

    C major plucks at 100 BPM, a low F-sharp minor drone, and a bright A major passage at
    140 BPM.
    """
    a = song(60, 100, 100, C_MAJOR, rng)
    b = song(60, 60, 60, FS_MINOR, rng, pad=1.0, pluck=0.05)
    c = song(60, 140, 140, A_MAJOR, rng, pad=0.15)
    return np.concatenate([a, b, c]).astype(np.float32)


def _folder(path, prefix):
    if path is None:
        return pathlib.Path(tempfile.mkdtemp(prefix=prefix))
    root = pathlib.Path(path).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root


def demo_concert(path=None, seed: int = DEMO_SEED) -> pathlib.Path:
    """Write a synthetic concert as ``synthetic-concert.wav`` and return its folder.

    One WAV file of 365 s, about 16 MB, from :func:`synthetic_concert`: three songs, applause
    after each, a spoken introduction and room tone. The folder is what ``musiscape segment``
    and :func:`musiscape.concert.find_songs` take. The same ``seed`` gives the same samples.

    Args:
        path (str | pathlib.Path | None): Folder to write into, created if it does not
            exist. ``None`` makes a new temporary folder, which the caller deletes.
        seed (int): Seed of the random parts (room tone, applause, talk).

    Returns:
        pathlib.Path: The folder holding ``synthetic-concert.wav``.
    """
    import soundfile as sf

    root = _folder(path, "musiscape-concert-")
    sf.write(root / "synthetic-concert.wav", synthetic_concert(np.random.default_rng(seed)), SR)
    return root


def demo_piece(path=None, seed: int = DEMO_SEED) -> pathlib.Path:
    """Write a synthetic piece in three sections as ``synthetic-piece.wav`` and return the file.

    One WAV file of 180 s, about 8 MB, from :func:`synthetic_piece`, with section
    boundaries at :data:`PIECE_BOUNDARIES_S`. The same ``seed`` gives the same samples.

    Args:
        path (str | pathlib.Path | None): Folder to write into, created if it does not
            exist. ``None`` makes a new temporary folder, which the caller deletes.
        seed (int): Seed of the room tone under each section.

    Returns:
        pathlib.Path: The path of ``synthetic-piece.wav``.
    """
    import soundfile as sf

    out = _folder(path, "musiscape-piece-") / "synthetic-piece.wav"
    sf.write(out, synthetic_piece(np.random.default_rng(seed)), SR)
    return out
