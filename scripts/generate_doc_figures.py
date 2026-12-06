"""Draw the documentation figures that need no music of the reader's own.

Run from the repository root with the project's environment:

    .venv/bin/python scripts/generate_doc_figures.py [--work DIR]

Every figure is drawn by musiscape's own functions on SYNTHETIC audio built here with a
fixed seed: harmonic tones and plucks for music, dense noise bursts for applause, and
alternating voiced and unvoiced bursts for talk. The signals are made to show what a
function draws, not to stand for any real recording, and the alt text of every figure
says so. Output goes to ``docs/img/``; the audio is written to a work folder, which is
deleted at the end unless ``--work`` names one.

Figures written:

- ``concert_flatness.png``: per-second log spectral flatness of a synthetic concert, as
  a histogram with the Otsu cut that :func:`musiscape.concert.music_mask` uses.
- ``concert_timeline.png``: :func:`musiscape.figures.concert_timeline` on the same
  concert, after :func:`musiscape.concert.find_songs` and
  :func:`musiscape.concert.map_regions`.
- ``tempogram.png``: :func:`musiscape.figures.tempogram_plot` on a synthetic track that
  speeds up from 100 to 130 BPM.
- ``timecourse.png``: the five-panel time-course from
  :func:`musiscape.timecourse.timecourse_figures` on a synthetic piece in three sections.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import tempfile

import numpy as np
import soundfile as sf

SR = 22050
ROOT = pathlib.Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
MAX_W = 1600

# MIDI note numbers of the chord tones used below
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


def song(dur, bpm_from, bpm_to, chords, rng, pad=0.25, pluck=1.0):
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


def applause(dur, rng, level=0.3):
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


def talk(dur, rng, level=0.35):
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


def quiet(dur, rng):
    return 0.001 * rng.standard_normal(int(dur * SR))


def synthetic_concert(rng):
    """About 7 minutes: three songs with applause after each, and a spoken introduction."""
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


def synthetic_piece(rng):
    """Three sections of 60 s: C major at 100 BPM, a low F-sharp minor drone, a bright A major at 140 BPM."""
    a = song(60, 100, 100, C_MAJOR, rng)
    b = song(60, 60, 60, FS_MINOR, rng, pad=1.0, pluck=0.05)
    c = song(60, 140, 140, A_MAJOR, rng, pad=0.15)
    return np.concatenate([a, b, c]).astype(np.float32), [60, 120]


def _fit(path):
    """Downscale a PNG wider than MAX_W, keeping its aspect ratio."""
    from PIL import Image
    im = Image.open(path)
    if im.width > MAX_W:
        h = round(im.height * MAX_W / im.width)
        im.convert("RGB").resize((MAX_W, h), Image.LANCZOS).save(path, optimize=True)


def flatness_figure(y, out):
    """Histogram of per-second log flatness, with the cut music_mask would use."""
    import matplotlib.pyplot as plt
    from musiscape import concert, figures

    f = concert.region_features(y, SR)
    cut, lo, hi = concert._otsu(f["flatness"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(f["flatness"], bins=60, color=figures.PALETTE[0], alpha=0.85)
    ax.axvline(cut, color=figures.PALETTE[1], lw=2)
    ax.text(cut, ax.get_ylim()[1] * 0.75, "  threshold (Otsu)", color=figures.PALETTE[1],
            fontsize=9, va="top")
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.25)
    ax.text(lo, ymax * 1.08, "tonal: songs", ha="center", color=figures.INK, fontsize=9)
    ax.text(hi, ymax * 1.08, "flat: applause, talk, room", ha="center",
            color=figures.INK, fontsize=9)
    ax.set_xlabel("spectral flatness per second (log10, lower is more tonal)",
                  color=figures.MUT, fontsize=9)
    ax.set_ylabel("seconds", color=figures.MUT, fontsize=9)
    figures._style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return cut, lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", help="keep the synthetic audio in this folder")
    args = ap.parse_args(argv)

    from musiscape import concert, figures, timecourse

    work = pathlib.Path(args.work or tempfile.mkdtemp(prefix="musiscape-docfig-"))
    work.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    try:
        rng = np.random.default_rng(20261206)

        y = synthetic_concert(rng)
        wav = work / "concert" / "synthetic-concert.wav"
        wav.parent.mkdir(exist_ok=True)
        sf.write(wav, y, SR)
        cut, lo, hi = flatness_figure(y, IMG / "concert_flatness.png")
        print(f"flatness: cut {cut:.2f}, modes {lo:.2f} and {hi:.2f}")
        songs = concert.find_songs([wav])
        rmap = concert.map_regions([wav], songs=songs)
        for s in songs:
            print(f"song {s['index']}: {s['start_s']:.0f} to {s['end_s']:.0f} s")
        for sp in rmap["spans"]:
            print(f"  {sp['label']:9s} {sp['start_s']:6.0f} {sp['end_s']:6.0f}")
        figures.concert_timeline(rmap["spans"], rmap["total_s"], IMG / "concert_timeline.png",
                                 width_px=1600, height_px=300, title="synthetic concert",
                                 level=rmap["level_db"])

        t = song(60, 100, 130, C_MAJOR, rng)
        figures.tempogram_plot(t, SR, IMG / "tempogram.png", width_px=1600, height_px=520,
                               title="synthetic track speeding up from 100 to 130 BPM")

        p, bounds = synthetic_piece(rng)
        tc = timecourse.music_timecourse(p, SR)
        print("keys:", [(int(k[0]), k[1]) for k in tc["keys"]])
        paths = timecourse.timecourse_figures(tc, work / "tc", title="synthetic piece",
                                              boundaries=bounds)
        shutil.copy(paths["timecourse"], IMG / "timecourse.png")
        _fit(IMG / "timecourse.png")
    finally:
        if not args.work:
            shutil.rmtree(work, ignore_errors=True)

    for name in ("concert_flatness", "concert_timeline", "tempogram", "timecourse"):
        _fit(IMG / f"{name}.png")
        print(IMG / f"{name}.png")


if __name__ == "__main__":
    main()
