"""Draw the documentation figures that need no music of the reader's own.

Run from the repository root with the project's environment:

    .venv/bin/python scripts/generate_doc_figures.py [--work DIR]

Every figure is drawn by musiscape's own functions on SYNTHETIC audio from
:mod:`musiscape.examples` with its fixed seed, the same audio the guide pages' examples
write: :func:`~musiscape.examples.demo_concert`, :func:`~musiscape.examples.demo_piece`
and :func:`~musiscape.examples.demo_collection`. The signals are made to show what a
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
- ``fingerprints.png``, ``landscape.png`` and ``affinity.png``: what ``musiscape
  fingerprint`` and ``musiscape landscape`` draw, by the same calls, on
  :func:`musiscape.examples.demo_collection`.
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

from musiscape.examples import (C_MAJOR, DEMO_SEED, PIECE_BOUNDARIES_S, SR, demo_collection,
                                demo_concert, demo_piece, song)

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
MAX_W = 1600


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

    import musiscape
    from musiscape import concert, corpus, features, figures, timecourse

    work = pathlib.Path(args.work or tempfile.mkdtemp(prefix="musiscape-docfig-"))
    work.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    try:
        wav = demo_concert(work / "concert") / "synthetic-concert.wav"
        y, _ = sf.read(wav, dtype="float32")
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

        t = song(60, 100, 130, C_MAJOR, np.random.default_rng(DEMO_SEED))
        figures.tempogram_plot(t, SR, IMG / "tempogram.png", width_px=1600, height_px=520,
                               title="synthetic track speeding up from 100 to 130 BPM")

        p, _ = sf.read(demo_piece(work / "piece"), dtype="float32")
        bounds = list(PIECE_BOUNDARIES_S)
        tc = timecourse.music_timecourse(p, SR)
        print("keys:", [(int(k[0]), k[1]) for k in tc["keys"]])
        paths = timecourse.timecourse_figures(tc, work / "tc", title="synthetic piece",
                                              boundaries=bounds)
        shutil.copy(paths["timecourse"], IMG / "timecourse.png")
        _fit(IMG / "timecourse.png")

        coll = musiscape.open_collection(demo_collection(work / "collection"))
        feats = features.load_features(
            features.extract_collection(coll, work / "collection-analysis", workers=1))
        stats = corpus.album_stats(feats)
        figures.fingerprints(stats, IMG / "fingerprints.png", title="demo collection")
        land = corpus.landscape(feats)
        print("landscape explained variance:", land["explained"])
        figures.landscape_plot(feats, land, IMG / "landscape.png")
        sim = corpus.similarity(feats)
        print("affinity:", sim["affinity"])
        figures.affinity_plot(sim["affinity"], IMG / "affinity.png")
    finally:
        if not args.work:
            shutil.rmtree(work, ignore_errors=True)

    for name in ("concert_flatness", "concert_timeline", "tempogram", "timecourse",
                 "fingerprints", "landscape", "affinity"):
        _fit(IMG / f"{name}.png")
        print(IMG / f"{name}.png")


if __name__ == "__main__":
    main()
