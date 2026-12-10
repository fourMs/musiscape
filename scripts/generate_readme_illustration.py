"""Draw the README header illustration, docs/img/musiscape_readme.png.

Run from the repository root with the project's environment:

    .venv/bin/python scripts/generate_readme_illustration.py [--work DIR] [--pianist PATH]

A 1920 x 1080 collage of seven axis-free panels, every one drawn by musiscape's own
functions and shown as an image, not a plot:

- on the sound track of MGT-python's public example ``pianist.avi`` (extracted with ffmpeg; its silent ends are trimmed):
  the mel spectrogram, self-similarity matrix and keyscape of the thumbnail styles,
  ``music.chromagram``, ``figures.draw_tempogram`` and ``transcribe.transcribe_piano``;
- the spiral and tonnetz thumbnail styles of the same sound track.

Only the public example is used. The work folder holds the audio and a
cached transcription; it is deleted at the end unless ``--work`` names one.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img" / "musiscape_readme.png"
PIANIST = pathlib.Path.home() / "github/MGT-python/musicalgestures/examples/pianist.avi"

W, H, MARGIN, GUT = 1920, 1080, 24, 14
BG, PANEL, INK, MUT, EDGE = "#0b0f1a", "#111726", "#d7dbe6", "#8a93a8", "#2a3350"
MONO = "DejaVu Sans Mono"
CYAN, AMBER, GREEN, ROSE, VIOLET = "#4cc9f0", "#f4a261", "#2ec4b6", "#f472b6", "#a78bfa"


def run_ffmpeg_audio(src, dst):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vn", "-ac", "1",
                    "-ar", "44100", str(dst)], check=True)


class Canvas:
    """A 1920 x 1080 figure with pixel-placed, axis-free panels."""

    def __init__(self):
        import matplotlib.pyplot as plt
        plt.rcParams["font.family"] = MONO
        self.plt = plt
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)

    def panel(self, x, y, w, h, label):
        ax = self.fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], facecolor=PANEL)
        ax.set_axis_off()
        self.fig.text((x + 10) / W, 1 - (y + 8) / H, label, color="#c9cfdd", fontsize=10,
                      va="top", ha="left", zorder=10,
                      bbox=dict(fc=BG, ec="none", pad=2.0, alpha=0.6))
        return ax


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", help="keep the work files in this folder")
    ap.add_argument("--pianist", default=str(PIANIST), help="path of pianist.avi")
    args = ap.parse_args(argv)

    import librosa
    import pandas as pd
    from matplotlib.collections import LineCollection
    from matplotlib.patches import FancyBboxPatch
    from musiscape import figures, music, thumbnails, transcribe

    work = pathlib.Path(args.work or tempfile.mkdtemp(prefix="musiscape-readme-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        # ---- data
        pw = work / "pianist.wav"
        if not pw.exists():
            run_ffmpeg_audio(args.pianist, pw)
        yp, sp = sf.read(pw, dtype="float32")
        cache = work / "pianist_notes.csv"
        if cache.exists():
            notes = pd.read_csv(cache)
        else:
            notes = transcribe.transcribe_piano(yp, sp)
            notes.to_csv(cache, index=False)
        # the sound track has a second or two of silence at each end: trim it
        _, (i0, i1) = librosa.effects.trim(yp, top_db=45)
        yp = yp[i0:i1]
        notes = notes[(notes["onset_s"] >= i0 / sp) & (notes["onset_s"] < i1 / sp)].copy()
        notes["onset_s"] -= i0 / sp
        notes["offset_s"] -= i0 / sp
        dur = len(yp) / sp
        y22 = librosa.resample(yp, orig_sr=sp, target_sr=22050)

        # ---- layout: a tall stack of the one recording on the left, a mixed column right
        c = Canvas()
        plt = c.plt
        inner_h = H - 2 * MARGIN
        wl = 1100
        xr = MARGIN + wl + GUT
        wr = W - MARGIN - xr
        hm, hc = 400, 230
        hn = inner_h - hm - hc - 2 * GUT
        ys = [MARGIN, MARGIN + hm + GUT, MARGIN + hm + hc + 2 * GUT]

        ax = c.panel(MARGIN, ys[0], wl, hm, "thumbnails mel")
        M = librosa.feature.melspectrogram(y=y22, sr=22050, n_mels=128, fmax=8000)
        db = librosa.power_to_db(M, ref=np.max)
        ax.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=db.max() - 80)

        ax = c.panel(MARGIN, ys[1], wl, hc, "music.chromagram")
        times, C = music.chromagram(yp, sp)
        ax.imshow(C, origin="lower", aspect="auto", cmap="magma")

        ax = c.panel(MARGIN, ys[2], wl, hn, "transcribe.transcribe_piano")
        segs = [[(r.onset_s, r.midi), (max(r.offset_s, r.onset_s + 0.08), r.midi)]
                for r in notes.itertuples()]
        lc = LineCollection(segs, cmap="magma", linewidths=2.8, capstyle="round")
        lc.set_array(notes["velocity"].to_numpy(float))
        lc.set_clim(0, 127)
        ax.add_collection(lc)
        ax.set_xlim(0, dur)
        ax.set_ylim(notes["midi"].min() - 3, notes["midi"].max() + 3)
        ax.set_facecolor("#05070d")

        # right column
        h_tg = 340
        box_h = 44
        hg = (inner_h - h_tg - box_h - 3 * GUT) // 2
        y_tg = MARGIN
        y_g1 = y_tg + h_tg + GUT
        y_g2 = y_g1 + hg + GUT
        wh = (wr - GUT) // 2
        x2 = xr + wh + GUT

        ax = c.panel(xr, y_tg, wr, h_tg, "figures.draw_tempogram")
        figures.draw_tempogram(ax, yp, sp)
        ax.set_axis_off()
        for t in list(ax.texts):
            t.remove()
        for ln in list(ax.lines):
            ln.remove()

        ax = c.panel(xr, y_g1, wh, hg, "thumbnails ssm")
        thumbnails._draw_main(ax, y22, 22050, "ssm")
        ax = c.panel(x2, y_g1, wh, hg, "thumbnails keyscape")
        thumbnails._draw_main(ax, y22, 22050, "keyscape")
        ax.set_facecolor(BG)

        for x_, name in ((xr, "spiral"), (x2, "tonnetz")):
            if name == "spiral":
                ax = c.fig.add_axes([x_ / W, 1 - (y_g2 + hg) / H, wh / W, hg / H],
                                    projection="polar", facecolor=PANEL)
                c.fig.text((x_ + 10) / W, 1 - (y_g2 + 8) / H, "thumbnails spiral",
                           color="#c9cfdd", fontsize=10, va="top", ha="left", zorder=10)
            else:
                ax = c.panel(x_, y_g2, wh, hg, "thumbnails tonnetz")
            thumbnails._draw_main(ax, y22, 22050, name)
            for t in list(ax.texts):
                t.remove()
            for pt in list(ax.patches):
                pt.remove()
            if name == "tonnetz":  # the tonnetz limits leave room for the removed circle
                P = ax.collections[0].get_offsets()
                m = 0.08 * float(np.ptp(P, axis=0).max())
                ax.set_xlim(P[:, 0].min() - m, P[:, 0].max() + m)
                ax.set_ylim(P[:, 1].min() - m, P[:, 1].max() + m)
            ax.set_axis_off()

        # install line, bottom right
        bx = c.fig.add_axes([xr / W, 1 - (H - MARGIN) / H, wr / W, box_h / H])
        bx.set_axis_off()
        bx.set_xlim(0, wr)
        bx.set_ylim(0, box_h)
        bx.add_patch(FancyBboxPatch((1, 1), wr - 2, box_h - 2,
                                    boxstyle="round,pad=0,rounding_size=8",
                                    fc="#1a2238", ec="#34406a", lw=1))
        bx.text(20, box_h / 2, "$", color=MUT, fontsize=16, va="center", ha="left")
        bx.text(44, box_h / 2, "pip install musiscape", color=INK, fontsize=16, va="center",
                ha="left", fontweight="bold")

        OUT.parent.mkdir(parents=True, exist_ok=True)
        c.fig.savefig(OUT, dpi=100, facecolor=BG)
        plt.close(c.fig)
    finally:
        if not args.work:
            shutil.rmtree(work, ignore_errors=True)

    from PIL import Image
    im = Image.open(OUT).convert("RGB")
    assert im.size == (W, H), im.size
    # 256 colours keep the file under 1 MB; the panels are smooth colour maps
    im.quantize(256, dither=Image.FLOYDSTEINBERG).save(OUT, optimize=True)
    print(OUT, im.size, f"{OUT.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
