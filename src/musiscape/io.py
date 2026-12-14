"""Collections, albums, tracks—the folder-shaped data model.

A *collection* is a folder tree of audio files. Every directory that
directly contains audio becomes an *album* (named by its path relative to
the root; files sitting in the root itself form the album ``"."``), and
every audio file a *track* named by its stem. Metadata tags are deliberately
not required—the folder structure people already keep their music in is
the ground truth here; the optional ``[tags]`` extra is reserved for
metadata enrichment.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}

#: Video containers, accepted only where a *recording* is asked for (the
#: concert tools). Collections stay audio-only: a folder of films is not an
#: album, and letting ``open_collection`` pick them up would change what
#: every existing verb sees.
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".mts", ".m2ts"}

#: Anything the concert tools will decode.
RECORDING_EXTS = AUDIO_EXTS | VIDEO_EXTS


@dataclass
class Track:
    """One audio file: its path and the album it belongs to."""
    path: Path
    album: str

    @property
    def title(self) -> str:
        """Track title, taken from the filename stem."""
        return self.path.stem


@dataclass
class Album:
    """One folder of tracks, named by its path relative to the root."""
    name: str
    tracks: list[Track] = field(default_factory=list)


@dataclass
class Collection:
    """A scanned folder tree: the root path and its albums."""
    root: Path
    albums: list[Album]

    @property
    def tracks(self) -> list[Track]:
        """Flat list of every track across all albums."""
        return [t for a in self.albums for t in a.tracks]

    @property
    def album_names(self) -> list[str]:
        """Album names in scan (sorted-path) order."""
        return [a.name for a in self.albums]


def open_collection(root: str | Path) -> Collection:
    """Scan a folder tree into a Collection (albums sorted, tracks sorted)."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    by_dir: dict[str, list[Track]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            album = str(p.parent.relative_to(root)) or "."
            by_dir.setdefault(album, []).append(Track(path=p, album=album))
    if not by_dir:
        raise FileNotFoundError(f"no audio files under {root}")
    albums = [Album(name=k, tracks=v) for k, v in sorted(by_dir.items())]
    return Collection(root=root, albums=albums)


#: Leading ``YYYYMMDD_HHMMSS`` or ``YYMMDD_HHMMSS`` in a filename, the
#: convention recorders use and the one ambiscape reads.
_STAMP = re.compile(r"(?<!\d)(\d{4}|\d{2})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})")


def recording_start_time(path: str | Path):
    """When a recording started, as a naive local ``datetime``, or ``None``.

    Read from the container's ``creation_time`` where there is one, else
    from a timestamp in the filename. Video containers store that tag in
    UTC, so it is converted to the local zone: what makes a session clock
    readable is the wall time of the room, not of Greenwich.

    Returns ``None`` rather than guessing when neither is present.
    """
    import datetime as _dt

    path = Path(path)
    m = _STAMP.search(path.name)
    if m:
        y, mo, d, hh, mi, ss = (int(g) for g in m.groups())
        y = y + 2000 if y < 100 else y
        try:
            return _dt.datetime(y, mo, d, hh, mi, ss)
        except ValueError:
            pass

    import shutil
    import subprocess
    if shutil.which("ffprobe") is None:
        return None
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
         "-of", "default=nw=1:nk=1", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    tag = proc.stdout.decode(errors="replace").strip()
    if not tag:
        return None
    try:
        when = _dt.datetime.fromisoformat(tag.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is not None:
        when = when.astimezone().replace(tzinfo=None)
    return when


def album_stem(album: str) -> str:
    """Filename stem for a per-album output file.

    Audio sitting in the collection root forms the album ``"."``. Naming a
    file after it directly gives ``..png``, which Path reads as a dotfile
    with no suffix and PIL refuses to save, or ``". medley.wav"``, which is
    hidden on every Unix desktop. Leading dots are therefore dropped.
    """
    stem = album.replace("/", "_").lstrip(".")
    return stem or "collection"


def list_recordings(root: str | Path, exclude=()) -> list[Path]:
    """Recordings under ``root``, in name order, which is playing order.

    Cameras number their files sequentially, so sorting by name puts a
    split concert back in the order it was played. A folder whose files
    are named otherwise needs the order fixed by renaming.

    ``exclude`` names folders to skip. The concert tools write audio into
    an output folder that normally sits inside the input folder, so without
    this a second run would read the first run's songs back as recordings.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"not a directory: {root}")
    skip = [Path(d).expanduser().resolve() for d in exclude]
    found = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in RECORDING_EXTS
                   and not any(p.is_relative_to(d) for d in skip))
    if not found:
        raise FileNotFoundError(f"no recordings under {root}")
    return found


def load(track: Track, sr: int = 22050, duration: float | None = None,
         long_s: float = 1200.0):
    """Load a track as mono float audio at ``sr``.

    Tracks up to ``long_s`` seconds go through librosa's decoders. Longer ones,
    such as a DJ mix, a concert or a lecture, are decoded by ffmpeg straight
    to mono at ``sr``: librosa decodes the whole file at its own rate and
    channel count before resampling, which for 56 minutes of audio peaks near
    2.5 GB, whereas ffmpeg streams and holds only the result. The two
    resamplers differ slightly, so a track is always read the same way;
    ``long_s=float("inf")`` keeps librosa for everything.
    """
    import librosa
    if duration is None and long_s != float("inf"):
        try:
            full = librosa.get_duration(path=str(track.path))
        except Exception:                                  # noqa: BLE001
            full = 0.0                                     # unknown: librosa decides
        if full > long_s:
            return _ffmpeg_mono(Path(track.path), sr), sr
    y, sr = librosa.load(str(track.path), sr=sr, mono=True, duration=duration)
    return y, sr


def _ffmpeg_mono(path: Path, sr: int, offset: float = 0.0,
                 duration: float | None = None):
    """Decode any file ffmpeg reads to mono float32 at ``sr``."""
    import shutil
    import subprocess

    import numpy as np

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"reading {path.name} this way needs ffmpeg on PATH (install ffmpeg)")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{offset:.6f}", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path.name}: "
                           f"{proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_recording(path: str | Path, sr: int = 22050, offset: float = 0.0,
                   duration: float | None = None):
    """Load any recording, audio file or video container, as mono float.

    Audio goes through librosa as everywhere else. Video is decoded by
    ffmpeg, which is not a package dependency: it is asked for only when a
    video file is actually handed over, and its absence is reported as a
    missing program rather than a decode failure.
    """
    path = Path(path)
    if path.suffix.lower() not in VIDEO_EXTS:
        import librosa
        return librosa.load(str(path), sr=sr, mono=True, offset=offset,
                            duration=duration)

    return _ffmpeg_mono(path, sr, offset, duration), sr


def load_stereo(track: Track, sr: int = 22050,
                duration: float | None = None):
    """Load a track as a (2, n) stereo pair; mono files are duplicated."""
    import librosa
    import numpy as np
    y, sr = librosa.load(str(track.path), sr=sr, mono=False,
                         duration=duration)
    if y.ndim == 1:
        y = np.stack([y, y])
    return y[:2], sr


def clip_mp3(path: str | Path, start_s: float, duration_s: float, bitrate_kbps: int = 128) -> bytes:
    """A span of any file ffmpeg reads, encoded as MP3 in memory: for listening, not analysis."""
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("a clip needs ffmpeg on PATH (install ffmpeg)")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start_s):.3f}", "-i", str(path),
           "-t", f"{duration_s:.3f}", "-vn", "-c:a", "libmp3lame", "-b:a", f"{int(bitrate_kbps)}k",
           "-f", "mp3", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg could not cut {Path(path).name}: "
                           f"{proc.stderr.decode(errors='replace').strip()[-200:]}")
    return proc.stdout
