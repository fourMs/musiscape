"""Per-track feature extraction—the interpretable descriptor set.

Every number here has a musicological reading: note density (plucked events
per second), brightness (spectral centroid), inharmonic texture (spectral
flatness), dynamic range, harmonic/percussive balance, estimated key
(Krumhansl–Schmuckler), pitch-class entropy, pulse clarity and tonal focus
(circular statistics via :mod:`micromotion.circular`), and a Schaeffer TARTYP
object profile. The set is deliberately small enough to explain; it does
not compete with embedding models on raw similarity.

``extract_collection`` caches to ``features.json`` in the output folder and
runs tracks in parallel; delete the file to force re-extraction. It can be
interrupted: every finished track is appended to ``features.partial.jsonl``
in the same folder at once, and a rerun skips the tracks found there, so a
stopped run, a killed process or a drive that drops off the bus costs only the
tracks in flight. ``features.json`` is written whole at the end, and the
partial file is then removed.

Two descriptors answer even when there is nothing to answer, and both must be
gated before use. This matters whenever the input is not a music
collection: field recordings, broadcast audio, anything where "music" was
decided by a detector rather than by a track listing.

``tempo_bpm`` (`estimate_tempo`) has no failure value: given an onset
envelope with no periodicity it returns whichever tempogram bin happens to be
strongest, folded into 80 to 160 BPM. White noise returns a different
plausible tempo for each noise sample. librosa's default estimator, with its
log-normal prior at 120 BPM, does worse: it returns the bin nearest 120, 123.05
BPM for white noise, and on 704 five-minute spans of domestic television audio
93 % of its answers were exactly 123.0. Read ``pulse_R``
first, against ``pulse_R_null`` beside it: the R that onsets of the same
number and strength at random times score, about 0.05 to 0.15 for a
four-minute track. Below ``2 * pulse_R_null`` there is no steady pulse for a
tempo to describe, and ``tempo_bpm`` may be reporting the prior rather than
the track. Use :func:`has_pulse`.

``key`` and ``key_conf`` degrade the same way. The Krumhansl--Schmuckler
correlation is taken against whatever chroma vector arrives, including a
near-uniform one. On the same material ``chroma_entropy`` sat at a median
3.541 against a maximum of log2(12) = 3.585, with 80 % of spans within 2 % of
that ceiling: no tonal centre exists, so the estimate falls to whichever tiny
bias survives, and it does so consistently: 78 % of spans came back minor and
one key took a quarter of them. Consistency is not confidence here. Read
``chroma_entropy`` first; near the ceiling the key is an artefact, and
splitting by ``key_conf`` will not reveal it, because the artefact is
confident.

The spectral and temporal descriptors are unaffected and stay usable on such
material: onset rate, centroid, flatness, zero-crossing rate, percussive ratio
and dynamic range all varied normally on the same spans.

Both gates are whole-track averages, which is a second way to be wrong. They
catch a descriptor answering about noise, but they do not distinguish that
from a descriptor answering about four minutes of real music at too long a
timescale. On live material the second case is the common one: a band
drifting a few BPM collapses ``pulse_R`` while playing a steady beat, and a
full band in a reverberant room flattens mean chroma far past a threshold
calibrated on solo instrumental recordings.

:mod:`musiscape.stability` measures the same two quantities per window and
reports how far the windows agree, which separates the cases. Its results
travel beside the gated numbers here: ``key_agreement`` and ``key_windowed``
beside ``key``, ``tempo_agreement`` and ``tempo_windowed_bpm`` beside
``tempo_bpm``. They answer whether an estimate holds still across the track.
Nothing answers whether a track has a pulse at all; see that module.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from .io import Collection, Track, load

KEYS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl & Kessler (1982) key profiles, from listeners' probe-tone ratings
_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
#: Key profiles by name, (major, minor), C first. "krumhansl" is Krumhansl & Kessler (1982),
#: from listeners' ratings; "temperley" is Temperley (2007, Music and Probability), from how often
#: each pitch class occurs in the Kostka–Payne corpus of tonal excerpts.
KEY_PROFILES = {
    "krumhansl": (_MAJ, _MIN),
    "temperley": (np.array([0.748, 0.060, 0.488, 0.082, 0.670, 0.460,
                            0.096, 0.715, 0.104, 0.366, 0.057, 0.400]),
                  np.array([0.712, 0.084, 0.474, 0.618, 0.049, 0.460,
                            0.105, 0.747, 0.404, 0.067, 0.133, 0.330])),
}
#: The profile used where none is named: Temperley's, which on keys named in the titles of
#: classical recordings was right more often than Krumhansl's (Methodology and Caveats, wiki).
KEY_PROFILE = "temperley"

#: features used for landscapes/similarity/clustering, in this order
FEATURES = ["onset_rate", "centroid_hz", "flatness", "zcr", "flux",
            "perc_ratio", "dyn_range_db", "chroma_entropy", "duration_s",
            "pulse_R"]
#: log1p-compress these before standardising (right-skewed)
LOG_FEATURES = {"onset_rate", "centroid_hz", "flatness", "zcr", "duration_s"}


def feats_2hz(y, sr):
    """Chroma, MFCC and RMS aggregated to 2 Hz frames.

    Shared by the visual cards and the sonic thumbnails. It lives here
    rather than in :mod:`thumbnails` so that :mod:`sonic`, which has no
    visual output, need not import the plotting stack to use it.
    """
    import librosa
    hop = 512
    C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    M = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)[1:]
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    step = max(1, int(0.5 * sr / hop))
    n = max(1, C.shape[1] // step)
    agg = lambda X: np.stack([X[:, i * step:(i + 1) * step].mean(1)
                              for i in range(n)], 1)
    return agg(C), agg(M), np.array([rms[i * step:(i + 1) * step].mean()
                                     for i in range(n)])


#: Octave into which `estimate_tempo` folds its estimate, BPM.
TEMPO_FOLD = (80.0, 160.0)


def estimate_tempo(onset_envelope, sr: int, hop_length: int = 512,
                   fold: tuple[float, float] | None = TEMPO_FOLD) -> float:
    """The tempo of an onset envelope: librosa's tempogram with a flat prior, folded by octaves.

    librosa's default weighs candidate tempi by a log-normal prior centred at 120 BPM, which pulls
    estimates towards 120 from both sides, often at ratios that are not octaves: on the public
    Ballroom set it moved waltzes at 87 BPM to about 123 (3:2), and on GiantSteps Tempo drum and
    bass at 174 BPM to about 117 (2:3). Octave-tolerant scoring does not count those errors. A
    flat prior over 30 to 300 BPM avoids them but often takes double the beat; halving or doubling
    its estimate into ``fold`` keeps the gain and moves the estimate only by octaves. On the two
    sets the errors wrong even with octaves and thirds allowed fell from 30% to 14% and from 52% to
    18%, and the estimates within 4% rose from 53% to 59% and from 45% to 59%.

    Args:
        onset_envelope: onset strength per frame, as from `librosa.onset.onset_strength`.
        sr: sample rate of the audio behind the envelope.
        hop_length: hop of the envelope in samples.
        fold: ``(low, high)`` BPM, one octave (``high == 2 * low``); music outside it is
            reported at half or double its tempo, as drum and bass at 174 BPM comes out at 87.
            ``None`` returns the flat estimate unfolded.

    Returns:
        The tempo in BPM. Like any tempogram estimate it answers even when there is no pulse;
        read `has_pulse` first.
    """
    import librosa
    import scipy.stats
    try:
        from librosa.feature.rhythm import tempo as _tempo
    except ImportError:                                  # librosa < 0.10
        _tempo = librosa.beat.tempo
    if fold is not None and abs(fold[1] - 2 * fold[0]) > 1e-9:
        raise ValueError("fold must span one octave: (low, 2 * low)")
    t = float(_tempo(onset_envelope=np.asarray(onset_envelope, float), sr=sr,
                     hop_length=hop_length, prior=scipy.stats.uniform(30, 270))[0])
    if fold is not None and t > 0:
        while t >= fold[1]:
            t /= 2
        while t < fold[0]:
            t *= 2
    return t


def has_pulse(feat: dict, factor: float = 2.0) -> bool:
    """Whether a track's onsets lock to a steady grid: ``pulse_R`` at least
    ``factor`` times ``pulse_R_null``. Features without a null (extracted
    before it existed) fall back to ``pulse_R >= 0.1``."""
    null = feat.get("pulse_R_null")
    if null is None:
        return feat.get("pulse_R", 0.0) >= 0.1
    return feat.get("pulse_R", 0.0) >= factor * null


def estimate_key(chroma_mean: np.ndarray, profile: str | None = None) -> tuple[str, float]:
    """Krumhansl–Schmuckler key estimate: the rotated key profile that correlates best with a
    12-bin chroma (C first).

    Args:
        chroma_mean: twelve values, C first.
        profile: a name in :data:`KEY_PROFILES`; ``None`` uses :data:`KEY_PROFILE`. On the
            mean chroma of about 800 classical recordings whose title names their key,
            "temperley" gave the title's key more often than "krumhansl" (56% against 42%),
            which is why it is the default.

    Returns:
        ``(name, r)`` such as ``("A minor", 0.71)``; ``r`` is the best correlation. A flat chroma
        gives ``("C major", 0.0)``.
    """
    maj, mnr = KEY_PROFILES[profile or KEY_PROFILE]
    v = np.asarray(chroma_mean, dtype=float)
    if v.std() < 1e-9:
        return "C major", 0.0
    best, best_r = "C major", -2.0
    for i in range(12):
        for prof, mode in ((maj, "major"), (mnr, "minor")):
            r = float(np.corrcoef(np.roll(prof, i), v)[0, 1])
            if r > best_r:
                best_r, best = r, f"{KEYS[i]} {mode}"
    return best, best_r


def _crest(y: np.ndarray) -> tuple[float, float]:
    """Peak-to-RMS ratio (dB) and RMS level (dBFS) over the non-silent samples.

    These are the micro dynamics that peak limiting flattens: across rock
    and pop released 1980 to 2008 in one CD collection, peak-to-RMS fell
    from a median 18.7 dB in the 1980s to 14.1 dB in 1997 to 2002, and RMS
    level rose 6.5 dB, where ``dyn_range_db`` (the spread of frame levels,
    the macro dynamics of quiet and loud sections) did not move. Measured on
    the mono, resampled signal the features use, so the peak is lower than a
    true peak of the original; compare tracks with each other, not with
    mastering targets.
    """
    a = np.abs(np.asarray(y, float))
    a = a[a > 1e-4]
    if len(a) == 0:
        return 0.0, -120.0
    rms = float(np.sqrt(np.mean(a ** 2)))
    return 20 * np.log10(float(a.max()) / rms), 20 * np.log10(rms)


def hpss_blocked(y: np.ndarray, sr: int, block_s: float = 300.0,
                 pad_s: float = 5.0, **hpss_kw) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic and percussive signals, computed in blocks of ``block_s`` seconds.

    ``librosa.effects.hpss`` holds several full-length spectrograms at once:
    56 minutes of audio at 22050 Hz peaks near 10 GB. Each block here is split
    with ``pad_s`` seconds of signal on either side, which is discarded, so the
    median filters see the same neighbourhood as in a whole-signal split; a
    signal no longer than one block gives exactly librosa's result. Block and
    padding are whole multiples of the hop, so each block's frames fall on the
    same grid as the whole signal's and the blocks differ from a whole-signal
    split only near the seams. Memory is
    bounded by the block, not the recording. ``hpss_kw`` (``margin``,
    ``kernel_size``) go to librosa unchanged.
    """
    import librosa
    hop = hpss_kw.get("hop_length", 512)            # librosa's default for n_fft=2048
    B = max(1, int(block_s * sr) // hop) * hop      # whole frames, so every block
    P = (int(pad_s * sr) // hop) * hop              # analyses the whole signal's frames
    n = len(y)
    if n <= B:
        return librosa.effects.hpss(y, **hpss_kw)
    h, p = np.empty_like(y), np.empty_like(y)
    for s in range(0, n, B):
        e = min(n, s + B)
        a, b = max(0, s - P), min(n, e + P)
        bh, bp = librosa.effects.hpss(y[a:b], **hpss_kw)
        h[s:e], p[s:e] = bh[s - a:e - a], bp[s - a:e - a]
    return h, p


def extract_track(y: np.ndarray, sr: int, block_s: float = 300.0) -> dict:
    """All per-track descriptors from decoded audio.

    A recording longer than ``block_s`` seconds is analysed in blocks of that length
    (:mod:`musiscape.blocked`), with memory bounded by the block rather than the recording:
    the frame features, the onset strengths and the tuning are librosa's whole-signal values,
    and the chroma matches to rounding. A shorter recording goes through librosa whole.
    """
    import librosa
    from . import music as amusic

    if len(y) > int(block_s * sr):
        return _extract_long(y, sr, block_s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dur = len(y) / sr
        yt, _ = librosa.effects.trim(y, top_db=40)

        S = np.abs(librosa.stft(yt, n_fft=2048, hop_length=512))
        rms = librosa.feature.rms(S=S)[0]
        centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        flatness = librosa.feature.spectral_flatness(S=S)[0]
        zcr = librosa.feature.zero_crossing_rate(yt, hop_length=512)[0]
        flux = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S), sr=sr)
        peaks = librosa.onset.onset_detect(onset_envelope=flux, sr=sr,
                                           units="frames")
        onsets = peaks[flux[peaks] >= amusic.ONSET_FLOOR]

        yh, yp = hpss_blocked(yt, sr)
        he, pe = float(np.sum(yh ** 2)), float(np.sum(yp ** 2))

        chromagram = librosa.feature.chroma_cqt(y=yh, sr=sr)
        chroma = chromagram.mean(axis=1)
        cm = chroma / (chroma.sum() + 1e-12)
        key, key_conf = estimate_key(chroma)

        db = librosa.amplitude_to_db(rms + 1e-12)
        crest_db, rms_dbfs = _crest(yt)
        tempo_bpm = estimate_tempo(flux, sr)
        pulse = amusic.pulse_clarity(yt, sr)
        fifths = amusic.fifths_center(chroma)
        tartyp = amusic.tartyp_profile(yt, sr)

        # The shorter-timescale cross-check for the two gated descriptors.
        # Both reuse arrays computed above, so this costs almost nothing.
        from . import stability as astab
        ks = astab.key_stability(chromagram, sr)
        ts = astab.tempo_stability(flux, sr)

    return _descriptors(dur, yt, sr, onsets, centroid, flatness, zcr, flux, pe, he, crest_db,
                        rms_dbfs, db, cm, key, key_conf, chroma, pulse, tempo_bpm, ks, ts, fifths,
                        tartyp)


def _descriptors(dur, yt, sr, onsets, centroid, flatness, zcr, flux, pe, he, crest_db, rms_dbfs,
                 db, cm, key, key_conf, chroma, pulse, tempo_bpm, ks, ts, fifths, tartyp):
    return {
        "duration_s": round(dur, 1),
        "onset_rate": round(len(onsets) / max(len(yt) / sr, 1e-9), 3),
        "centroid_hz": round(float(centroid.mean()), 1),
        "flatness": round(float(flatness.mean()), 5),
        "zcr": round(float(zcr.mean()), 5),
        "flux": round(float(flux.mean()), 3),
        "perc_ratio": round(pe / (he + pe + 1e-12), 4),
        "crest_db": round(crest_db, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "dyn_range_db": round(float(np.percentile(db, 95)
                                    - np.percentile(db, 10)), 2),
        "chroma_entropy": round(float(-np.sum(cm * np.log2(cm + 1e-12))), 3),
        "key": key, "key_conf": round(key_conf, 3),
        "chroma": [round(float(c), 4) for c in chroma],
        "pulse_R": pulse.get("R", 0.0),
        "pulse_R_null": pulse.get("R_null"),
        "pulse_bpm": pulse.get("period_bpm"),
        "tempo_bpm": round(tempo_bpm, 1),
        "key_windowed": ks["key"],
        "key_agreement": ks["agreement"],
        "key_windows": ks["n_windows"],
        "tempo_windowed_bpm": ts["tempo_bpm"],
        "tempo_agreement": ts["agreement"],
        "fifths_center": fifths["center_note"],
        "fifths_steps": fifths["center_fifths"],
        "fifths_R": fifths["R"],
        "tartyp": tartyp["dist"],
    }


def _extract_long(y: np.ndarray, sr: int, block_s: float) -> dict:
    """`extract_track` for a recording longer than one block: the same steps, in blocks."""
    import librosa
    from . import blocked
    from . import music as amusic
    from . import stability as astab

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dur = len(y) / sr
        a, b = blocked.trim_bounds(y, sr, top_db=40, block_s=block_s)
        yt = y[a:b]
        fr = blocked.frame_features(yt, sr, block_s=block_s)
        rms, centroid, flatness, zcr, flux = (fr[k] for k in
                                              ("rms", "centroid", "flatness", "zcr", "flux"))
        peaks = librosa.onset.onset_detect(onset_envelope=flux, sr=sr, units="frames")
        onsets = peaks[flux[peaks] >= amusic.ONSET_FLOOR]

        yh, yp = hpss_blocked(yt, sr, block_s=block_s)
        he = sum(float(np.sum(yh[s:s + (1 << 22)].astype(np.float64) ** 2))
                 for s in range(0, len(yh), 1 << 22))
        pe = sum(float(np.sum(yp[s:s + (1 << 22)].astype(np.float64) ** 2))
                 for s in range(0, len(yp), 1 << 22))
        del yp
        chromagram, _ = blocked.chroma(yh, sr, block_s=block_s)
        del yh
        chroma = chromagram.mean(axis=1)
        cm = chroma / (chroma.sum() + 1e-12)
        key, key_conf = estimate_key(chroma)

        db = librosa.amplitude_to_db(rms + 1e-12)
        crest_db, rms_dbfs = blocked.crest(yt)
        tempo_bpm = estimate_tempo(flux, sr)
        pulse = amusic.pulse_clarity(None, sr, env=fr["mel_env"])
        fifths = amusic.fifths_center(chroma)
        tartyp = amusic.tartyp_profile(None, sr, frames=fr)
        ks = astab.key_stability(chromagram, sr)
        ts = astab.tempo_stability(flux, sr)

    return _descriptors(dur, yt, sr, onsets, centroid, flatness, zcr, flux, pe, he, crest_db,
                        rms_dbfs, db, cm, key, key_conf, chroma, pulse, tempo_bpm, ks, ts, fifths,
                        tartyp)


def _work(job: tuple) -> dict | None:
    path, album, sr, duration = job[:4]
    capped = job[4] if len(job) > 4 else False
    try:
        t = Track(path=Path(path), album=album)
        y, sr = load(t, sr=sr, duration=duration)
        feat = extract_track(y, sr)
        feat.update({"album": album, "track": t.title})
        if capped:
            feat["analysis_capped_s"] = duration
        print(f"[{album}] {t.title}"
              + (f" (capped to {duration:.0f}s)" if capped else ""), flush=True)
        return feat
    except Exception as e:                                # noqa: BLE001
        print(f"ERROR [{album}] {path}: {e}", flush=True)
        return None


def _run_pool(indexed_jobs: list, workers: int, fn=_work, on_result=None) -> dict:
    """Run jobs in a process pool; return ``{index: result}`` for those done.

    A worker killed by the operating system does not raise an exception in
    the worker, because the process is gone, so the executor breaks and
    every future still pending dies with it. Returning what completed lets the
    caller retry the rest instead of losing the whole collection, which is
    what ``ProcessPoolExecutor.map`` does when it re-raises on the first
    broken future.

    The case seen in practice is an out-of-memory kill on a very long
    track: analysing three quarters of an hour of audio costs several
    gigabytes in one worker, and the kernel takes the process.

    ``on_result(index, result)`` is called as each job finishes, so the
    caller can save it at once; when it returns False the pool stops and the
    jobs not yet started are cancelled.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    done: dict = {}
    try:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fn, j): i for i, j in indexed_jobs}
            for f in as_completed(futs):
                try:
                    r = f.result()
                except BrokenProcessPool:
                    continue          # its worker died; the caller retries
                except Exception as e:                    # noqa: BLE001
                    print(f"ERROR job {futs[f]}: {e}", flush=True)
                    continue
                if r:
                    done[futs[f]] = r
                    if on_result is not None and on_result(futs[f], r) is False:
                        ex.shutdown(wait=False, cancel_futures=True)
                        break
    except BrokenProcessPool:
        pass                          # shutdown of a broken pool
    return done


def _run_isolated(job: tuple, fn=_work) -> dict | None:
    """Run one job in its own pool, so a second kill costs only this job."""
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    try:
        with ProcessPoolExecutor(max_workers=1) as ex:
            return ex.submit(fn, job).result()
    except BrokenProcessPool:
        print(f"ERROR [{job[1]}] {job[0]}: worker killed again, skipping "
              f"(most likely out of memory)", flush=True)
        return None
    except Exception as e:                                # noqa: BLE001
        print(f"ERROR [{job[1]}] {job[0]}: {e}", flush=True)
        return None


def _job_key(job: tuple) -> str:
    """A track's key in the checkpoint: path, size and modification time, and
    the analysis settings, so a changed file or setting is extracted again."""
    path, _album, sr, duration = job[:4]
    st = Path(path).stat()
    return f"{path}|{st.st_size}|{st.st_mtime_ns}|{sr}|{duration}"


def extract_collection(coll: Collection, out_dir: str | Path,
                       sr: int = 22050, duration: float | None = None,
                       workers: int = 4, force: bool = False,
                       retry_cap_s: float | None = 600.0) -> Path:
    """Extract every track (parallel, cached, resumable) → ``<out_dir>/features.json``.

    Each finished track is appended to ``<out_dir>/features.partial.jsonl``
    and flushed to disk at once. A rerun after an interruption (Ctrl-C, a
    killed process, a reboot, a drive that dropped off) reads that file and
    extracts only the tracks not in it; a track whose file changed since is
    extracted again. The run stops by itself, keeping what it has, when the
    collection's root folder disappears. When every track is done,
    ``features.json`` is written in one step and the partial file removed.

    Tracks whose worker dies without raising, an out-of-memory kill on a
    very long track being the case seen in practice, are retried one at a
    time in their own process, with the analysis window capped to
    ``retry_cap_s`` seconds so the retry fits in memory. A capped result
    records ``analysis_capped_s`` so the shortened window is visible in the
    output rather than implied by a duration. Pass ``retry_cap_s=None`` to
    retry at full length, which will usually be killed again.

    Nothing is capped on the first attempt, so ordinary collections are
    extracted exactly as before. ``force=True`` discards both the finished
    file and the partial one.
    """
    import os

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "features.json"
    partial = out_dir / "features.partial.jsonl"
    if force:
        out.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
    if out.exists():
        return out
    jobs = [(str(t.path), t.album, sr, duration) for t in coll.tracks]
    keys = [_job_key(j) for j in jobs]

    results: dict = {}
    if partial.exists():
        saved = {}
        for line in partial.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue                      # a line cut short by the interruption
            saved[row["key"]] = row["result"]
        results = {i: saved[k] for i, k in enumerate(keys) if k in saved}
        if results:
            print(f"resuming: {len(results)} of {len(jobs)} tracks already extracted",
                  flush=True)

    root = Path(coll.root)
    stopped = False
    with open(partial, "a") as fh:
        def save(i, r):
            nonlocal stopped
            fh.write(json.dumps({"key": keys[i], "result": r}) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            if not root.exists():
                stopped = True
                return False
            return True

        todo = [(i, j) for i, j in enumerate(jobs) if i not in results]
        if workers > 1:
            results.update(_run_pool(todo, workers, on_result=save))
        else:
            for i, j in todo:
                if (r := _work(j)):
                    results[i] = r
                    if save(i, r) is False:
                        break

        missing = [(i, j) for i, j in enumerate(jobs) if i not in results]
        if missing and workers > 1 and not stopped and root.exists():
            print(f"{len(missing)} track(s) did not complete; retrying "
                  f"individually" + (f", capped to {retry_cap_s:.0f}s"
                                     if retry_cap_s else ""), flush=True)
            for i, j in missing:
                cap = retry_cap_s
                if cap is not None and j[3] is not None:
                    cap = min(j[3], cap)
                job = (j[0], j[1], j[2], cap, cap is not None)
                if r := _run_isolated(job):
                    results[i] = r
                    save(i, r)

    if stopped or not root.exists():
        raise RuntimeError(f"{root} is gone; {len(results)} of {len(jobs)} tracks are "
                           f"saved in {partial}, and a rerun continues from there")
    res = [results[i] for i in sorted(results)]
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out)
    partial.unlink(missing_ok=True)
    return out


def load_features(path: str | Path) -> list[dict]:
    """Read a ``features.json`` produced by :func:`extract_collection`."""
    return json.loads(Path(path).read_text())
