"""Tempogram, chromagram, and the circular views built on them.

The MIR-standard time-resolved views: the tempogram (onset autocorrelation
over time, in BPM) and the chromagram (12-bin pitch-class energy over time).
:mod:`musiscape.figures` draws both with labelled axes.

Three views use circular statistics, which come from
:mod:`micromotion.circular`:

- :func:`pulse_clarity`, the metric lock of the onsets, useful where a plain
  BPM estimate fails on rubato material;
- :func:`fifths_center`, the tonal centre and focus of a chroma vector on the
  circle of fifths;
- :func:`tonal_center_spread`, how tightly a set of recordings clusters in
  key space, a between-recording statistic with no linear equivalent.

:func:`tartyp_profile` classifies onset-bounded sound objects on a simplified
Schaeffer typology grid; see the Schaeffer guide for what the classes mean.

Audio is resampled to 22.05 kHz. Long recordings are fine: a 25 minute file
takes on the order of a minute.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _require_librosa():
    try:
        import librosa
        return librosa
    except ImportError as e:
        raise ImportError(
            "librosa is required: pip install musiscape") from e


def tempogram(y, sr, hop=512, win_s=8.0):
    """Autocorrelation tempogram of the onset-strength envelope.

    Returns (times, bpm_axis, T, tempo_bpm): the tempogram plus librosa's
    global tempo estimate (which resolves the octave ambiguity a raw
    tempogram argmax suffers from).
    """
    librosa = _require_librosa()
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    win = int(win_s * sr / hop)
    T = librosa.feature.tempogram(onset_envelope=onset, sr=sr,
                                  hop_length=hop, win_length=win)
    times = librosa.frames_to_time(np.arange(T.shape[1]), sr=sr,
                                   hop_length=hop)
    bpm = librosa.tempo_frequencies(T.shape[0], sr=sr, hop_length=hop)
    try:
        from librosa.feature.rhythm import tempo as _tempo
    except ImportError:                      # librosa < 0.10
        _tempo = librosa.beat.tempo
    t_est = float(_tempo(onset_envelope=onset, sr=sr, hop_length=hop)[0])
    return times, bpm, T, t_est


def chromagram(y, sr, hop=512):
    """STFT chromagram (12 pitch classes over time)."""
    librosa = _require_librosa()
    C = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
    times = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr,
                                   hop_length=hop)
    return times, C


# --------------------------------------------------------------------------
# Circular-statistics views and the object-level Schaeffer profile.
# The TARTYP thresholds below are calibrated on a tonal instrumental corpus
# (a five-album solo-harp catalogue, 57 tracks), and should be treated as
# indicative on other material.

FIFTHS_ANGLE = 2 * np.pi * (7 * np.arange(12) % 12) / 12

# Onset-strength floor (dB-difference units): real attacks measure O(1-10),
# peak-picked numerical noise on steady signals O(0.01).
ONSET_FLOOR = 0.5

#: Note names, indexed by pitch class.
NOTE = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def dominant_period(onset_env, sr, hop=512, bpm_range=(40.0, 200.0)):
    """Dominant beat period (s) from the onset-envelope autocorrelation."""
    librosa = _require_librosa()
    ac = librosa.autocorrelate(onset_env, max_size=int(4 * sr / hop))
    lo = max(1, int(60.0 / bpm_range[1] * sr / hop))
    hi = min(len(ac), int(60.0 / bpm_range[0] * sr / hop))
    lag = lo + int(np.argmax(ac[lo:hi]))
    return lag * hop / sr


#: Period candidates as fractions of the autocorrelation period, in order of
#: preference: the period itself, then its double, half, third and quarter.
#: A subdivision replaces an earlier candidate only when its R is higher by
#: more than ``_SWITCH``, since a steady beat folded at a quarter of its
#: period also scores 1.
PULSE_RATIOS = (1.0, 2.0, 0.5, 1 / 3, 0.25)
_SWITCH = 0.02


def _fold(t, w, p0, sr, hop, bpm_range, refine, ratios=PULSE_RATIOS):
    """Largest weighted resultant of onset phases over the period candidates.

    Tries ``p0`` and its metrical relatives (``PULSE_RATIOS``), keeps the
    best, and with ``refine`` searches within half an autocorrelation frame
    of it, the precision the integer lag leaves. Subdivisions down to a
    quarter of the beat are tried because folding at the beat lets onsets
    between beats cancel the resultant: eighths fall opposite the beat.
    """
    from micromotion.circular import circ_mean
    lo, hi = 60.0 / bpm_range[1], 60.0 / bpm_range[0]
    period, R, scale = p0, -1.0, 1.0
    for k in ratios:
        p = p0 * k
        if not lo / 4 <= p <= hi:
            continue
        r = circ_mean(2 * np.pi * (t / p % 1.0), weights=w)["R"]
        if R < 0 or r > R + _SWITCH:
            period, R, scale = p, r, k
    if refine:
        span = max(float(t[-1] - t[0]), period)
        half = 0.6 * hop / sr * scale              # the lag is whole frames
        step = max(period * period / (8 * span), period * 1e-5)
        grid = np.arange(period - half, period + half + step, step)
        grid = grid[(grid >= lo / 4) & (grid <= hi)]
        if len(grid):
            # The grid grows with the span and is scored against every onset, so an hour-long
            # recording would need gigabytes at once; rows in chunks give the same Rs.
            rows = max(1, int(2e6 // max(1, len(t))))
            Rs = np.concatenate([
                np.abs((w[None, :] * np.exp(1j * 2 * np.pi * (t[None, :] / g[:, None] % 1.0)))
                       .sum(axis=1)) / (w.sum() + 1e-12)
                for g in (grid[i:i + rows] for i in range(0, len(grid), rows))])
            i = int(np.argmax(Rs))
            if Rs[i] > R:
                period, R = float(grid[i]), float(Rs[i])
    return period, float(R)


def pulse_clarity(y, sr, hop=512, bpm_range=(40.0, 200.0), refine: bool = True,
                  n_null: int = 8, seed: int = 0, env=None) -> dict:
    """Metric lock of the onsets: circular concentration of onset phases.

    Onsets are folded at the dominant period and their strength-weighted
    resultant length R taken as the score — 0 is free rubato, 1 metronomic.
    Works where a beat tracker's BPM is meaningless (rubato, drones); the
    single global period means slow tempo drift also reads as low R, so
    treat R as "lock to one steady grid", not "has any pulse at all".

    The autocorrelation lag is a whole number of frames, so the period it
    gives is off by up to half a frame: a median 0.9 % on click tracks,
    more at fast tempi. Folded over a four-minute track that error turns the
    phase round and cancels R even for a metronome (0.31 at 120 BPM). With
    ``refine`` (default) the period is searched within half a frame of the
    lag for the largest R. The period is chosen among the lag, its double
    and its half, third and quarter (``PULSE_RATIOS``), so ``period_bpm`` is
    often the tatum rather than the felt beat.

    Any search for the best period also raises R where there is no pulse.
    ``R_null`` measures how much: the median R the same procedure gives on
    ``n_null`` surrogates with the same number of onsets, the same
    strengths and the same span, placed at random times. (Shuffling the
    inter-onset intervals would not do: a steady beat has equal intervals,
    and shuffling them rebuilds the beat.) Read R against R_null: a steady
    beat scores several times its null (``R >= 2 * R_null`` is the working
    threshold), and R near it is what unpulsed onsets of that density score.

    ``env`` is the mel onset strength of ``y`` at ``hop``, when it has been
    computed already (as :func:`musiscape.blocked.frame_features` does for a
    long recording); ``y`` is then not read.
    """
    from micromotion.circular import rayleigh_from_R
    librosa = _require_librosa()
    if env is None:
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    p0 = dominant_period(env, sr, hop, bpm_range)
    fr = librosa.onset.onset_detect(onset_envelope=env, sr=sr,
                                    hop_length=hop, units="frames")
    fr = fr[env[fr] >= ONSET_FLOOR]
    t = librosa.frames_to_time(fr, sr=sr, hop_length=hop)
    if len(t) < 8:
        return {"R": 0.0, "R_null": None, "period_s": round(p0, 4),
                "period_bpm": round(60.0 / p0, 1), "n_onsets": int(len(t))}
    w = np.interp(t, librosa.times_like(env, sr=sr, hop_length=hop), env)
    period, R = _fold(t, w, p0, sr, hop, bpm_range, refine)
    null = []
    if n_null:
        rng = np.random.default_rng(seed)
        for _ in range(n_null):
            ts = np.sort(rng.uniform(t[0], t[-1], len(t)))
            null.append(_fold(ts, rng.permutation(w), p0, sr, hop, bpm_range, refine)[1])
    return {"R": round(R, 4),
            "R_null": round(float(np.median(null)), 4) if null else None,
            "period_s": round(period, 4),
            "period_bpm": round(60.0 / period, 1),
            "rayleigh_p": rayleigh_from_R(R, len(t)), "n_onsets": int(len(t))}


def fifths_center(chroma) -> dict:
    """Tonal centre and focus of a chroma vector on the circle of fifths.

    The 12 pitch classes are placed a fifth apart around the circle and the
    chroma-weighted resultant taken: the mean angle is the tonal centre
    (returned as the nearest note name and as an angle in fifths steps),
    R the tonal focus — diatonic material concentrates on one arc, chromatic
    or inharmonic material smears. Where the full 12-bin shape is wanted,
    use the chroma vector itself.
    """
    from micromotion.circular import circ_mean
    w = np.asarray(chroma, float)
    _c = circ_mean(FIFTHS_ANGLE, weights=w)
    mu, R = _c["mean"], _c["R"]
    k = (mu / (2 * np.pi) * 12) % 12                 # steps along the fifths circle
    note = NOTE[int(7 * int(round(k)) % 12)]
    return {"center_note": note, "center_fifths": round(float(k), 3),
            "R": round(R, 4)}


def tonal_center_spread(chromas) -> dict:
    """Concentration of many recordings' tonal centres on the fifths circle.

    Feed one mean-chroma vector per recording; returns the resultant length
    R of their centres — near 1 when a corpus stays in neighbouring keys
    (a suite), near 0 when it wanders the whole circle. Key centres have no
    meaningful linear mean, so this is inherently a circular statistic.
    """
    from micromotion.circular import circ_mean, circular_sd
    angles = []
    for c in chromas:
        w = np.asarray(c, float)
        mu = circ_mean(FIFTHS_ANGLE, weights=w)["mean"]
        angles.append(mu)
    R = circ_mean(np.asarray(angles))["R"]
    return {"R": round(R, 4),
            "circ_sd_fifths": round(circular_sd(R) / (2 * np.pi) * 12, 3),
            "n": len(angles)}


# TARTYP proxy thresholds (median object spectral flatness; std of log2
# centroid in octaves; share of 4–20 Hz envelope-modulation energy)
TARTYP_TONIC = 0.004
TARTYP_COMPLEX = 0.02
TARTYP_DRIFT = 0.35
TARTYP_ITER = 0.45
TARTYP_IMPULSE_S = 0.3


def tartyp_profile(y, sr, hop=512, frames: dict | None = None) -> dict:
    """Duration-weighted Schaeffer typology profile of onset-bounded objects.

    Each inter-onset segment is one sound object, classified on a simplified
    TARTYP grid: mass N (tonic) / Y (variable) / X (complex) from spectral
    flatness and centroid drift, facture held / impulse (``'``) / iteration
    (``''``) from duration and 4–20 Hz envelope modulation. Returns the
    share of sounding time per type plus the object count.

    These are signal proxies for aural categories, a complement to reduced
    listening rather than a substitute. Mass reads roughly as N for tonic,
    Y for tonic-complex and X for complex or noisy objects.

    ``frames`` holds ``flatness``, ``centroid``, ``flux`` and ``fine`` when they
    have been computed already at ``hop`` 512 (as
    :func:`musiscape.blocked.frame_features` does for a long recording); ``y``
    is then not read.
    """
    librosa = _require_librosa()
    fine_hop = hop // 8
    if frames is None:
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
        flat = librosa.feature.spectral_flatness(S=S)[0]
        cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        fine = librosa.feature.rms(y=y, frame_length=fine_hop * 4,
                                   hop_length=fine_hop)[0]
        onset_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S), sr=sr)
        n_frames = S.shape[1]
    else:
        flat, cent = frames["flatness"], frames["centroid"]
        fine, onset_env = frames["fine"], frames["flux"]
        n_frames = len(flat)
    fine_rate = sr / fine_hop
    frame_t = hop / sr

    peaks = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr,
                                       hop_length=hop, units="frames")
    peaks = peaks[onset_env[peaks] >= ONSET_FLOOR]
    onsets = (librosa.onset.onset_backtrack(peaks, onset_env)
              if len(peaks) else peaks)
    bounds = np.unique(np.concatenate([[0], onsets, [n_frames]]))

    def _iter_ratio(a, b):
        seg = fine[int(a * hop / fine_hop):int(b * hop / fine_hop)]
        seg = seg - seg.mean()
        if len(seg) < 16 or not np.any(seg):
            return 0.0
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        fq = np.fft.rfftfreq(len(seg), 1 / fine_rate)
        tot = spec[fq > 0.2].sum()
        return float(spec[(fq >= 4) & (fq < 20)].sum() / tot) if tot else 0.0

    type_time, n_objects = {}, 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        dur = (b - a) * frame_t
        if dur < 0.05:
            continue
        n_objects += 1
        fmed = float(np.median(flat[a:b]))
        drift = float(np.std(np.log2(cent[a:b] + 1e-6)))
        if dur < TARTYP_IMPULSE_S:
            suffix = "'"
        elif _iter_ratio(a, b) > TARTYP_ITER:
            suffix = "''"
        else:
            suffix = ""
        if fmed >= TARTYP_COMPLEX:
            mass = "X"
        elif fmed >= TARTYP_TONIC or drift > TARTYP_DRIFT:
            mass = "Y"
        else:
            mass = "N"
        key = mass + suffix
        type_time[key] = type_time.get(key, 0.0) + dur

    tot = sum(type_time.values())
    dist = {k: round(v / tot, 4) for k, v in sorted(type_time.items())} if tot else {}
    return {"dist": dist, "n_objects": n_objects}




def steady_pitch_windows(y, sr, window_s: float = 11.0, step_s: float = 0.5,
                         fmin: float = 150.0, fmax: float = 1000.0, own_tuning: bool = False,
                         off_cents: float = 35.0, short_s: float = 0.08,
                         hop: int = 256) -> dict:
    """Score every window of a solo line for steadiness of pitch, steadiest first.

    For choosing an excerpt of a soloist: the window where the line sounds most of the time, on
    pitch, without short broken notes. pYIN runs once over the whole signal; each window is
    scored by the voiced fraction, less twice the share of voiced frames more than ``off_cents``
    from the nearest semitone, less 0.02 for each voiced run shorter than ``short_s``. The
    weights rank windows of one recording against each other and mean nothing across recordings.

    The signal should be the soloist's own microphone, or a feed where the solo leads; under a
    full band pYIN follows whichever line is loudest. ``fmin`` and ``fmax`` bound the
    instrument's range (the defaults suit a trumpet or a voice). A window holds exactly
    ``window_s`` seconds; a signal shorter than one window gives none.

    Args:
        y, sr: mono signal.
        window_s, step_s: window length and hop between window starts, seconds.
        fmin, fmax: pitch range searched, Hz.
        own_tuning: measure deviation from the recording's own tuning (the circular mean of the
            voiced frames' offsets from equal temperament at A440) rather than from A440, so
            that a constant offset does not count as off. On a trumpet solo from a wind band's
            desk feed it estimated +8.2 cents, yet raised the median deviation from 7.0 to 8.8
            cents and chose the same window, so the default stays at A440.
        off_cents: a voiced frame further than this from the nearest semitone counts as off.
        short_s: a voiced run shorter than this counts as a broken note.
        hop: pYIN hop in samples.

    Returns:
        ``tuning_cents`` (the offset used, 0 with ``own_tuning=False``) and ``windows``, a list
        of dicts with ``start_s``, ``end_s``, ``voiced``, ``median_dev_cents``, ``off_share``,
        ``broken_notes`` and ``score``, highest score first.
    """
    librosa = _require_librosa()
    y = np.asarray(y, dtype=np.float32)
    f0, vflag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048,
                                hop_length=hop)
    t = np.arange(len(f0)) * hop / sr
    midi = librosa.hz_to_midi(f0)
    voiced_midi = midi[vflag & np.isfinite(midi)]
    tuning = 0.0
    if own_tuning and len(voiced_midi):
        ang = 2 * np.pi * voiced_midi
        tuning = float(np.angle(np.mean(np.exp(1j * ang))) / (2 * np.pi))
    off = midi - tuning
    dev = np.abs(off - np.round(off))                 # semitones, 0 to 0.5
    windows = []
    dur = len(y) / sr
    for s in np.arange(0.0, dur - window_s + 1e-9, step_s):
        m = (t >= s) & (t < s + window_s)
        v = vflag[m]
        if not len(v):
            continue
        d = dev[m][v]
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, v.astype(int), 0])))[::2] * hop / sr
        broken = int(np.sum(runs < short_s))
        vf = float(v.mean())
        offs = float(np.mean(d > off_cents / 100)) if len(d) else 1.0
        windows.append({"start_s": round(float(s), 3), "end_s": round(float(s + window_s), 3),
                        "voiced": round(vf, 3),
                        "median_dev_cents": round(float(np.median(d)) * 100, 1) if len(d) else None,
                        "off_share": round(offs, 3), "broken_notes": broken,
                        "score": round(vf - 2 * offs - 0.02 * broken, 4)})
    windows.sort(key=lambda w: -w["score"])
    return {"tuning_cents": round(tuning * 100, 1), "windows": windows}
