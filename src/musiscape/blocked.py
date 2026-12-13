"""Frame features of long recordings, computed in blocks with the whole-signal result.

librosa computes a feature over the whole signal at once: the short-time Fourier transform of a
two-hour recording is 2.5 GB of complex numbers before any feature is taken from it, and the
framed signal behind the level or the zero-crossing rate is as large. Every feature here is
local to its frame, so it can be computed on a block of frames and the blocks joined. A block is
cut from the signal exactly where librosa's centred framing would put those frames, padded at the
two ends of the recording the way librosa pads them, and analysed without further centring; the
frames are then the whole signal's own frames, and so are the features.

Two quantities are global and are gathered over all blocks before they are used: the loudest
frame, which sets the 80 dB floor of the decibel spectrogram behind the onset strength, and the
pitch peaks behind the tuning estimate that the chroma depends on. The constant-Q transform is
the one step that is not exact, since its octave-by-octave resampling reaches beyond a frame: each
block carries `pad_s` seconds of signal on either side, which is discarded, and the chroma then
matches the whole-signal chroma to rounding.

`frame_features(y, sr)` returns everything `features.extract_track` and the two music descriptors
it calls need, with memory bounded by the block.
"""
from __future__ import annotations

import numpy as np

N_FFT, HOP = 2048, 512


def n_frames(n: int, frame_length: int, hop: int) -> int:
    """Number of centred frames librosa gives a signal of ``n`` samples."""
    half = frame_length // 2
    return 1 + (n + 2 * half - frame_length) // hop


def segment(y: np.ndarray, f0: int, f1: int, frame_length: int, hop: int,
            pad_mode: str = "constant") -> np.ndarray:
    """Samples holding centred frames ``f0`` to ``f1 - 1``, for analysis with ``center=False``.

    Outside the signal the segment is padded as librosa pads a centred analysis: zeros for
    ``"constant"``, the end sample repeated for ``"edge"``.
    """
    half = frame_length // 2
    a = f0 * hop - half
    b = (f1 - 1) * hop - half + frame_length
    lo, hi = max(a, 0), min(b, len(y))
    seg = y[lo:hi]
    if lo - a or b - hi:
        seg = np.pad(seg, (lo - a, b - hi), mode=pad_mode)
    return seg


def blocks(total: int, size: int):
    """``(start, stop)`` pairs covering ``range(total)`` in steps of ``size``."""
    for s in range(0, total, size):
        yield s, min(total, s + size)


def _mag_blocks(y, block_frames):
    import librosa
    F = n_frames(len(y), N_FFT, HOP)
    for f0, f1 in blocks(F, block_frames):
        seg = segment(y, f0, f1, N_FFT, HOP)
        yield f0, f1, np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP, center=False))


def rms_frames(y, frame_length, hop, block_frames, pad_mode="constant"):
    """``librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop)[0]`` in blocks."""
    import librosa
    F = n_frames(len(y), frame_length, hop)
    out = np.empty(F, dtype=np.float32)
    for f0, f1 in blocks(F, block_frames):
        seg = segment(y, f0, f1, frame_length, hop, pad_mode)
        out[f0:f1] = librosa.feature.rms(y=seg, frame_length=frame_length, hop_length=hop,
                                         center=False)[0]
    return out


def trim_bounds(y, sr, top_db=40.0, block_s=300.0):
    """``librosa.effects.trim(y, top_db=top_db)``'s ``[start, end]``, computed in blocks."""
    import librosa
    bf = max(1, int(block_s * sr) // HOP)
    mse = rms_frames(y, N_FFT, HOP, bf)
    db = librosa.amplitude_to_db(mse, ref=np.max, top_db=None)
    nonzero = np.flatnonzero(db > -top_db)
    if nonzero.size == 0:
        return 0, 0
    start = int(librosa.frames_to_samples(nonzero[0], hop_length=HOP))
    end = min(len(y), int(librosa.frames_to_samples(nonzero[-1] + 1, hop_length=HOP)))
    return start, end


def frame_features(y, sr, block_s=300.0):
    """Per-frame features of ``y`` (already trimmed), each equal to librosa's whole-signal value.

    Returns ``rms``, ``centroid``, ``flatness``, ``zcr`` and ``flux`` (the onset strength of the
    decibel spectrogram, as `extract_track` and `music.tartyp_profile` compute it) at hop 512;
    ``mel_env``, the onset strength of the mel spectrogram that `music.pulse_clarity` folds; and
    ``fine``, the RMS at hop 64 that `music.tartyp_profile` reads for iteration.
    """
    import librosa
    bf = max(4, int(block_s * sr) // HOP)
    F = n_frames(len(y), N_FFT, HOP)
    mel_basis = librosa.filters.mel(sr=sr, n_fft=N_FFT, n_mels=128)

    # Pass 1: the loudest bin of the decibel spectrogram and of the mel spectrogram in dB, which
    # set the 80 dB floors of amplitude_to_db and power_to_db. The arithmetic is librosa's.
    def _db(S):
        return 10.0 * np.log10(np.maximum(1e-10, S ** 2))          # amplitude_to_db, amin 1e-5

    def _mel_db(S):
        M = np.einsum("...ft,mf->...mt", S ** 2, mel_basis, optimize=True)
        return 10.0 * np.log10(np.maximum(1e-10, M))               # power_to_db

    db_max = mel_max = -np.inf
    for _, _, S in _mag_blocks(y, bf):
        db_max = max(db_max, float(_db(S).max(initial=-np.inf)))
        mel_max = max(mel_max, float(_mel_db(S).max(initial=-np.inf)))

    out = {k: np.empty(F, dtype=np.float32)
           for k in ("rms", "centroid", "flatness", "zcr", "flux", "mel_env")}
    keep = N_FFT // (2 * HOP) + 1                    # frames of the block before that flux needs
    prev_db = prev_mel = None
    for f0, f1, S in _mag_blocks(y, bf):
        out["rms"][f0:f1] = librosa.feature.rms(S=S, frame_length=N_FFT)[0]
        out["centroid"][f0:f1] = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        out["flatness"][f0:f1] = librosa.feature.spectral_flatness(S=S)[0]
        db = np.maximum(_db(S), db_max - 80.0)
        mel = np.maximum(_mel_db(S), mel_max - 80.0)
        out["flux"][f0:f1] = _flux(db, prev_db, f0)
        out["mel_env"][f0:f1] = _flux(mel, prev_mel, f0)
        prev_db = db[:, -keep:] if prev_db is None else np.concatenate([prev_db, db], 1)[:, -keep:]
        prev_mel = mel[:, -keep:] if prev_mel is None else np.concatenate([prev_mel, mel], 1)[:, -keep:]
        seg = segment(y, f0, f1, N_FFT, HOP, pad_mode="edge")
        out["zcr"][f0:f1] = librosa.feature.zero_crossing_rate(
            seg, frame_length=N_FFT, hop_length=HOP, center=False)[0]
    out["fine"] = rms_frames(y, HOP // 2, HOP // 8, bf * 8)
    return out


def _flux(S, prev, f0, lag=1):
    """librosa's onset strength (lag 1, no maximum filter, centred, mean over bins) for the frames
    of one block, given the last frames of the blocks before."""
    full = S if prev is None else np.concatenate([prev, S], axis=1)
    diff = np.maximum(0.0, full[:, lag:] - full[:, :-lag]).mean(axis=0)
    # diff[j] is frame (j + lag) minus frame j of `full`; librosa places it `lag + n_fft // (2 hop)`
    # frames later, so frame k of the whole signal holds the difference ending at frame k - 2.
    shift = N_FFT // (2 * HOP)
    first = f0 - (0 if prev is None else prev.shape[1])   # whole-signal index of full[:, 0]
    k = np.arange(f0, f0 + S.shape[1])
    j = k - shift - lag - first                     # index into diff
    env = np.zeros(len(k), dtype=np.float32)
    ok = (j >= 0) & (j < len(diff))
    env[ok] = diff[j[ok]]
    return env


def chroma(yh, sr, block_s=300.0, pad_s=5.0):
    """``librosa.feature.chroma_cqt(y=yh, sr=sr)`` in blocks, with the tuning estimated over the
    whole signal first."""
    import librosa
    bpo = 36
    bf = max(1, int(block_s * sr) // HOP)
    pitches, mags = [], []
    for _, _, S in _mag_blocks(yh, bf):
        p, m = librosa.piptrack(S=S, sr=sr, n_fft=N_FFT)
        mask = p > 0
        pitches.append(p[mask]); mags.append(m[mask])
    p = np.concatenate(pitches) if pitches else np.zeros(0)
    m = np.concatenate(mags) if mags else np.zeros(0)
    thr = np.median(m) if m.size else 0.0
    tuning = librosa.pitch_tuning(p[m >= thr], bins_per_octave=bpo)

    F = n_frames(len(yh), N_FFT, HOP)
    out = np.empty((12, F), dtype=np.float32)
    P = (int(pad_s * sr) // HOP) * HOP
    for f0, f1 in blocks(F, bf):
        a = max(0, f0 * HOP - P)
        b = min(len(yh), (f1 - 1) * HOP + P + 1)
        C = librosa.feature.chroma_cqt(y=yh[a:b], sr=sr, tuning=tuning)
        i0 = f0 - a // HOP
        out[:, f0:f1] = C[:, i0:i0 + (f1 - f0)]
    return out, tuning


def crest(y, chunk=1 << 22):
    """`features._crest` in chunks: (peak-to-RMS ratio in dB, RMS level in dBFS) of the samples
    above 1e-4."""
    peak, ss, n = 0.0, 0.0, 0
    for s in range(0, len(y), chunk):
        a = np.abs(np.asarray(y[s:s + chunk], float))
        a = a[a > 1e-4]
        if a.size:
            peak = max(peak, float(a.max()))
            ss += float(np.sum(a ** 2)); n += a.size
    if n == 0:
        return 0.0, -120.0
    rms = float(np.sqrt(ss / n))
    return 20 * np.log10(peak / rms), 20 * np.log10(rms)
