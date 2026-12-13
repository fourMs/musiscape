"""musiscape.blocked: every block-wise feature equals librosa's whole-signal result."""
import librosa
import numpy as np
import pytest

from musiscape import blocked
from musiscape.features import _crest

SR = 22050
BLOCK = 4.0                       # seconds: small, so a 30 s signal crosses several seams


@pytest.fixture(scope="module")
def y():
    rng = np.random.default_rng(1)
    t = np.arange(int(30 * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 0.2 * t)) / 2
    x += 0.1 * np.sin(2 * np.pi * 523.25 * t) * (t > 12)
    clicks = np.zeros_like(t)
    clicks[(np.arange(0, 30, 0.37) * SR).astype(int)] = 1.0
    x += np.convolve(clicks, rng.normal(0, 0.4, 300), "same")
    x[: SR] = 0.0                                           # silence to trim at the start
    x[-2 * SR:] *= 1e-4                                     # and near-silence at the end
    return x.astype(np.float32)


def test_trim_bounds(y):
    assert blocked.trim_bounds(y, SR, block_s=BLOCK) == tuple(
        int(v) for v in librosa.effects.trim(y, top_db=40)[1])


def test_frame_features(y):
    f = blocked.frame_features(y, SR, block_s=BLOCK)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    want = {
        "rms": librosa.feature.rms(S=S)[0],
        "centroid": librosa.feature.spectral_centroid(S=S, sr=SR)[0],
        "flatness": librosa.feature.spectral_flatness(S=S)[0],
        "zcr": librosa.feature.zero_crossing_rate(y, hop_length=512)[0],
        "flux": librosa.onset.onset_strength(S=librosa.amplitude_to_db(S), sr=SR),
        "mel_env": librosa.onset.onset_strength(y=y, sr=SR, hop_length=512),
        "fine": librosa.feature.rms(y=y, frame_length=256, hop_length=64)[0],
    }
    for k, w in want.items():
        assert f[k].shape == w.shape, k
        np.testing.assert_allclose(f[k], w, rtol=1e-5, atol=1e-6, err_msg=k)


def test_chroma_and_tuning(y):
    C, tuning = blocked.chroma(y, SR, block_s=BLOCK, pad_s=2.0)
    assert tuning == librosa.estimate_tuning(y=y, sr=SR, bins_per_octave=36)
    W = librosa.feature.chroma_cqt(y=y, sr=SR)
    assert C.shape == W.shape
    np.testing.assert_allclose(C, W, atol=1e-3)


def test_crest(y):
    assert np.allclose(blocked.crest(y, chunk=10_000), _crest(y))


def test_segments_without_padding_would_not_match(y):
    # The control: analysing each block as if it were a signal of its own changes the frames
    # at every seam, which is what the centred segments avoid.
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    w = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    n = int(BLOCK * SR) // 512 * 512
    naive = np.concatenate([librosa.feature.spectral_centroid(y=y[s:s + n], sr=SR)[0][: n // 512]
                            for s in range(0, len(y), n)])[: len(w)]
    assert not np.allclose(naive, w, rtol=1e-5, atol=1e-6)


def test_extract_track_in_blocks_matches_the_whole(y):
    from musiscape.features import extract_track
    whole = extract_track(y, SR, block_s=1e9)
    parts = extract_track(y, SR, block_s=BLOCK)
    assert whole.keys() == parts.keys()
    for k in whole:
        a, b = whole[k], parts[k]
        if isinstance(a, float) and isinstance(b, float):
            assert abs(a - b) <= 1e-3 * max(1.0, abs(a)), k
        elif isinstance(a, list) and a and isinstance(a[0], float):
            assert np.allclose(a, b, atol=2e-4), k
        else:
            assert a == b, k


def test_pulse_fold_in_chunks_is_unchanged():
    # A long, steady click track: the refined period and R must not depend on the chunking.
    from musiscape import music
    rng = np.random.default_rng(3)
    t = np.cumsum(np.full(4000, 0.5004)) + rng.normal(0, 0.002, 4000)   # off the lag, so the refinement acts
    w = rng.uniform(0.5, 1.0, 4000)
    p, R = music._fold(t, w, 0.5, SR, 512, (40.0, 200.0), True)
    assert abs(p - 0.5004) < 1e-5 and R > 0.9
    # The same grid scored in one matrix, as before the chunking (about 1750 rows, so the
    # chunked version above used several chunks).
    span, half = t[-1] - t[0], 0.6 * 512 / SR
    step = max(0.5 * 0.5 / (8 * span), 0.5 * 1e-5)
    grid = np.arange(0.5 - half, 0.5 + half + step, step)
    assert len(grid) > 2e6 // len(t)
    ph = 2 * np.pi * (t[None, :] / grid[:, None] % 1.0)
    Rs = np.abs((w[None, :] * np.exp(1j * ph)).sum(axis=1)) / (w.sum() + 1e-12)
    assert p == float(grid[int(np.argmax(Rs))]) and R == float(Rs.max())
