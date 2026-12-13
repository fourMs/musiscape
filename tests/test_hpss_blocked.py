"""hpss_blocked: the same split as librosa's within one block, close to it across blocks."""
import librosa
import numpy as np

from musiscape.features import hpss_blocked

SR = 22050


def _signal(seconds, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 330 * t)
    clicks = np.zeros_like(t)
    clicks[:: SR // 2] = 1.0                                   # two clicks a second
    return (y + np.convolve(clicks, rng.normal(0, 0.3, 200), "same")).astype(np.float32)


def test_one_block_equals_librosa():
    y = _signal(8)
    h, p = hpss_blocked(y, SR, block_s=10)
    h0, p0 = librosa.effects.hpss(y)
    assert np.array_equal(h, h0) and np.array_equal(p, p0)


def test_blocks_agree_with_the_whole_signal():
    y = _signal(25)
    h, p = hpss_blocked(y, SR, block_s=6, pad_s=2)
    h0, p0 = librosa.effects.hpss(y)
    assert h.shape == y.shape and p.shape == y.shape
    for a, b in ((h, h0), (p, p0)):
        assert abs(np.sum(a ** 2) / np.sum(b ** 2) - 1) < 0.01
        assert np.sqrt(np.mean((a - b) ** 2)) < 0.01 * np.sqrt(np.mean(b ** 2))


def test_away_from_the_seams_the_blocks_equal_the_whole():
    # Blocks on the hop grid analyse the whole signal's own frames.
    y = _signal(25)
    h, _ = hpss_blocked(y, SR, block_s=6, pad_s=2)
    h0, _ = librosa.effects.hpss(y)
    seam = int(6 * SR) // 512 * 512
    mid = slice(seam + SR // 2, 2 * seam - SR // 2)
    assert np.allclose(h[mid], h0[mid], atol=1e-5)


def test_without_padding_the_seams_show():
    # The control: the padding is what makes the blocks agree.
    y = _signal(25)
    h0, _ = librosa.effects.hpss(y)
    err = lambda h: np.sqrt(np.mean((h - h0) ** 2))
    assert err(hpss_blocked(y, SR, block_s=6, pad_s=2)[0]) < err(hpss_blocked(y, SR, block_s=6, pad_s=0)[0])


def test_a_long_track_is_read_by_ffmpeg_to_the_same_signal(tmp_path):
    import shutil

    import pytest
    import soundfile as sf

    from musiscape.io import Track, load
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    t = np.arange(5 * 44100) / 44100
    sf.write(tmp_path / "a.wav", np.stack([np.sin(2 * np.pi * 220 * t)] * 2, 1) * 0.3, 44100)
    tr = Track(path=tmp_path / "a.wav", album="")
    a, _ = load(tr, sr=SR)                       # librosa
    b, _ = load(tr, sr=SR, long_s=1.0)           # ffmpeg
    assert b.dtype == np.float32 and abs(len(a) - len(b)) <= 64
    m = min(len(a), len(b)) - 2000
    assert np.corrcoef(a[1000:m], b[1000:m])[0, 1] > 0.999
