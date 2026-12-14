"""`features.estimate_tempo`: a flat prior folded by octaves, against librosa's 120 BPM prior."""
import numpy as np
import pytest

librosa = pytest.importorskip("librosa")
from musiscape import features  # noqa: E402

SR = 22050


def _clicks(bpm, accents, seconds=30.0):
    """A click track: one click per beat, louder on the first of each group of ``accents``."""
    times = np.arange(0, seconds, 60.0 / bpm)
    y = np.zeros(int(seconds * SR), dtype=np.float32)
    click = np.hanning(256).astype(np.float32)
    for i, t in enumerate(times):
        a = 1.0 if i % accents == 0 else 0.35
        s = int(t * SR)
        y[s:s + 256] += a * click[: len(y) - s]
    return y


def _env(y):
    return librosa.onset.onset_strength(y=y, sr=SR)


def _near(est, ref, tol=0.04):
    return abs(est - ref) <= tol * ref


def test_steady_beat_is_found():
    assert _near(features.estimate_tempo(_env(_clicks(100, 4)), SR), 100)


def test_waltz_is_not_pulled_to_120():
    env = _env(_clicks(87, 3))
    assert _near(features.estimate_tempo(env, SR), 87)
    # On clicks alone librosa's default prior finds 87 too; its 3:2 error on real waltzes comes
    # from the accompaniment and is measured on the Ballroom set (see the docstring).


def test_fast_music_folds_by_octave_only():
    est = features.estimate_tempo(_env(_clicks(174, 4)), SR)
    assert _near(est, 87)                                   # half of 174, an octave, not 2:3
    assert 80 <= est < 160


def test_fold_range_is_a_parameter():
    est = features.estimate_tempo(_env(_clicks(174, 4)), SR, fold=(100.0, 200.0))
    assert _near(est, 174)
    with pytest.raises(ValueError):
        features.estimate_tempo(_env(_clicks(100, 4)), SR, fold=(80.0, 120.0))
