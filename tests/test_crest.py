"""crest_db and rms_dbfs: a sine is 3 dB, a limited signal less than an unlimited one."""
import numpy as np

from musiscape.features import _crest


def test_a_sine_has_a_crest_of_3_db_at_its_level():
    t = np.arange(22050) / 22050
    c, lvl = _crest(0.5 * np.sin(2 * np.pi * 440 * t))
    assert abs(c - 3.01) < 0.05 and abs(lvl - 20 * np.log10(0.5 / np.sqrt(2))) < 0.05


def test_clipping_lowers_the_crest_and_raises_the_level():
    rng = np.random.default_rng(0)
    y = rng.laplace(0, 0.05, 22050 * 5)
    loud = np.clip(4 * y, -0.5, 0.5)
    assert _crest(loud)[0] < _crest(y)[0] - 3
    assert _crest(loud)[1] > _crest(y)[1] + 6


def test_silence_does_not_fail():
    assert _crest(np.zeros(1000)) == (0.0, -120.0)
