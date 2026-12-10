"""pulse_clarity on long tracks: a steady beat scores near 1, onsets without one score their null."""
import numpy as np
import pytest

from musiscape.features import has_pulse
from musiscape.music import pulse_clarity

SR = 22050


def clicks(times, dur, gains=None):
    y = np.zeros(int(SR * dur))
    n = int(0.01 * SR)
    burst = np.exp(-np.arange(n) / (0.002 * SR)) * np.sin(2 * np.pi * 2000 * np.arange(n) / SR)
    for k, t in enumerate(times):
        i = int(t * SR)
        if i + n < len(y):
            y[i:i + n] += burst * (1.0 if gains is None else gains[k])
    return y


@pytest.mark.parametrize("bpm", [63.1, 97.3, 120.0, 178.2])
def test_a_four_minute_metronome_locks_at_its_own_tempo(bpm):
    # Without refining the period, 97.3 BPM over four minutes scored 0.19.
    r = pulse_clarity(clicks(np.arange(0, 240, 60 / bpm), 240), SR)
    assert r["R"] > 0.95
    assert r["R"] > 5 * r["R_null"]
    assert abs(r["period_bpm"] / bpm - 1) < 0.005


def test_eighths_between_the_beats_do_not_cancel_the_pulse():
    beat = 60 / 110
    t = np.arange(0, 240, beat / 2)
    gains = np.where(np.arange(len(t)) % 2 == 0, 1.0, 0.6)
    r = pulse_clarity(clicks(t, 240, gains), SR)
    assert r["R"] > 0.9 and r["R"] > 5 * r["R_null"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_onsets_at_random_times_score_their_null(seed):
    rng = np.random.default_rng(seed)
    r = pulse_clarity(clicks(np.sort(rng.uniform(0, 240, 500)), 240), SR)
    assert r["R"] < 1.5 * r["R_null"]
    assert not has_pulse({"pulse_R": r["R"], "pulse_R_null": r["R_null"]})


def test_noise_has_no_pulse():
    r = pulse_clarity(np.random.default_rng(3).normal(0, 0.1, SR * 240), SR)
    assert not has_pulse({"pulse_R": r["R"], "pulse_R_null": r["R_null"]})


def test_has_pulse_falls_back_without_a_null():
    assert has_pulse({"pulse_R": 0.2}) and not has_pulse({"pulse_R": 0.05})
