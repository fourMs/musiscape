"""Steadiest window of a solo line by pitch."""
import numpy as np
import pytest

pytest.importorskip("librosa")
from musiscape import music  # noqa: E402

SR = 22050


def tone(f, dur, vibrato_cents=0.0, rate=5.5):
    t = np.arange(int(dur * SR)) / SR
    cents = vibrato_cents * np.sin(2 * np.pi * rate * t)
    phase = 2 * np.pi * np.cumsum(f * 2 ** (cents / 1200)) / SR
    return 0.3 * np.sin(phase).astype(np.float32)


def test_steady_part_wins():
    # 4 s wobbling half a semitone and broken into short bursts, then 4 s steady
    rough = tone(440, 4, vibrato_cents=60) * (np.arange(4 * SR) % (SR // 8) < SR // 20)
    y = np.concatenate([rough, tone(440, 4)])
    r = music.steady_pitch_windows(y, SR, window_s=3, step_s=0.5)
    best = r["windows"][0]
    assert best["start_s"] >= 4.0 and best["voiced"] > 0.9 and best["off_share"] < 0.05
    worst = r["windows"][-1]
    assert worst["start_s"] < 1.5 and worst["score"] < best["score"] - 0.3


def test_own_tuning_removes_a_constant_offset():
    y = tone(442, 4)                                  # A442: 7.85 cents sharp of A440
    own = music.steady_pitch_windows(y, SR, window_s=3, own_tuning=True)
    a440 = music.steady_pitch_windows(y, SR, window_s=3)
    assert abs(own["tuning_cents"] - 7.85) < 1.5 and a440["tuning_cents"] == 0
    assert own["windows"][0]["median_dev_cents"] < 2 < a440["windows"][0]["median_dev_cents"]


def test_short_signal_gives_no_windows():
    assert music.steady_pitch_windows(tone(440, 2), SR, window_s=3)["windows"] == []
