"""The synthetic recordings the concert and time-course guides run on."""
import pathlib

import numpy as np
import pytest
import soundfile as sf

from musiscape import concert, examples


def test_demo_concert_writes_a_seeded_concert_the_song_finder_reads(tmp_path):
    root = examples.demo_concert(tmp_path / "concert")
    wav = root / "synthetic-concert.wav"
    y, sr = sf.read(wav)
    assert sr == examples.SR
    assert len(y) / sr == pytest.approx(365.0)

    again, _ = sf.read(examples.demo_concert(tmp_path / "again") / "synthetic-concert.wav")
    assert np.array_equal(y, again)

    songs = concert.find_songs([wav])
    got = [(s["start_s"], s["end_s"]) for s in songs]
    want = [(15, 95), (135, 230), (260, 335)]          # as synthetic_concert's docstring says
    assert len(got) == len(want)
    for (a, b), (wa, wb) in zip(got, want):
        assert a == pytest.approx(wa, abs=3) and b == pytest.approx(wb, abs=3)


def test_demo_piece_writes_three_sections(tmp_path):
    wav = examples.demo_piece(tmp_path)
    y, sr = sf.read(wav)
    assert wav.name == "synthetic-piece.wav"
    assert len(y) / sr == pytest.approx(180.0)
    assert tuple(examples.PIECE_BOUNDARIES_S) == (60, 120)


def test_demo_concert_without_a_path_writes_to_a_new_temporary_folder():
    import shutil
    root = examples.demo_concert()
    try:
        assert (root / "synthetic-concert.wav").is_file()
    finally:
        shutil.rmtree(root)


def test_figure_script_uses_the_package_synthesis_rather_than_a_copy():
    script = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "generate_doc_figures.py"
    text = script.read_text()
    assert "from musiscape.examples import" in text
    for name in ("def song(", "def applause(", "def talk(", "def synthetic_concert("):
        assert name not in text
