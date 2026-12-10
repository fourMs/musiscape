"""extract_collection survives an interruption and continues where it stopped."""
import json

import pytest

import musiscape
from musiscape import features


def test_an_interrupted_run_resumes_without_redoing_tracks(collection_dir, tmp_path, monkeypatch):
    coll = musiscape.open_collection(collection_dir)
    n = len(coll.tracks)
    assert n >= 3
    real, calls = features._work, []

    def stops_after_two(job):
        if len(calls) == 2:
            raise KeyboardInterrupt                      # the user presses Ctrl-C
        calls.append(job[0])
        return real(job)

    monkeypatch.setattr(features, "_work", stops_after_two)
    with pytest.raises(KeyboardInterrupt):
        features.extract_collection(coll, tmp_path, workers=1)
    assert not (tmp_path / "features.json").exists()
    assert len((tmp_path / "features.partial.jsonl").read_text().splitlines()) == 2

    second = []
    monkeypatch.setattr(features, "_work", lambda job: second.append(job[0]) or real(job))
    out = features.extract_collection(coll, tmp_path, workers=1)
    assert len(second) == n - 2 and not set(second) & set(calls)
    assert len(json.loads(out.read_text())) == n
    assert not (tmp_path / "features.partial.jsonl").exists()


def test_a_half_written_line_is_ignored(collection_dir, tmp_path):
    coll = musiscape.open_collection(collection_dir)
    (tmp_path / "features.partial.jsonl").write_text('{"key": "x", "res')
    out = features.extract_collection(coll, tmp_path, workers=1)
    assert len(json.loads(out.read_text())) == len(coll.tracks)


def test_a_changed_file_is_extracted_again(collection_dir, tmp_path):
    coll = musiscape.open_collection(collection_dir)
    jobs = [(str(t.path), t.album, 22050, None) for t in coll.tracks]
    key = features._job_key(jobs[0])
    (tmp_path / "features.partial.jsonl").write_text(
        json.dumps({"key": key.replace("|22050|", "|11025|"), "result": {"stale": True}}) + "\n")
    out = features.extract_collection(coll, tmp_path, workers=1)
    assert not any(r.get("stale") for r in json.loads(out.read_text()))


def test_the_run_stops_when_the_collection_disappears(collection_dir, tmp_path, monkeypatch):
    import shutil
    src = tmp_path / "coll"
    shutil.copytree(collection_dir, src)
    coll = musiscape.open_collection(src)
    real = features._work

    def unplug_after_first(job):
        r = real(job)
        shutil.rmtree(src)                               # the drive drops off
        return r

    monkeypatch.setattr(features, "_work", unplug_after_first)
    with pytest.raises(RuntimeError, match="is gone"):
        features.extract_collection(coll, tmp_path / "out", workers=1)
    assert len((tmp_path / "out" / "features.partial.jsonl").read_text().splitlines()) == 1


def test_parallel_workers_save_every_track_and_clean_up(collection_dir, tmp_path):
    coll = musiscape.open_collection(collection_dir)
    out = features.extract_collection(coll, tmp_path, workers=2)
    assert len(json.loads(out.read_text())) == len(coll.tracks)
    assert not (tmp_path / "features.partial.jsonl").exists()
