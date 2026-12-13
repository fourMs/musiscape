"""musiscape.link: AcoustID lookups against a fake service, and name comparisons."""
import io
import json
import urllib.parse

import pytest

from musiscape import link


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _opener(answers, seen):
    """A fake urlopen that returns the given JSON answers in turn and records the requests."""
    it = iter(answers)

    def open_(req, *, timeout):
        seen.append((req, urllib.parse.parse_qs(req.data.decode())))
        return _Resp(json.dumps(next(it)).encode())
    return open_


OK = {"status": "ok", "results": [{"score": 0.97, "id": "a1", "recordings": [
    {"id": "r1", "title": "All of a Sudden", "artists": [{"name": "Erroll Garner"}],
     "duration": 180}]}]}


def test_lookup_sends_only_fingerprint_and_whole_seconds(monkeypatch):
    seen = []
    r = link.acoustid_lookup("AQAA", 179.6, "KEY", opener=_opener([OK], seen))
    req, form = seen[0]
    assert set(form) == {"client", "meta", "duration", "fingerprint", "format"}
    assert form["duration"] == ["180"] and form["fingerprint"] == ["AQAA"]
    assert req.headers["User-agent"] == link.USER_AGENT
    assert r["status"] == "ok"
    assert r["results"][0]["recordings"][0]["artists"] == ["Erroll Garner"]


def test_lookup_retries_when_busy_and_stops_on_a_bad_key(monkeypatch):
    monkeypatch.setattr(link.time, "sleep", lambda s: None)
    busy = {"status": "error", "error": {"code": 14, "message": "rate limit"}}
    seen = []
    assert link.acoustid_lookup("F", 10, "K", opener=_opener([busy, OK], seen))["status"] == "ok"
    assert len(seen) == 2
    bad = {"status": "error", "error": {"code": 4, "message": "invalid API key"}}
    with pytest.raises(link.AcoustIDKeyError):
        link.acoustid_lookup("F", 10, "K", opener=_opener([bad], []))


def test_lookup_many_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(link.time, "sleep", lambda s: None)
    out = tmp_path / "a.jsonl"
    seen = []
    items = [("x", "F1", 100), ("y", "F2", 200), ("z", "", 50)]
    assert link.acoustid_lookup_many(items, "K", out, opener=_opener([OK, OK], seen)) == 2
    assert link.acoustid_lookup_many(items, "K", out, opener=_opener([], seen)) == 0
    assert [json.loads(l)["id"] for l in open(out)] == ["x", "y"]


def test_names_compare_through_spelling_and_partial_titles():
    assert link.normalise_name("03 Melancholy Man (5.1 Mix)") == "melancholy man"
    assert link.same_title("Mass For The Feast Of St. Thomas Of Canterbury",
                           ["Mass for the Feast of St Thomas of Canterbury: Sanctus"])
    assert not link.same_title("Sugar Daddy", ["Sugar Is Sweeter"])
    assert link.same_artist("Günter Wand Kölner Sinfonie-Orchester",
                            ["Kölner Rundfunk-Sinfonie-Orchester; Günter Wand"])
    assert link.same_artist("Sandor Vegh - CAMERATA SALZBURG", ["Camerata Salzburg"])
    assert not link.same_artist("Yo-Yo Ma", ["Tanya Tomkins"])
    assert not link.same_title("", ["x"]) and not link.same_artist(None, ["x"])


def test_recording_works_follows_the_work_to_its_composer(monkeypatch):
    monkeypatch.setattr(link.time, "sleep", lambda s: None)
    rec = {"relations": [{"target-type": "work", "type": "performance",
                          "work": {"id": "w1", "title": "Suite No. 4", "type": "Suite"}},
                         {"target-type": "artist", "type": "producer", "artist": {"id": "p"}}]}
    work = {"relations": [{"type": "composer", "artist": {"id": "c1",
                                                         "name": "Johann Sebastian Bach",
                                                         "sort-name": "Bach, Johann Sebastian"}},
                          {"type": "arranger", "artist": {"id": "c2", "name": "Someone"}}]}
    seen = []

    def open_(req, *, timeout):
        seen.append(req)
        return _Resp(json.dumps(rec if "/recording/" in req.full_url else work).encode())
    assert link.recording_works("r1", opener=open_) == [
        {"work_id": "w1", "work": "Suite No. 4", "type": "Suite",
         "composers": ["Johann Sebastian Bach"],
         "composer_sort_names": ["Bach, Johann Sebastian"], "composer_ids": ["c1"]}]
    assert link.same_artist("Dmitri Shostakovich", ["Shostakovich, Dmitri"])
    assert "inc=work-rels" in seen[0].full_url and "inc=artist-rels" in seen[1].full_url
    assert "musiscape" in seen[0].headers["User-agent"]
