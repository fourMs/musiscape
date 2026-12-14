"""The clip tool: a span of a recording as MP3, from inside the audio folder only."""
import asyncio
import base64
import json
import shutil
import subprocess

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("mcp")
if shutil.which("ffmpeg") is None:
    pytest.skip("needs ffmpeg", allow_module_level=True)


@pytest.fixture()
def setup(tmp_path):
    from musiscape import collection
    music = tmp_path / "music" / "Artist" / "Album"
    music.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=60",
                    str(music / "01 Tone.flac")], check=True)
    recs = [{"audio_sha256": "a", "path": "Artist/Album/01 Tone.flac",
             "features": {"duration_s": 60.0}},
            {"audio_sha256": "b", "path": "Artist/Album/02 Missing.flac",
             "features": {"duration_s": 60.0}},
            {"audio_sha256": "evil", "path": "../../etc/passwd", "features": {"duration_s": 1.0}}]
    f = tmp_path / "f.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    db = tmp_path / "c.duckdb"
    collection.build_database(db, f)
    return db, tmp_path / "music"


def _call(server, args):
    return asyncio.run(server.call_tool("clip", args)).content


def test_no_clip_without_audio_root(setup):
    from musiscape.mcp_server import make_server
    db, _ = setup
    assert "clip" not in {t.name for t in asyncio.run(make_server(db).list_tools())}


def test_clip_returns_mp3_from_the_middle(setup):
    from musiscape.mcp_server import make_server
    db, root = setup
    server = make_server(db, audio_root=root)
    out = _call(server, {"recording": "a", "duration_s": 10})
    info = json.loads(out[0].text)
    assert info["start_s"] == 25.0 and info["duration_s"] == 10.0
    assert out[1].type == "audio" and out[1].mime_type == "audio/mpeg"
    data = base64.b64decode(out[1].data)
    assert data[:3] == b"ID3" or data[0] == 0xFF
    assert 10_000 < len(data) < 400_000                      # about 10 s at 128 kbit/s
    longest = json.loads(_call(server, {"recording": "a", "start_s": 0, "duration_s": 999})[0].text)
    assert longest["duration_s"] == 30.0


def test_clip_errors(setup):
    from musiscape.mcp_server import make_server
    db, root = setup
    server = make_server(db, audio_root=root)
    assert "not reachable" in json.loads(_call(server, {"recording": "b"})[0].text)["error"]
    assert "no recording" in json.loads(_call(server, {"recording": "zz"})[0].text)["error"]
    assert "outside" in json.loads(_call(server, {"recording": "evil"})[0].text)["error"]
