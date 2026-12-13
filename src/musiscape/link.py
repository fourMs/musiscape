"""Link recordings to outside identities: AcoustID lookups and comparisons of names.

A recording's identity can come from three places that fail differently: the tags someone typed,
a match of the album to a catalogue such as MusicBrainz, and the audio itself, through its
Chromaprint fingerprint and AcoustID. This module holds the fingerprint route and the comparisons
that tell whether two routes name the same thing.

A lookup sends the fingerprint and the duration in whole seconds, and nothing else: no file name,
tag or path. AcoustID's answer links the fingerprint to AcoustID tracks, each with a score from 0
to 1, and each track to the MusicBrainz recordings users have linked to it. The score says how
alike the fingerprints are; the link to MusicBrainz is a user's claim, so a confident score can
still name the wrong recording.

AcoustID needs an application key (acoustid.org/new-application), not the user key on the
profile page, and asks for at most three requests a second. Its lookup service is free for
non-commercial use.

    from musiscape import link
    answer = link.acoustid_lookup(fingerprint, 241.3, key)
    link.same_title("Cello Suite #4 In E Flat - 5. Bourree", ["Suite No. 4: V. Bourrée"])
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ACOUSTID_URL = "https://api.acoustid.org/v2/lookup"
#: A generic client name: nothing about the user or the collection goes in the request.
USER_AGENT = "research-client/1.0"
#: AcoustID's error codes that mean "try again later": rate limit and service busy.
RETRY_CODES = (14, 503)


class AcoustIDKeyError(RuntimeError):
    """AcoustID refused the application key; every further lookup would fail the same way."""


def acoustid_lookup(fingerprint: str, duration_s: float, key: str, *, timeout: float = 60,
                    attempts: int = 4, opener=None) -> dict:
    """Look up one Chromaprint fingerprint at AcoustID.

    Args:
        fingerprint: the compressed Chromaprint fingerprint, as ``fpcalc`` prints it.
        duration_s: the recording's duration; sent rounded to whole seconds.
        key: an AcoustID application key.
        timeout: seconds to wait for one answer.
        attempts: tries in all when AcoustID is busy or the connection fails, with 1, 2, 4 ...
            seconds between them.
        opener: a callable ``(request, timeout) -> response`` in place of
            ``urllib.request.urlopen``, for tests.

    Returns:
        ``{"status": "ok", "results": [{"score", "id", "recordings": [{"id", "title",
        "artists", "duration"}]}]}``, or ``{"status": "error", "error": "<code>: <message>"}``.
        An empty ``results`` means AcoustID knows no similar fingerprint.

    Raises:
        AcoustIDKeyError: the key was refused (a user key in place of an application key, or a
            mistyped one).
    """
    opener = opener or urllib.request.urlopen
    body = urllib.parse.urlencode({
        "client": key, "meta": "recordings", "duration": int(round(duration_s)),
        "fingerprint": fingerprint, "format": "json"}).encode()
    out = {"status": "error", "error": "no attempt"}
    for attempt in range(attempts):
        req = urllib.request.Request(ACOUSTID_URL, data=body,
                                     headers={"User-Agent": USER_AGENT})
        try:
            with opener(req, timeout=timeout) as resp:
                j = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:            # AcoustID answers errors with 400 + JSON
            try:
                j = json.loads(e.read().decode())
            except ValueError:
                out = {"status": "error", "error": f"HTTP {e.code}"}
                time.sleep(2 ** attempt)
                continue
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            out = {"status": "error", "error": type(e).__name__}
            time.sleep(2 ** attempt)
            continue
        if j.get("status") == "ok":
            return {"status": "ok", "results": [
                {"score": x.get("score"), "id": x.get("id"),
                 "recordings": [{"id": r.get("id"), "title": r.get("title"),
                                 "artists": [a.get("name") for a in r.get("artists", [])],
                                 "duration": r.get("duration")}
                                for r in x.get("recordings", [])]}
                for x in j.get("results", [])]}
        err = j.get("error", {})
        out = {"status": "error", "error": f"{err.get('code')}: {err.get('message')}"}
        if "invalid api key" in str(err.get("message", "")).lower():
            raise AcoustIDKeyError(out["error"])
        if err.get("code") in RETRY_CODES:
            time.sleep(2 ** attempt)
            continue
        return out
    return out


def acoustid_lookup_many(items, key: str, out: str | Path, *, rate: float = 2.0,
                         progress_every: int = 1000, log=print, **kwargs) -> int:
    """Look up many fingerprints, appending one JSON line per recording to ``out``.

    Recordings already in ``out`` are skipped, so the same call resumes after an interruption.

    Args:
        items: iterable of ``(recording_id, fingerprint, duration_s)``.
        key: an AcoustID application key.
        out: a JSON-lines file; each line is the answer of :func:`acoustid_lookup` with
            ``"id"`` added.
        rate: requests a second; AcoustID allows three.
        progress_every: write a progress line through ``log`` every this many lookups.
        **kwargs: passed to :func:`acoustid_lookup`.

    Returns:
        The number of lookups made in this call.
    """
    out = Path(out)
    done = set()
    if out.exists():
        for line in open(out):
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
    n = 0
    t0 = time.time()
    with open(out, "a") as fh:
        for rid, fp, dur in items:
            if rid in done or not fp:
                continue
            t = time.time()
            row = {"id": rid, **acoustid_lookup(fp, dur, key, **kwargs)}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            if progress_every and n % progress_every == 0:
                log(f"{n} looked up, {n / (time.time() - t0):.2f}/s")
            time.sleep(max(0.0, 1 / rate - (time.time() - t)))
    return n


def normalise_name(s) -> str:
    """A title or name reduced for comparison: accents, case, punctuation, bracketed parts
    ("(Remastered)", "[Live]"), a trailing " - ... remaster/version/mix/edit/live" and a leading
    track number removed, "&" read as "and"."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[\(\[].*?[\)\]]", " ", s)
    s = re.sub(r"\s-\s.*(remaster|version|mix|edit|live).*$", " ", s)
    s = re.sub(r"^\d+[\s.\-_]+", "", s)
    s = s.replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def artist_names(s) -> set[str]:
    """The names in an artist credit, split at ";", ",", "feat.", "&", "and", "with", "/" and
    " - ", each normalised."""
    parts = re.split(r";|,| feat\.? | featuring | ft\.? | & | and | with | / | - ", str(s or ""),
                     flags=re.I)
    return {normalise_name(p) for p in parts if normalise_name(p)}


def same_title(tag, titles, min_words: int = 2) -> bool:
    """Whether a title tag names the same piece as one of ``titles``: equal after
    :func:`normalise_name`, or one contains the other as a run of at least ``min_words`` whole
    words, since classical recordings are often tagged with part of the title."""
    t = normalise_name(tag)
    if not t:
        return False
    for x in map(normalise_name, titles or []):
        if t == x:
            return True
        short, long_ = sorted((t, x), key=len)
        if len(short.split()) >= min_words and f" {short} " in f" {long_} ":
            return True
    return False


def same_artist(tag, artists, min_len: int = 4) -> bool:
    """Whether an artist tag shares a name with one of ``artists``: a name in common after
    :func:`artist_names`, or one name containing the other as whole words when both have at
    least ``min_len`` characters ("Günter Wand Kölner Sinfonie-Orchester" and "Günter Wand")."""
    a = artist_names(tag)
    for x in artists or []:
        b = artist_names(x)
        if a & b:
            return True
        if any(f" {n} " in f" {m} " or f" {m} " in f" {n} "
               for n in a for m in b if min(len(n), len(m)) >= min_len):
            return True
    return False


MUSICBRAINZ_URL = "https://musicbrainz.org/ws/2"
#: MusicBrainz asks for a client that names itself and a way to reach the project; this names the
#: toolbox and its repository, nothing about the user or the collection.
MUSICBRAINZ_AGENT = "musiscape ( https://github.com/fourMs/musiscape )"
_last_mb = [0.0]


def musicbrainz_get(entity: str, mbid: str, inc: str = "", *, opener=None,
                    min_interval: float = 1.0, attempts: int = 4) -> dict | None:
    """One MusicBrainz web-service lookup, at most one a second as MusicBrainz asks.

    Args:
        entity: "recording", "work", "release" ...
        mbid: the MusicBrainz identifier.
        inc: the ``inc`` parameter, such as ``"work-rels+artist-credits"``.
        opener: a callable ``(request, timeout) -> response`` in place of urlopen, for tests.
        min_interval: seconds between requests from this process.
        attempts: tries in all when MusicBrainz answers 503 (rate limit) or the connection fails.

    Returns:
        The parsed JSON, or ``None`` when MusicBrainz has no such entity (404).
    """
    opener = opener or urllib.request.urlopen
    q = urllib.parse.urlencode({"fmt": "json", **({"inc": inc} if inc else {})})
    url = f"{MUSICBRAINZ_URL}/{entity}/{mbid}?{q}"
    for attempt in range(attempts):
        wait = _last_mb[0] + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_mb[0] = time.time()
        req = urllib.request.Request(url, headers={"User-Agent": MUSICBRAINZ_AGENT,
                                                   "Accept": "application/json"})
        try:
            with opener(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code != 503 or attempt == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt)
    return None


def recording_works(recording_mbid: str, *, opener=None, **kwargs) -> list[dict]:
    """The works a MusicBrainz recording performs, with their composers.

    Two lookups: the recording with its work relations, then each work with its artist
    relations, where the composer is.

    Returns:
        One dict per work: ``{"work_id", "work", "type", "composers": [name, ...],
        "composer_sort_names": [...], "composer_ids": [mbid, ...]}``; an empty list when
        MusicBrainz links no work. The name can be in the composer's own script
        ("Дмитрий Дмитриевич Шостакович"); the sort name is usually in Latin script
        ("Shostakovich, Dmitri"), so compare a tag with both.
    """
    rec = musicbrainz_get("recording", recording_mbid, "work-rels", opener=opener, **kwargs)
    out = []
    for rel in (rec or {}).get("relations", []):
        w = rel.get("work")
        if rel.get("target-type") != "work" or not w:
            continue
        work = musicbrainz_get("work", w["id"], "artist-rels", opener=opener, **kwargs) or {}
        comp = [r["artist"] for r in work.get("relations", [])
                if r.get("type") == "composer" and r.get("artist")]
        out.append({"work_id": w["id"], "work": w.get("title"), "type": w.get("type"),
                    "composers": [a.get("name") for a in comp],
                    "composer_sort_names": [a.get("sort-name") for a in comp],
                    "composer_ids": [a.get("id") for a in comp]})
    return out
