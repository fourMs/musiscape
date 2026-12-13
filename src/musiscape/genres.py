"""Free-text genre tags mapped to MusicBrainz's genre names.

A collection's genre tags are what a ripper or an owner typed: one genre has many spellings ("Hip
Hop/Rap", "Hip Hop Svensk", "hip.hop", "0 Hip-Hop") and some tags name no genre ("Other",
"Unclassifiable"). `normalise` maps a tag to zero or more names from MusicBrainz's genre list,
so that tags can be counted, filtered and compared with MusicBrainz's own genres of a release.
The list is a snapshot shipped with the package (``data/musicbrainz-genres.txt``, CC0).

A tag is matched in this order, and the first step that finds something wins:

1. the whole tag, after lower case, ``_`` and ``.`` read as spaces, and ``&`` tried as "and";
2. each part of a tag split on ``/``, ``,``, ``;``, ``|``, ``+``, `` & `` and `` - ``;
3. within a part, the longest run of words that is a genre ("hip hop svensk" gives hip hop),
   after words in parentheses are dropped.

`ALIASES` adds words the list does not hold ("rap" is hip hop), `EXTRA` keeps four common tags
that MusicBrainz does not count as genres (soundtrack, world music, Christian music, show tunes),
and `NO_GENRE` drops tags that say nothing about the music.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

#: Tag words that are not MusicBrainz genre names, mapped to the name that means the same.
ALIASES = {
    "rap": "hip hop", "hiphop": "hip hop", "hip-hop": "hip hop",
    "rnb": "r&b", "r and b": "r&b", "rhythm and blues": "r&b",
    "world": "world music", "christmas": "christmas music", "xmas": "christmas music",
    "soundtracks": "soundtrack", "score": "soundtrack", "film score": "soundtrack",
    "alternative": "alternative rock", "alt rock": "alternative rock",
    "electronic music": "electronic", "religious": "christian music",
    "children": "children's music", "kids": "children's music", "spoken": "spoken word",
    "showtunes": "show tunes", "musicals": "musical", "film": "soundtrack",
    "original soundtrack": "soundtrack", "ost": "soundtrack", "worldmusic": "world music",
    "latino": "latin", "reggeaton": "reggaeton", "children's": "children's music",
    "infantil": "children's music", "barn": "children's music", "dnb": "drum and bass",
    "gregorian": "gregorian chant", "folklor": "folk", "folklore": "folk",
    "folkemusikk": "folk", "folkmusik": "folk", "vise": "visa", "viser": "visa",
    "visesang": "visa", "jul": "christmas music", "julemusikk": "christmas music",
}
#: Common tags that MusicBrainz does not count as genres, kept as names of their own.
EXTRA = frozenset({"soundtrack", "world music", "christian music", "show tunes"})
#: Tags that name no genre.
NO_GENRE = {"other", "others", "misc", "miscellaneous", "unclassifiable", "unknown", "general",
            "genre", "none", "various", "default", "blank", "music", "audio", "data"}

_SPLIT = re.compile(r"\s*(?:/|,|;|\||\+|\s&\s|\s-\s)\s*")


@lru_cache(maxsize=1)
def genre_list() -> frozenset[str]:
    """MusicBrainz's genre names, lower case, from the snapshot shipped with the package."""
    path = Path(__file__).parent / "data" / "musicbrainz-genres.txt"
    return frozenset(line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.startswith("#"))


def _fold(s: str) -> str:
    """Without accents, so that "nueva cancion" finds "nueva canción"."""
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


@lru_cache(maxsize=1)
def _folded() -> dict[str, str]:
    return {_fold(x): x for x in genre_list() | EXTRA}


def _clean(s: str) -> str:
    s = s.lower().replace("_", " ").replace(".", " ")
    s = re.sub(r"\s*'n'\s*|\s+n\s+", " and ", s)     # drum'n'bass, rock 'n' roll
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"^\d+\s+", "", s.strip())            # a leading number, as in "0 Hip-Hop"
    return re.sub(r"\s+", " ", s).strip()


def _lookup(s: str) -> str | None:
    g = genre_list() | EXTRA
    for cand in (s, s.replace("&", "and"), s.replace(" and ", " & "), s.replace("-", " "),
                 s.replace(" ", "-"), s.replace("/", "-")):
        if cand in g:
            return cand
        if cand in ALIASES:
            return ALIASES[cand]
        if _fold(cand) in _folded():
            return _folded()[_fold(cand)]
    return None


def _longest(words: list[str]) -> list[str]:
    """Genres found as runs of words, longest first, without overlap."""
    found, used = [], set()
    for n in range(len(words), 0, -1):
        for i in range(len(words) - n + 1):
            span = set(range(i, i + n))
            if span & used:
                continue
            hit = _lookup(" ".join(words[i:i + n]))
            if hit:
                found.append((i, hit))
                used |= span
    return [h for _, h in sorted(found)]


def normalise(tag: str | None) -> list[str]:
    """MusicBrainz genre names for one free-text tag, in the order they appear; [] for none."""
    if not tag or not str(tag).strip():
        return []
    whole = _clean(str(tag))
    if whole in NO_GENRE:
        return []
    hit = _lookup(whole)
    if hit:
        return [hit]
    out = []
    for part in _SPLIT.split(_clean(str(tag).replace(" - ", " / "))):
        part = part.strip()
        if not part or part in NO_GENRE:
            continue
        hit = _lookup(part)
        found = [hit] if hit else _longest([w for w in part.split() if w not in NO_GENRE])
        out += [f for f in found if f not in out]
    return out


def normalise_all(tags) -> dict[str, list[str]]:
    """`normalise` for every distinct tag."""
    return {t: normalise(t) for t in dict.fromkeys(tags) if t is not None}
