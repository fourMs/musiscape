"""Free-text genre tags mapped to MusicBrainz genre names."""
import pytest

from musiscape import genres


@pytest.mark.parametrize("tag, want", [
    ("Hip Hop/Rap - New York (Def Jam)", ["hip hop"]),
    ("Hip Hop Svensk", ["hip hop"]),
    ("hip.hop", ["hip hop"]),
    ("0 Hip-Hop", ["hip hop"]),
    ("Rap/R&B", ["hip hop", "r&b"]),
    ("Rock & Roll", ["rock and roll"]),
    ("Alternative & Punk", ["alternative rock", "punk"]),
    ("Singer/Songwriter", ["singer-songwriter"]),
    ("General Country", ["country"]),
    ("Soundtrack", ["soundtrack"]),
    ("World", ["world music"]),
    ("Pop/Rock", ["pop", "rock"]),
    ("Nueva Cancion", ["nueva canción"]),
    ("Drum'n'Bass", ["drum and bass"]),
    ("Rock 'n' Roll", ["rock and roll"]),
    ("Latino", ["latin"]), ("Visesang", ["visa"]), ("Folklor chileno", ["folk"]),
    ("Seychelles", []), ("Norsk", []),
    ("Other", []), ("Unclassifiable", []), ("", []), (None, []),
])
def test_normalise(tag, want):
    assert genres.normalise(tag) == want


def test_every_alias_points_to_a_name():
    names = genres.genre_list() | genres.EXTRA
    assert {v for v in genres.ALIASES.values()} <= names
    assert not genres.EXTRA & genres.genre_list()      # the extras are really outside the list


def test_genre_list_is_the_snapshot():
    g = genres.genre_list()
    assert {"hip hop", "jazz", "r&b", "classical", "singer-songwriter"} <= g
    assert len(g) > 2000 and not any(x.startswith("#") for x in g)
