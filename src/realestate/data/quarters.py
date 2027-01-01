"""The real quarters of each city, and which one a name in an address means.

Sellers type part of the address themselves, so what sits where the quarter
belongs can be a street or part of a sentence. Only names listed in
``quarters.json`` count as quarters.

``names`` are the official quarters, spelled the way the listings spell them.
``aliases`` are the other names Immowelt uses: abbreviations, old names and
smaller places, each pointing to the official quarter it lies in, so that one
quarter isn't learned or offered twice. Two cities need a note:

- Frankfurt: Sachsenhausen is officially two quarters, Nord and Süd, but the
  listings don't say which, so it is one here.
- Stuttgart: listings name either a borough ("Möhringen") or a quarter inside
  one ("Sonnenberg"); both are official, so both are kept.

Compiled 2027-01-01 from the administrative boundaries in OpenStreetMap
(© OpenStreetMap contributors, ODbL), for Leipzig from the city's own open
data. Every name Immowelt's sitemap uses for these cities was checked against
it. A new city in ``realestate.cities`` needs its quarters here too.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from realestate.cities import fold


def _key(name: str) -> str:
    """Spelling differences that don't matter: case, umlauts, "-", "/", "."."""
    return re.sub(r"[^a-z0-9]", "", fold(name))


_DATA: dict[str, dict] = json.loads(
    Path(__file__).with_name("quarters.json").read_text(encoding="utf-8")
)

QUARTERS: dict[str, tuple[str, ...]] = {city: tuple(d["names"]) for city, d in _DATA.items()}

_LOOKUP: dict[str, dict[str, str]] = {
    city: {
        **{_key(name): name for name in d["names"]},
        **{_key(alias): name for alias, name in d["aliases"].items()},
    }
    for city, d in _DATA.items()
}

# as in Immowelt's links, which drop the dots of an umlaut: "lubars" is Lübars
_LINK_UMLAUTS = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})


def _link_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower().translate(_LINK_UMLAUTS))


_LINK_LOOKUP: dict[str, dict[str, str]] = {
    city: {
        **{_link_key(alias): name for alias, name in d["aliases"].items()},
        **{_link_key(name): name for name in d["names"]},
    }
    for city, d in _DATA.items()
}


def quarter_from_link(city: str, slug: str) -> str | None:
    """The quarter an Immowelt link names, e.g. "franzosisch-buchholz"."""
    return _LINK_LOOKUP.get(city, {}).get(_link_key(slug))


def official_quarter(city: object, name: object) -> str | None:
    """The quarter of ``city`` that ``name`` means, or None if it isn't one."""
    if not isinstance(city, str) or not isinstance(name, str):
        return None
    return _LOOKUP.get(city, {}).get(_key(name))
