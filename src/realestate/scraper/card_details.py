"""Facts about a flat beyond price and size, read off an Immowelt results card.

Three sources, most reliable first:

1. the search page the card was on: most of our searches are filtered ("with
   balcony", "built up to 1949"), so Immowelt itself vouches for the feature;
2. the headline, e.g. "Penthouse zum Kauf - Erstbezug · provisionsfrei";
3. the description snippet, cut off after ~200 characters, for the building
   year, rented out or vacant, and renovation state.

Only derived facts leave this module. The snippet is the advertiser's own text
and can contain names and phone numbers, so it is never stored.

A key is present only when a source actually says something: a card that doesn't
mention a balcony is *unknown*, not "no balcony". Leaving the key out also means
a later sighting can't wipe what an earlier one established.
"""

from __future__ import annotations

import re
from typing import Any

# search-URL path segment -> the listing field it vouches for
_FILTER_FIELDS = {
    "balkon-terrasse": "has_balcony",
    "mit-garten": "has_garden",
    "mit-parkplatz": "has_parking",
    "behindertengerecht": "is_barrier_free",
    "ohne-provision": "commission_free",
    "jahr--1949": "built_before_1950",
}

_PROPERTY_TYPES = {"penthouse": "penthouse", "loft": "loft", "maisonette": "maisonette"}

_NEEDS_WORK_RE = re.compile(
    r"(?:sanierungs|renovierungs|modernisierungs)bedürftig|\bunsaniert|\bunrenoviert", re.I
)
_RENOVATED_RE = re.compile(
    r"\b(?:kern|voll|komplett|frisch)?(?:saniert|renoviert|modernisiert)", re.I
)

_YEAR = r"(1[89]\d\d|20\d\d)"
_YEAR_RES = (
    re.compile(rf"(?<!heizung )\bBaujahr:?\s+{_YEAR}\b", re.I),
    # "Mehrfamilienhauses aus dem Jahr 1906", but not "Heizung aus dem Jahr 2015"
    re.compile(
        rf"(?:h[aä]us\w*|gebäude\w*|villa|altbaus?|wohnanlage)\s+aus dem Jahre?\s+{_YEAR}\b", re.I
    ),
    re.compile(rf"\b{_YEAR}\s+(?:errichtet|erbaut|gebaut|fertiggestellt)", re.I),
)

_VACANT_RE = re.compile(
    r"\bfrei ab sofort|\bbezugsfrei|\bleerstehend|\bunvermietet|\bnicht vermietet", re.I
)
_RENTED_RE = re.compile(r"\bvermietet(?:e[nrs]?)?\b(?!\s+werden)", re.I)


def card_details(
    *, search_url: str, headline: str | None, keyfacts: str | None, snippet: str | None
) -> dict[str, Any]:
    """Listing fields this card supports; unknown ones are left out."""
    headline, keyfacts, snippet = headline or "", keyfacts or "", snippet or ""
    segments = set(search_url.split("/"))
    out: dict[str, Any] = {f: True for seg, f in _FILTER_FIELDS.items() if seg in segments}

    if "provisionsfrei" in headline.lower():
        out["commission_free"] = True
    if condition := _condition(headline, snippet):
        out["condition"] = condition
    year = _year_built(snippet)
    # a year that contradicts the search filter belongs to something else
    if year and not (year >= 1950 and out.get("built_before_1950")):
        out["year_built"] = year
        out["built_before_1950"] = year < 1950
    rented = _is_rented(f"{keyfacts} {snippet}")
    if rented is not None:
        out["is_rented"] = rented
    return out


def property_type(headline: str | None) -> str:
    """From the headline's first word; every search we fetch is for flats."""
    words = (headline or "").lower().split()
    return _PROPERTY_TYPES.get(words[0], "apartment") if words else "apartment"


def parse_floor(keyfacts: str | None) -> tuple[int | None, int | None]:
    """``(floor, floors in the building)``; ground floor is 0, basement -1.

    Immowelt writes it as "3. Geschoss", "Geschoss 2/5", "Geschoss EG/3", "EG",
    or, with only the building known, "4 Geschosse".
    """
    text = keyfacts or ""
    if m := re.search(r"\bGeschoss\s+(-?\d+|EG|UG)(?:\s*/\s*(\d+))?", text):
        return _floor_number(m.group(1)), int(m.group(2)) if m.group(2) else None
    if m := re.search(r"(\d+)\.\s*(?:OG|Geschoss|Obergeschoss)", text, re.I):
        return int(m.group(1)), None
    if m := re.search(r"\b(EG|UG)\b", text):
        return _floor_number(m.group(1)), None
    m = re.search(r"\b(\d+)\s+Geschosse\b", text)
    return None, int(m.group(1)) if m else None


def _floor_number(token: str) -> int:
    return {"EG": 0, "UG": -1}[token] if token in ("EG", "UG") else int(token)


def _condition(headline: str, snippet: str) -> str | None:
    if "Erstbezug" in headline:
        return "first_occupancy"
    if "Neubau" in headline:
        return "new_build"
    if _NEEDS_WORK_RE.search(snippet):
        return "needs_renovation"
    if _RENOVATED_RE.search(snippet):
        return "renovated"
    return None


def _year_built(snippet: str) -> int | None:
    for pattern in _YEAR_RES:
        if m := pattern.search(snippet):
            return int(m.group(1))
    return None


def _is_rented(text: str) -> bool | None:
    if _VACANT_RE.search(text):
        return False
    if _RENTED_RE.search(text):
        return True
    return None
