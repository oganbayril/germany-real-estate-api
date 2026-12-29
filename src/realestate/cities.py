"""The cities the project knows how to scrape and show.

One entry per city: our slug (stored in ``listings.city``, used in requests and
``RE_SCRAPE_CITIES``), the display name, and the slug Immowelt uses in its
search URLs (umlauts folded without the "e", spaces as hyphens), and the postal
codes of the city itself. Adding a city is one entry here, verified against a
real sitemap URL, plus its slug in ``RE_SCRAPE_CITIES``. The demo page offers it
once the model has learned from enough of its listings (``RE_MIN_CITY_ROWS``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    slug: str
    name: str
    immowelt_slug: str
    postcodes: tuple[tuple[str, str], ...]  # inclusive ranges


CITIES: dict[str, City] = {
    c.slug: c
    for c in [
        City("berlin", "Berlin", "berlin", (("10115", "14199"),)),
        City("hamburg", "Hamburg", "hamburg", (("20095", "22769"),)),
        City("muenchen", "München", "munchen", (("80331", "81929"),)),
        City("koeln", "Köln", "koln", (("50667", "51149"),)),
        City("leipzig", "Leipzig", "leipzig", (("04103", "04357"),)),
        # added 2026-10-29; Immowelt slugs checked against its sitemap that day
        City(
            "frankfurt",
            "Frankfurt am Main",
            "frankfurt-am-main",
            (("60306", "60599"), ("65929", "65936")),
        ),
        City("stuttgart", "Stuttgart", "stuttgart", (("70173", "70629"),)),
        City("duesseldorf", "Düsseldorf", "dusseldorf", (("40210", "40629"),)),
        City("dresden", "Dresden", "dresden", (("01067", "01328"), ("01465", "01465"))),
        City("hannover", "Hannover", "hannover", (("30159", "30669"),)),
    ]
}


def city_name(slug: str) -> str:
    city = CITIES.get(slug)
    return city.name if city else slug.title()


def is_outside(city: str, district: object, postal_code: object) -> bool:
    """Whether a listing found under ``city`` is really in another town, such as
    Markkleeberg (04416) under Leipzig.

    Needs both signs: a postal code outside the city's, and an address naming
    some other place. ``district`` is empty when the address names the city
    itself, and then a postal code that doesn't fit is a typing mistake.
    """
    known = CITIES.get(city)
    if known is None or not isinstance(district, str) or not district:
        return False
    code = str(postal_code)
    if len(code) != 5 or not code.isdecimal():
        return False
    return not any(low <= code <= high for low, high in known.postcodes)


_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def fold(text: str) -> str:
    """Lower-case with umlauts spelled out: "München" -> "muenchen"."""
    return text.strip().lower().translate(_UMLAUTS)


# every spelling a request may reasonably use -> our slug
_SPELLINGS = {
    spelling: c.slug
    for c in CITIES.values()
    for spelling in (c.slug, fold(c.name), fold(c.name).replace(" ", "-"), c.immowelt_slug)
}


def resolve_city(text: str) -> str | None:
    """Our slug for a city as a person might write it ("Berlin", "München",
    "Muenchen", "Frankfurt am Main"), or None if it isn't one we know."""
    return _SPELLINGS.get(fold(text))
