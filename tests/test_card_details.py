"""Facts read off a results card. Wording is taken from real cards (Dec 2026)."""

from __future__ import annotations

import pytest

from realestate.scraper.card_details import card_details, parse_floor, property_type

PLAIN = "https://www.immowelt.de/suche/kaufen/wohnung/zimmer-3/berlin/berlin-10115/x"


def _details(
    *, url: str = PLAIN, headline: str = "Wohnung zum Kauf", keyfacts: str = "", snippet: str = ""
) -> dict:
    return card_details(search_url=url, headline=headline, keyfacts=keyfacts, snippet=snippet)


@pytest.mark.parametrize(
    ("keyfacts", "expected"),
    [
        ("3 Zimmer · 63 m² · 3. Geschoss", (3, None)),
        ("3 Zimmer · 107,3 m² · Geschoss 1/4", (1, 4)),
        ("3 Zimmer · 85,4 m² · Geschoss EG/6", (0, 6)),
        ("1 Zimmer · 56,7 m² · EG", (0, None)),
        ("3 Zimmer · 117,5 m² · UG", (-1, None)),
        ("3 Zimmer · 75 m² · Geschoss -1/5", (-1, 5)),
        ("4 Zimmer · 126,7 m² · 3 Geschosse", (None, 3)),
        ("2 Zimmer · 45 m² · frei ab 01.02.2027", (None, None)),
        (None, (None, None)),
    ],
)
def test_parse_floor(keyfacts: str | None, expected: tuple) -> None:
    assert parse_floor(keyfacts) == expected


@pytest.mark.parametrize(
    ("segment", "field"),
    [
        ("balkon-terrasse", "has_balcony"),
        ("mit-garten", "has_garden"),
        ("mit-parkplatz", "has_parking"),
        ("behindertengerecht", "is_barrier_free"),
        ("ohne-provision", "commission_free"),
        ("jahr--1949", "built_before_1950"),
    ],
)
def test_filtered_search_vouches_for_the_feature(segment: str, field: str) -> None:
    assert _details(url=PLAIN.replace("zimmer-3", segment)) == {field: True}


def test_a_silent_card_says_nothing_rather_than_no() -> None:
    assert _details() == {}


@pytest.mark.parametrize(
    ("headline", "expected"),
    [
        ("Penthouse zum Kauf - Erstbezug", {"condition": "first_occupancy"}),
        (
            "Wohnung zum Kauf - Neubau · provisionsfrei",
            {"condition": "new_build", "commission_free": True},
        ),
    ],
)
def test_headline_facts(headline: str, expected: dict) -> None:
    assert _details(headline=headline) == expected


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ("Stilvoll sanierte 3-Zimmer-Altbauwohnung mit Stuck", "renovated"),
        ("Diese kernsanierte 2-Zimmer-Wohnung", "renovated"),
        ("Die Wohnung ist renovierungsbedürftig", "needs_renovation"),
        ("Unsanierte Altbauwohnung mit Potenzial", "needs_renovation"),
        ("Charmante und gepflegte Etagenwohnung", None),
        # work still to be done
        ("Die Wohnung muss renoviert werden.", "needs_renovation"),
        ("Das Bad sollte saniert werden", "needs_renovation"),
        ("Altbau, der saniert und modernisiert werden muss", "needs_renovation"),
        ("Muss saniert, renoviert und modernisiert werden.", "needs_renovation"),
        ("Die Wohnung wurde bisher nicht renoviert", "needs_renovation"),
        ("Haus 2015 saniert. Die Wohnung muss renoviert werden.", "needs_renovation"),
        ("Die Wohnung in ruhiger Lage muss renoviert wer...", "needs_renovation"),  # cut off
        # work that may never happen, or is half done: not a fact either way
        ("Kann nach Ihren Wünschen modernisiert werden", None),
        ("Das Haus soll 2028 saniert werden", None),
        ("Das Haus ist nicht vollständig saniert", None),
        # nothing left to do
        ("Sanierte Wohnung, muss nicht renoviert werden", "renovated"),
        ("Frisch renoviert und kann sofort bezogen werden", "renovated"),
        ("Wurde nicht nur renoviert, sondern neu geplant", "renovated"),
        ("2020 saniert. Das müssen Sie gesehen haben!", "renovated"),
        ("Sehr gepflegt und nicht renovierungsbedürftig", None),
    ],
)
def test_condition_from_snippet(snippet: str, expected: str | None) -> None:
    assert _details(snippet=snippet).get("condition") == expected


@pytest.mark.parametrize(
    ("snippet", "year"),
    [
        ("eines repräsentativen Mehrfamilienhauses aus dem Jahr 1906 im Viertel", 1906),
        ("in einem Altbau aus dem Baujahr 1895", 1895),
        ("eines im Jahr 1965 errichteten Mehrfamilienhauses", 1965),
        ("Das gepflegte Rotklinkergebäude aus dem Jahr 1981", 1981),
        # years that are not the building's
        ("Heizung aus dem Jahr 2015", None),
        ("in den Jahren 2017-2019 sanierte Loftwohnung im 1982 ausgebauten Dach", None),
    ],
)
def test_year_built_from_snippet(snippet: str, year: int | None) -> None:
    out = _details(snippet=snippet)
    assert out.get("year_built") == year
    assert out.get("built_before_1950") == (None if year is None else year < 1950)


def test_search_filter_outranks_a_year_in_the_text() -> None:
    url = PLAIN.replace("zimmer-3", "jahr--1949")
    out = _details(url=url, snippet="Haus aus dem Jahr 1998")
    assert out == {"built_before_1950": True}


@pytest.mark.parametrize(
    ("keyfacts", "snippet", "expected"),
    [
        ("", "Diese vermietete Eigentumswohnung im 3. Obergeschoss", True),
        ("", "Die Wohnung ist langfristig vermietet.", True),
        ("2 Zimmer · 45 m² · frei ab sofort", "", False),
        ("", "Die Wohnung ist unvermietet", False),
        ("", "ist ab sofort bezugsfrei", False),
        ("", "Sie kann auch vermietet werden", None),
        ("", "Die Wohnung ist nicht mehr vermietet", False),
        ("", "Bis 2024 vermietet, jetzt frei", False),
        ("", "Die Wohnung war zuletzt vermietet", None),
        ("", "Bis 31.12.2024 vermietet", None),
        ("", "Sie kann vermietet oder selbst genutzt werden", None),
        ("", "Vermietet, daher nicht bezugsfrei", True),
        ("", "Noch bis 2027 vermietet", True),
        ("", "Das Haus wurde 2019 saniert und ist vermietet", True),
        ("", "Die Wohnung ist vermietet und kann besichtigt werden", True),
        ("", "Seit 2015 zuverlässig vermietet", True),
    ],
)
def test_rented_or_vacant(keyfacts: str, snippet: str, expected: bool | None) -> None:
    assert _details(keyfacts=keyfacts, snippet=snippet).get("is_rented") is expected


@pytest.mark.parametrize(
    ("headline", "expected"),
    [
        ("Penthouse zum Kauf · provisionsfrei", "penthouse"),
        ("Loft zum Kauf", "loft"),
        ("Wohnung zum Kauf", "apartment"),
        (None, "apartment"),
    ],
)
def test_property_type(headline: str | None, expected: str) -> None:
    assert property_type(headline) == expected
