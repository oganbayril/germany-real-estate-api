"""Cleaning and feature-engineering transforms (synthetic frames, no DB)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from realestate.cities import CITIES, is_outside
from realestate.data.clean import DEFAULT_BOUNDS, LISTING_COLUMNS, clean
from realestate.data.features import (
    CARD_FACT_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    TARGET,
    build_feature_frame,
    is_city_name,
    quarter_from_address,
    target_to_price,
)
from realestate.data.quarters import QUARTERS, official_quarter, quarter_from_link


def _raw(**over: object) -> dict[str, object]:
    base = {
        "expose_id": "e1",
        "city": "berlin",
        "district": "Mitte",
        "postal_code": "10115",
        "price_eur": 400_000.0,
        "living_area_sqm": 80.0,
        "rooms": 3.0,
        "floor": 2.0,
        "energy_efficiency_class": "C",
        "property_type": "apartment",
        "address": "Some Street 1, Mitte",
        "listing_status": "active",
    }
    base.update(over)
    return base


# -- clean --------------------------------------------------------------
def test_clean_drops_rows_without_price_or_area() -> None:
    df = pd.DataFrame(
        [
            _raw(),
            _raw(expose_id="e2", price_eur=None),
            _raw(expose_id="e3", living_area_sqm=None),
        ]
    )
    assert list(clean(df)["expose_id"]) == ["e1"]


def test_clean_removes_price_and_ppsqm_outliers() -> None:
    df = pd.DataFrame(
        [
            _raw(expose_id="ok"),
            _raw(expose_id="too_cheap", price_eur=5_000.0),
            _raw(expose_id="ppsqm_absurd", price_eur=4_000_000.0, living_area_sqm=40.0),
        ]
    )
    assert set(clean(df)["expose_id"]) == {"ok"}


def test_clean_keeps_rows_with_missing_optional_fields() -> None:
    df = pd.DataFrame([_raw(floor=None, rooms=None, energy_efficiency_class=None)])
    cleaned = clean(df)
    assert len(cleaned) == 1
    assert pd.isna(cleaned.loc[0, "floor"])


def test_clean_drops_other_towns_but_not_mistyped_postcodes() -> None:
    def leipzig(expose_id: str, address: str, district: str | None, code: str | None) -> dict:
        return _raw(
            expose_id=expose_id,
            city="leipzig",
            address=address,
            district=district,
            postal_code=code,
        )

    df = pd.DataFrame(
        [
            leipzig("city", "Gohlis-Mitte, Leipzig (04155)", None, "04155"),
            leipzig("city-district", "Gohlis-Mitte, Nord (04157)", "Nord", "04157"),
            leipzig("town", "Markkleeberg, Markkleeberg (04416)", "Markkleeberg", "04416"),
            # the address says Leipzig, so the postal code is the mistake
            leipzig("typo", "Connewitz, Leipzig (04727)", None, "04727"),
            leipzig("no-code", "Zentrum, Mitte", "Mitte", None),
        ]
    )
    assert list(clean(df)["expose_id"]) == ["city", "city-district", "typo", "no-code"]


def test_every_city_has_well_formed_postcodes() -> None:
    for city in CITIES.values():
        assert city.postcodes
        for low, high in city.postcodes:
            assert len(low) == len(high) == 5 and low <= high
            assert not is_outside(city.slug, "Somewhere", low)
            assert not is_outside(city.slug, "Somewhere", high)
        assert is_outside(city.slug, "Somewhere", "99999")
    assert not is_outside("atlantis", "Somewhere", "99999")  # a city we know nothing about


def test_clean_dedupes_same_flat() -> None:
    df = pd.DataFrame([_raw(expose_id="a"), _raw(expose_id="b")])  # same address/price/area
    assert len(clean(df)) == 1


def test_clean_adds_price_per_sqm() -> None:
    cleaned = clean(pd.DataFrame([_raw()]))
    assert cleaned.loc[0, "price_per_sqm"] == pytest.approx(5000.0)


def test_default_bounds_are_sane() -> None:
    assert DEFAULT_BOUNDS.price_eur[0] < DEFAULT_BOUNDS.price_eur[1]


# -- features ---------------------------------------------------------
def test_feature_frame_has_exact_contract() -> None:
    out = build_feature_frame(pd.DataFrame([_raw()]))
    assert list(out.columns) == [*FEATURE_COLUMNS, *CARD_FACT_FEATURES, TARGET]
    for col in CATEGORICAL_FEATURES:
        assert isinstance(out[col].dtype, pd.CategoricalDtype)


def test_feature_engineering_values() -> None:
    out = build_feature_frame(pd.DataFrame([_raw(living_area_sqm=90.0, rooms=3.0, floor=4.0)]))
    row = out.iloc[0]
    assert row["area_per_room"] == pytest.approx(30.0)
    assert row["energy_class_ordinal"] == 5  # C in H..A+ order
    assert row["floor_missing"] == 0
    assert row["price_log"] == pytest.approx(np.log(_raw()["price_eur"]))


def test_missing_floor_and_energy_set_flags() -> None:
    out = build_feature_frame(pd.DataFrame([_raw(floor=None, energy_efficiency_class=None)]))
    row = out.iloc[0]
    assert row["floor_missing"] == 1
    assert row["energy_class_missing"] == 1
    assert pd.isna(row["energy_class_ordinal"])


def test_postal_prefix_derived() -> None:
    out = build_feature_frame(pd.DataFrame([_raw(postal_code="10437")]))
    assert out.iloc[0]["postal_prefix"] == "104"


def test_quarter_extracted_from_address() -> None:
    df = pd.DataFrame(
        [
            _raw(address="Berlichingenstraße 15, Moabit, Mitte (10553)"),
            _raw(address="Winterhude, Nord (22299)", city="hamburg"),
            _raw(address="Mitte (10559)"),
        ]
    )
    out = build_feature_frame(df)
    assert out["quarter"].tolist()[:2] == ["Moabit", "Winterhude"]
    assert pd.isna(out["quarter"].iloc[2])


def test_quarter_from_address_direct() -> None:
    """The scalar helper the API's /locations endpoint reuses for its dropdown."""
    address = "Berlichingenstraße 15, Moabit, Mitte (10553)"
    assert quarter_from_address(address, "berlin") == "Moabit"
    assert quarter_from_address(address, "hamburg") is None  # no Moabit there
    assert quarter_from_address("Mitte (10559)", "berlin") is None
    assert quarter_from_address(None, "berlin") is None
    assert quarter_from_address(42, "berlin") is None


@pytest.mark.parametrize(
    ("city", "address", "expected"),
    [
        # no quarter given: a street, or the seller's own words, in its place
        ("berlin", "Musterstraße 13, Berlin (13357)", None),
        ("berlin", "Anschrift auf Anfrage, Unter den Linden, Mitte (14055)", None),
        # Immowelt's other names for a quarter
        ("frankfurt", "Kalbach, Frankfurt am Main (60437)", "Kalbach-Riedberg"),
        ("frankfurt", "Kalbach-Riedberg, Frankfurt am Main (60438)", "Kalbach-Riedberg"),
        ("berlin", "Karolinenhof, Berlin (12527)", "Schmöckwitz"),
        ("dresden", "Pappritz, Dresden (01328)", "Gönnsdorf/Pappritz"),
        # the same name is a quarter of one city and not of another
        ("dresden", "Gohlis, Dresden (01156)", "Cossebaude/Mobschatz/Oberwartha"),
        ("leipzig", "Gohlis, Leipzig (04155)", None),  # Gohlis-Nord, -Mitte or -Süd
        # spelling
        ("koeln", "Neustadt/Nord, Köln (50670)", "Neustadt-Nord"),
        ("hannover", "Groß-Buchholz, Hannover (30655)", "Groß Buchholz"),
    ],
)
def test_only_real_quarters_count(city: str, address: str, expected: str | None) -> None:
    assert quarter_from_address(address, city) == expected


def test_every_city_has_its_quarters() -> None:
    assert set(QUARTERS) == set(CITIES)
    for city, names in QUARTERS.items():
        assert len(names) >= 25
        # no two entries for one quarter, and each name finds itself
        assert [official_quarter(city, name) for name in names] == list(names)


@pytest.mark.parametrize(
    ("city", "slug", "quarter"),
    [
        ("berlin", "franzosisch-buchholz", "Französisch Buchholz"),
        ("berlin", "weissensee", "Weißensee"),
        ("dresden", "hosterwitz-pillnitz", "Hosterwitz/Pillnitz"),
        ("frankfurt", "kalbach", "Kalbach-Riedberg"),  # one of its other names
        ("berlin", "treptow-kopenick", None),  # a borough
        ("hamburg", "weissensee", None),  # another city's
    ],
)
def test_quarter_from_link(city: str, slug: str, quarter: str | None) -> None:
    assert quarter_from_link(city, slug) == quarter


def test_single_row_inference_path_has_no_target() -> None:
    # API sends a record with no price
    payload = {k: v for k, v in _raw().items() if k != "price_eur"}
    out = build_feature_frame(pd.DataFrame([payload]))
    assert TARGET not in out.columns
    assert list(out.columns) == [*FEATURE_COLUMNS, *CARD_FACT_FEATURES]


def test_card_facts_keep_not_mentioned_apart_from_no() -> None:
    df = pd.DataFrame(
        [
            _raw(condition="needs_renovation", is_rented=True),
            _raw(condition="first_occupancy", is_rented=False),
            _raw(condition=None, is_rented=None),
        ]
    )
    out = build_feature_frame(df)
    assert out["condition_ordinal"].tolist()[:2] == [0, 2]
    assert out["is_rented"].tolist()[:2] == [1, 0]
    assert out[CARD_FACT_FEATURES].iloc[2].isna().all()


def test_card_facts_are_loaded_from_the_database() -> None:
    assert {"condition", "is_rented"} <= set(LISTING_COLUMNS)


def test_target_round_trip() -> None:
    prices = np.array([150_000.0, 640_000.0])
    assert target_to_price(np.log(prices)) == pytest.approx(prices)


@pytest.mark.parametrize(
    ("name", "city", "expected"),
    [
        ("Berlin", "berlin", True),
        ("Köln", "koeln", True),
        (" München ", "muenchen", True),
        ("Mitte", "berlin", False),
        ("Hamburg-Nord", "hamburg", False),
        ("Frankfurt am Main", "frankfurt", True),  # the slug is only "frankfurt"
        ("Frankfurt", "frankfurt", True),
        ("Frankfurter Berg", "frankfurt", False),
        ("Potsdam", "potsdam", True),  # a city we don't know
        (None, "berlin", False),
    ],
)
def test_is_city_name(name: object, city: str, expected: bool) -> None:
    assert is_city_name(name, city) is expected
