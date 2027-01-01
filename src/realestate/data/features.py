"""Turn cleaned listing rows into a model-ready feature frame.

This module fits nothing and touches no database: it is a pure transform so the
training job and the prediction API run the *exact same* feature code. Encoding
of the categorical columns and model fitting happen in ``realestate.model``.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from realestate.cities import city_name, fold
from realestate.data.quarters import official_quarter

TARGET = "price_log"

NUMERIC_FEATURES = [
    "living_area_sqm",
    "rooms",
    "floor",
    "area_per_room",
    "energy_class_ordinal",
]
FLAG_FEATURES = [
    "floor_missing",
    "rooms_missing",
    "energy_class_missing",
]
CATEGORICAL_FEATURES = [
    "city",
    "district",
    "quarter",
    "postal_prefix",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + FLAG_FEATURES + CATEGORICAL_FEATURES

# What some result cards say beyond that (scraper/card_details.py). Always
# computed, but a model only uses them once a retrain has shown they help
# (model/train.py, choose_card_facts). Missing means "not mentioned".
CARD_FACT_FEATURES = ["condition_ordinal", "is_rented"]

# Worst -> best. A first occupancy is a new build or as good as one.
_CONDITION_ORDINAL = {
    "needs_renovation": 0,
    "renovated": 1,
    "new_build": 2,
    "first_occupancy": 2,
}

# Energy certificate classes, worst -> best. Missing -> NaN + a flag.
ENERGY_CLASSES = ["H", "G", "F", "E", "D", "C", "B", "A", "A+"]
_ENERGY_ORDINAL = {cls: i for i, cls in enumerate(ENERGY_CLASSES)}


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new frame with exactly ``FEATURE_COLUMNS`` + ``CARD_FACT_FEATURES``
    (+ ``TARGET`` if price is present)."""
    out = pd.DataFrame(index=df.index)

    area = _numeric(df, "living_area_sqm")
    rooms = _numeric(df, "rooms")
    floor = _numeric(df, "floor")

    out["living_area_sqm"] = area
    out["rooms"] = rooms
    out["floor"] = floor
    out["area_per_room"] = area / rooms.where(rooms > 0)

    energy = df.get("energy_efficiency_class")
    energy = energy if energy is not None else pd.Series(index=df.index, dtype="object")
    out["energy_class_ordinal"] = energy.map(_ENERGY_ORDINAL).astype("float64")

    out["floor_missing"] = floor.isna().astype("int8")
    out["rooms_missing"] = rooms.isna().astype("int8")
    out["energy_class_missing"] = out["energy_class_ordinal"].isna().astype("int8")

    out["city"] = _as_category(df.get("city"), df.index)
    out["district"] = _as_category(df.get("district"), df.index)
    out["quarter"] = _as_category(_resolve_quarter(df), df.index)
    out["postal_prefix"] = _as_category(_postal_prefix(df.get("postal_code"), df.index), df.index)

    out["condition_ordinal"] = _mapped(df, "condition", _CONDITION_ORDINAL)
    out["is_rented"] = _mapped(df, "is_rented", {True: 1, False: 0})

    if "price_eur" in df.columns:
        price = pd.to_numeric(df["price_eur"], errors="coerce")
        out[TARGET] = np.log(price.where(price > 0))

    return out


def target_to_price(y_log: np.ndarray | pd.Series) -> np.ndarray:
    """Inverse of the log target: model output -> euros."""
    return np.exp(np.asarray(y_log, dtype="float64"))


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _mapped(df: pd.DataFrame, column: str, codes: dict) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return df[column].astype("object").map(codes).astype("float64")


def _as_category(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        series = pd.Series(index=index, dtype="object")
    return series.astype("object").where(series.notna(), None).astype("category")


def _postal_prefix(series: pd.Series | None, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(index=index, dtype="object")
    return series.astype("string").str.replace(r"\D", "", regex=True).str[:3].replace("", pd.NA)


def _resolve_quarter(df: pd.DataFrame) -> pd.Series:
    """Use an explicit ``quarter`` column when given one (the API path); otherwise
    parse it out of ``address`` (the training path)."""
    parsed = _quarter(df)
    if "quarter" in df.columns:
        explicit = df["quarter"].astype("object")
        return explicit.where(explicit.notna() & (explicit != ""), parsed)
    return parsed


def is_city_name(name: object, city: str) -> bool:
    """Whether ``name`` is just the city itself ("Köln" for city ``koeln``,
    "Frankfurt am Main" for ``frankfurt``).

    Some immowelt addresses are "Quarter, City (plz)" with no district segment,
    so the parsed "district" comes out as the city name -- which says nothing
    the ``city`` column doesn't, and shouldn't show up as a district choice.
    """
    if not isinstance(name, str):
        return False
    return fold(name) in (fold(city), fold(city_name(city)))


# "(10553)" closing an address; sellers also type "(2258)" or "(04275 )"
_POSTCODE_RE = re.compile(r"\s*\((\s*\d[\d\s]*)\)\s*$")


def split_postcode(address: str) -> tuple[str, str | None]:
    """An address without its closing "(plz)", and the postal code.

    A mistyped one is taken off too, so it doesn't end up in the place name,
    but only five digits count as a postal code.
    """
    match = _POSTCODE_RE.search(address)
    if match is None:
        return address.strip(), None
    digits = re.sub(r"\s", "", match.group(1))
    return address[: match.start()].strip(), digits if len(digits) == 5 else None


def quarter_from_address(value: object, city: object) -> str | None:
    """Ortsteil from an address like "Street 1, Moabit, Mitte (10553)" -> "Moabit".

    The address is ``[street,] quarter, district (plz)``. The quarter is the
    second-to-last comma segment once the "(plz)" tail is removed; if there is
    only one segment (just the district), there is no quarter. Nor is there when
    what stands there isn't a quarter of ``city``: sellers leave it out ("Street
    13, Berlin (13357)") or write something else. Public because the API's
    /locations endpoint reuses it to list real quarters for the demo page's
    dropdown -- same parsing the model was actually trained on.
    """
    if not isinstance(value, str):
        return None
    head, _ = split_postcode(value)
    parts = [p.strip() for p in head.split(",") if p.strip()]
    return official_quarter(city, parts[-2]) if len(parts) >= 2 else None


def _quarter(df: pd.DataFrame) -> pd.Series:
    if "address" not in df.columns or "city" not in df.columns:
        return pd.Series(index=df.index, dtype="object")
    quarters = [quarter_from_address(a, c) for a, c in zip(df["address"], df["city"], strict=True)]
    return pd.Series(quarters, index=df.index, dtype="object")
