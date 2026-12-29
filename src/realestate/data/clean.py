"""Load listings from the database and clean them into a training-ready frame.

Cleaning is deliberately conservative: drop rows we cannot model (no price or no
area) or that belong to another town, clip obvious data-entry errors, and
de-duplicate the same flat relisted under several expose ids. Everything here
operates on a plain DataFrame so it can be unit-tested without a database.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from realestate.cities import is_outside
from realestate.db.models import Listing

# Columns pulled from the DB into the raw frame.
LISTING_COLUMNS = (
    "expose_id",
    "city",
    "district",
    "postal_code",
    "price_eur",
    "living_area_sqm",
    "rooms",
    "floor",
    "energy_efficiency_class",
    "property_type",
    "condition",
    "is_rented",
    "address",
    "first_seen_at",
)


@dataclass(frozen=True)
class CleanBounds:
    """Inclusive bounds; rows outside any of these are dropped."""

    price_eur: tuple[float, float] = (20_000.0, 5_000_000.0)
    living_area_sqm: tuple[float, float] = (15.0, 400.0)
    price_per_sqm: tuple[float, float] = (500.0, 25_000.0)
    rooms: tuple[float, float] = (1.0, 12.0)
    floor: tuple[float, float] = (-2.0, 40.0)  # basement flats are -1


DEFAULT_BOUNDS = CleanBounds()


def load_listings(session: Session) -> pd.DataFrame:
    """Read every listing into a DataFrame (one row per expose), oldest first.

    No "active only" filter: a scrape samples a slice of the search pages, so a
    listing missing from recent runs can't be told apart from one that simply
    wasn't sampled (only ~30% of listings are ever seen twice). Every listing
    is a real asking price from when it was seen.

    Oldest first, so de-duplication in ``clean`` keeps a flat's first listing.
    """
    stmt = select(*(getattr(Listing, name) for name in LISTING_COLUMNS)).order_by(
        Listing.first_seen_at, Listing.id
    )
    rows = session.execute(stmt).all()
    return pd.DataFrame(rows, columns=list(LISTING_COLUMNS))


def clean(df: pd.DataFrame, *, bounds: CleanBounds = DEFAULT_BOUNDS) -> pd.DataFrame:
    """Return a cleaned copy of ``df``: required fields present, outliers clipped out."""
    out = df.copy()

    # 1. must have a target and the single strongest predictor
    out = out.dropna(subset=["price_eur", "living_area_sqm"])
    out = out[(out["price_eur"] > 0) & (out["living_area_sqm"] > 0)]

    # 2. another town: until late December 2026 the scraper also followed search
    # links for the counties around Leipzig and München
    if {"city", "district", "postal_code"} <= set(out.columns):
        places = zip(out["city"], out["district"], out["postal_code"], strict=True)
        out = out[[not is_outside(*place) for place in places]]

    # 3. derived sanity column
    out["price_per_sqm"] = out["price_eur"] / out["living_area_sqm"]

    # 4. range filters (a missing optional value is kept; only real outliers drop)
    out = _within(out, "price_eur", bounds.price_eur)
    out = _within(out, "living_area_sqm", bounds.living_area_sqm)
    out = _within(out, "price_per_sqm", bounds.price_per_sqm)
    out = _within(out, "rooms", bounds.rooms, keep_na=True)
    out = _within(out, "floor", bounds.floor, keep_na=True)

    # 5. same flat listed more than once at the same price -> keep the first
    # listing (a relisting at a *new* price stays: training keeps such twins on
    # one side of the hold-out instead, see train.listing_groups)
    out = out.drop_duplicates(subset=["address", "price_eur", "living_area_sqm"], keep="first")

    return out.reset_index(drop=True)


def _within(
    df: pd.DataFrame, column: str, bounds: tuple[float, float], *, keep_na: bool = False
) -> pd.DataFrame:
    lo, hi = bounds
    in_range = df[column].between(lo, hi)
    if keep_na:
        in_range = in_range | df[column].isna()
    return df[in_range]
