"""Request/response models for the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from realestate.cities import fold, resolve_city
from realestate.data.clean import DEFAULT_BOUNDS
from realestate.data.quarters import official_quarter

_AREA_MIN, _AREA_MAX = DEFAULT_BOUNDS.living_area_sqm
_ROOMS_MIN, _ROOMS_MAX = DEFAULT_BOUNDS.rooms
_FLOOR_MIN, _FLOOR_MAX = DEFAULT_BOUNDS.floor

EnergyClass = Literal["A+", "A", "B", "C", "D", "E", "F", "G", "H"]
Condition = Literal["needs_renovation", "renovated", "new_build", "first_occupancy"]


class PredictRequest(BaseModel):
    """Bounds mirror ``data.clean.DEFAULT_BOUNDS`` -- the same range the training
    data itself is cleaned to, so a request can't ask the model to extrapolate
    (or just get messed with) far outside anything it was ever trained on."""

    city: str = Field(
        max_length=100,
        examples=["berlin"],
        description="City slug or name: 'muenchen', 'München' and 'Muenchen' are the same city.",
    )
    living_area_sqm: float = Field(ge=_AREA_MIN, le=_AREA_MAX, examples=[72.0])
    rooms: float | None = Field(default=None, ge=_ROOMS_MIN, le=_ROOMS_MAX, examples=[3.0])
    floor: int | None = Field(default=None, ge=int(_FLOOR_MIN), le=int(_FLOOR_MAX), examples=[2])
    postal_code: str | None = Field(default=None, max_length=10, examples=["10437"])
    district: str | None = Field(default=None, max_length=100, examples=["Pankow"])
    quarter: str | None = Field(default=None, max_length=100, examples=["Prenzlauer Berg"])
    energy_efficiency_class: EnergyClass | None = Field(default=None, examples=["C"])
    condition: Condition | None = Field(
        default=None,
        description="Used once the live model has learned from it; until then it is `ignored`.",
    )
    is_rented: bool | None = Field(
        default=None,
        description="Sold with a tenant in it (true) or vacant (false). Used like `condition`.",
    )

    @field_validator("city", mode="before")
    @classmethod
    def _city_slug(cls, value: object) -> object:
        # "Berlin" and "berlin" must be the same city: an unrecognised spelling
        # used to reach the model as a city it had never seen, and got priced
        # off a branch it never trained (67% higher, in one test).
        if isinstance(value, str):
            return resolve_city(value) or fold(value)
        return value

    @field_validator("energy_efficiency_class", mode="before")
    @classmethod
    def _energy_upper(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("postal_code", "district", "quarter", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @model_validator(mode="after")
    def _quarter_name(self) -> PredictRequest:
        # "Kalbach" and "Kalbach-Riedberg" are the same quarter. A name that
        # isn't a quarter stays, so the answer can say it was ignored.
        self.quarter = official_quarter(self.city, self.quarter) or self.quarter
        return self


class CityLocations(BaseModel):
    name: str = Field(description="Display name, e.g. 'Köln' for city 'koeln'.")
    districts: list[str]
    quarters: list[str]


class PriceRange(BaseModel):
    low_eur: float
    high_eur: float
    level: float = Field(
        description="Share of comparable held-out listings whose asking price fell in a "
        "range this wide, e.g. 0.8."
    )


class PredictResponse(BaseModel):
    predicted_price_eur: float
    predicted_price_per_sqm_eur: float | None
    model_version: str
    price_range: PriceRange | None = Field(
        default=None,
        description=(
            "Where the asking price of a flat like this is likely to be: on "
            "held-out listings, this share of asking prices fell inside a range this wide "
            "around the estimate. Calibrated per amount of detail the request gives."
        ),
    )
    typical_error_pct: float | None = Field(
        description=(
            "Model's hold-out median absolute percentage error, as a rough ± guide: "
            "graded on listings with as much detail as this request (quarter or postal "
            "code, district only, or city only; with or without an energy class). A quarter "
            "the model knows from only one or two listings has its own, higher figure."
        )
    )
    ignored: list[str] = Field(
        default_factory=list,
        description=(
            "Request fields that were not used: a place the model has no listings from (an "
            "unknown district, quarter or postal code; the estimate and its error figures "
            "fall back to the coarser location), or `condition` / `is_rented` while the "
            "live model doesn't use them."
        ),
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None


class ModelInfoResponse(BaseModel):
    version: str
    trained_at: str | None
    n_rows_total: int | None
    feature_columns: list[str]
    cities: list[str]
    city_rows: dict[str, int] = Field(
        default_factory=dict, description="Listings per city the model learned from."
    )
    model_type: str | None = None
    model_label: str | None = Field(
        default=None, description="Model family, chosen automatically at each retrain."
    )
    selection_reason: str | None = None
    holdout_method: str | None = Field(
        default=None,
        description=(
            "What the `holdout*` grades are measured on: 'scrape_day' (every listing, by a "
            "model that saw nothing from the day it was scraped), 'time' (older models: the "
            "newest 20% only), 'group' or 'random'. The `newest*` grades are always the "
            "newest 20%, by a model of the older listings."
        ),
    )
    card_facts: dict | None = Field(
        default=None,
        description=(
            "Whether the model uses condition and rented-out, and the cross-validation "
            "result that decided it. Re-tested at every retrain."
        ),
    )
    metrics: dict


class PriceSummary(BaseModel):
    min: float
    p25: float
    median: float
    p75: float
    max: float


class LastScrape(BaseModel):
    finished_at: str | None
    status: str
    listings_new: int
    exposes_seen: int


class StatsResponse(BaseModel):
    listings_total: int = Field(
        description="Listings in the cities themselves. Flats found under a city but in another "
        "town are left out, as in training; so too in the counts and prices below."
    )
    listings_seen_last_30_days: int = Field(
        description=(
            "Listings a scrape has seen in the last 30 days. Each run samples a slice of "
            "the search pages, so a listing not seen lately may still be on the market."
        )
    )
    by_city: dict[str, int]
    price_eur: PriceSummary | None
    last_scrape: LastScrape | None
