"""Load the trained artifact and score listings.

The API holds one long-lived ``PricePredictor``. Feature construction goes
through the exact same ``build_feature_frame`` used in training, so a prediction
request only needs to supply the raw listing fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import sklearn
import xgboost

from realestate.data.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    build_feature_frame,
    target_to_price,
)
from realestate.model import registry

# feature column -> the request field it comes from
_REQUEST_FIELD = {"district": "district", "quarter": "quarter", "postal_prefix": "postal_code"}
# only some models use these (train.choose_card_facts)
_CARD_FACT_FIELD = {"condition_ordinal": "condition", "is_rented": "is_rented"}


@dataclass(frozen=True)
class Prediction:
    price_eur: float
    price_per_sqm_eur: float | None
    model_version: str


class PricePredictor:
    def __init__(self, artifact: registry.Artifact) -> None:
        self._artifact = artifact

    @classmethod
    def load(cls, version: str | None = None) -> PricePredictor:
        return cls(registry.load(version))

    @property
    def version(self) -> str:
        return self._artifact.version

    @property
    def metrics(self) -> dict:
        return self._artifact.metrics

    @property
    def metadata(self) -> dict:
        return self._artifact.metadata

    # -- what the model knows ---------------------------------------------
    @cached_property
    def known_categories(self) -> dict[str, frozenset[str]]:
        """Per location column, the values the fitted model has seen.

        Anything else reaches the model as missing, so the API can say which
        parts of a request were not used instead of pretending they were.
        """
        pre = self._artifact.pipeline.named_steps.get("pre")
        cats = getattr(pre, "categories_", None)
        if isinstance(cats, dict):  # CategoryCaster (native categories)
            return {col: frozenset(map(str, values)) for col, values in cats.items()}
        encoder = getattr(pre, "named_transformers_", {}).get("cat")
        if encoder is not None:  # ColumnTransformer + OrdinalEncoder
            columns = getattr(encoder, "feature_names_in_", CATEGORICAL_FEATURES)
            return {
                str(col): frozenset(str(v) for v in values if not pd.isna(v))
                for col, values in zip(columns, encoder.categories_, strict=True)
            }
        return {}

    def known_places(self, city: str | None) -> dict[str, frozenset[str]]:
        """Per location column, the places in ``city`` the model has listings from.

        Models trained before this was recorded only know the names, not which
        city they are in, so for them it is the places of every city.
        """
        places = self.metadata.get("places")
        if places is None:
            return {c: v for c, v in self.known_categories.items() if c in _REQUEST_FIELD}
        in_city = places.get(city, {})
        return {col: frozenset(in_city.get(col, ())) for col in _REQUEST_FIELD}

    def has_few_listings(self, city: str, quarter: str | None) -> bool:
        """Whether the model learned from only a listing or two in this quarter.

        Always False for models trained before this was recorded.
        """
        return quarter in self.metadata.get("quarters_with_few", {}).get(city, ())

    @property
    def cities(self) -> frozenset[str]:
        """Cities the model learned from."""
        if "city" in self.known_categories:
            return self.known_categories["city"]
        meta = self.metadata
        return frozenset(meta.get("city_rows") or meta.get("cities") or ())

    @property
    def feature_columns(self) -> list[str]:
        """What this model was fitted on, in order."""
        return self.metadata.get("feature_columns") or FEATURE_COLUMNS

    def unrecognised_fields(self, record: dict) -> list[str]:
        """Request fields this model can't use: a place it has never seen a
        listing in (in that city), or a card fact it wasn't trained on."""
        columns = self.feature_columns
        fields = [f for c, f in _CARD_FACT_FIELD.items() if f in record and c not in columns]
        known = self.known_places(record.get("city"))
        if not known:
            return fields
        feats = build_feature_frame(pd.DataFrame([record]))
        for column, field in _REQUEST_FIELD.items():
            value = feats[column].iloc[0]
            if column in known and not pd.isna(value) and str(value) not in known[column]:
                fields.append(field)
        return fields

    def library_mismatches(self) -> dict[str, tuple[str, str]]:
        """Libraries whose installed major.minor differs from the training run's:
        ``{name: (trained_with, installed)}``."""
        trained = self.metadata.get("versions") or {}
        installed = {"scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__}
        out = {}
        for lib, now in installed.items():
            then = trained.get(lib)
            if then and then.split(".")[:2] != now.split(".")[:2]:
                out[lib] = (then, now)
        return out

    # -- scoring -------------------------------------------------------------
    def predict_prices(self, df: pd.DataFrame) -> np.ndarray:
        feats = build_feature_frame(df)[self.feature_columns]
        return target_to_price(self._artifact.pipeline.predict(feats))

    def predict_one(self, record: dict) -> Prediction:
        price = float(self.predict_prices(pd.DataFrame([record]))[0])
        area = record.get("living_area_sqm")
        ppsqm = round(price / area, 2) if isinstance(area, int | float) and area else None
        return Prediction(
            price_eur=round(price, 2),
            price_per_sqm_eur=ppsqm,
            model_version=self.version,
        )
