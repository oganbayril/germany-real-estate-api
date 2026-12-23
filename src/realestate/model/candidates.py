"""The model types the weekly retrain chooses between.

Every candidate gets the same inputs and the same treatment of missing location
detail: unknown *and* missing location values become NaN, so a model that
handles NaN natively (all the tree models here) learns one "missing" branch from
the location-dropout rows. An unseen postal code then prices like no postal
code. Linear regression can't take NaN, so it imputes -- it is the floor the
tree models should clearly beat, not a serious contender.

How location reaches the model differs:

- by default the location columns are ordinal-encoded: each district / quarter /
  postal prefix becomes an arbitrary integer, and the trees have to carve
  neighbourhoods out of code ranges;
- XGBoost instead gets them as categories (``native_categories``) and splits on
  sets of districts directly, and learns log(EUR/m2) rather than log(EUR)
  (``per_sqm``): location mostly sets the rate, and size multiplies it in.
  Tested in Dec 2026 on 5,161 listings over three splits: error on located
  listings 15.2 % -> 12.9 % median APE, city-only unchanged (~18.5 %).

Adding a candidate is one entry in ``CANDIDATES``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

from realestate.data.features import CATEGORICAL_FEATURES

XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "n_jobs": -1,
    "random_state": 42,
}


class CategoryCaster(TransformerMixin, BaseEstimator):
    """Location columns as pandas categories, fixed to the values seen in fit,
    for a model that splits on categories itself. A value not seen in fit
    becomes missing -- the same fallback as the ordinal path."""

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> CategoryCaster:  # noqa: N803 (sklearn API)
        self.categories_ = {
            col: sorted(X[col].dropna().astype(str).unique()) for col in self.columns
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        out = X.copy()
        for col in self.columns:
            known = self.categories_[col]
            values = out[col].astype("object")
            values = values.where(values.isna(), values.astype(str))
            out[col] = pd.Categorical(values.where(values.isin(known)), categories=known)
        return out


class PerSqmRegressor(RegressorMixin, BaseEstimator):
    """Fit ``estimator`` on log(EUR/m2), return log(EUR).

    The pipeline's target stays log price, so metrics, the registry and the API
    see no difference. Needs ``living_area_sqm`` in X (cleaning drops listings
    without one, and the API requires it).
    """

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> PerSqmRegressor:  # noqa: N803
        self.estimator_ = clone(self.estimator).fit(X, np.asarray(y) - _log_area(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
        return self.estimator_.predict(X) + _log_area(X)


def _log_area(X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    return np.log(X["living_area_sqm"].to_numpy(dtype=float))


@dataclass(frozen=True)
class Candidate:
    name: str  # stable id, stored in artifact metadata
    label: str  # human-readable, for reports and the technical model card
    make_estimator: Callable[[], Any]
    needs_imputation: bool = False
    native_categories: bool = False  # location as categories, not ordinal codes
    per_sqm: bool = False  # learn log(EUR/m2) instead of log(EUR)

    def build(self) -> Pipeline:
        pre: Any
        if self.native_categories:
            pre = CategoryCaster(CATEGORICAL_FEATURES)
        else:
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
                encoded_missing_value=np.nan,
            )
            pre = ColumnTransformer(
                [("cat", encoder, CATEGORICAL_FEATURES)],
                remainder="passthrough",
                verbose_feature_names_out=False,
            )
            pre.set_output(transform="pandas")
        steps: list[tuple[str, Any]] = [("pre", pre)]
        if self.needs_imputation:
            # pandas out, so a per-m2 model after it can still find living_area_sqm
            imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
            steps.append(("impute", imputer))
        model = self.make_estimator()
        steps.append(("model", PerSqmRegressor(model) if self.per_sqm else model))
        return Pipeline(steps)

    def estimator_params(self, pipeline: Pipeline) -> dict[str, Any]:
        """The fitted estimator's own parameters, unwrapped from PerSqmRegressor."""
        model = pipeline.named_steps["model"]
        return getattr(model, "estimator_", model).get_params()


CANDIDATES: dict[str, Candidate] = {
    c.name: c
    for c in [
        Candidate(
            "xgboost",
            "XGBoost",
            lambda: XGBRegressor(**XGB_PARAMS, enable_categorical=True, tree_method="hist"),
            native_categories=True,
            per_sqm=True,
        ),
        Candidate(
            "hist_gradient_boosting",
            "HistGradientBoosting",
            lambda: HistGradientBoostingRegressor(max_depth=5, random_state=42),
        ),
        Candidate(
            "random_forest",
            "Random forest",
            lambda: RandomForestRegressor(
                n_estimators=300, max_depth=12, random_state=42, n_jobs=-1
            ),
        ),
        Candidate(
            "linear_regression", "Linear regression", LinearRegression, needs_imputation=True
        ),
    ]
}

# What artifacts trained before automatic selection were (metadata had no
# "model_type"), and what a fresh deployment starts from.
DEFAULT_MODEL = "xgboost"
