"""Train the price model.

Pipeline: ordinal-encode the (high-cardinality) categorical location columns,
pass the numeric + flag columns straight through, fit a regressor on
``price_log``. Which regressor is chosen each run from ``candidates.CANDIDATES``
(see ``select_model``): every candidate is cross-validated on the training split
only, ranked by city-only error first, and the live model's type is kept unless
another beats it by a clear margin -- so the deployed type doesn't flip on noise.
The newest listings are never used for choosing.

Every scraped listing has a district and postal code, but a request often has
neither (the demo page has no postal-code field). So every fit also sees copies
of its rows with location detail removed, coarsest last -- see
``_with_dropout`` -- and an unseen location value is treated the same
as a missing one: both fall back to what the model knows at the coarser level.
The same goes for floor and energy class, which a visitor often can't fill in.

Metrics are reported in euro terms (predictions are exponentiated back from log
space), in two ways:

- ``holdout*``, the published grades: every listing is priced once by a model
  that saw nothing from the day it was scraped, nor the same flat relisted (see
  ``grading_folds``), once per amount of detail a request can carry. Flats one
  scrape finds in one neighbourhood resemble each other, so splitting listings
  at random reads ~2 points better than a flat nobody has scraped yet gets. The
  residuals also give the price ranges the API quotes (``_price_ranges``).
- ``newest*``, the early warning: a model that learned from the older listings
  only, graded on the newest (see ``split_holdout``). When asking prices move,
  these are listed above or below its estimates (``listed_vs_estimate_pct``).

Choosing the model type uses cross-validation on the older listings only, so
the newest ones take no part in any choice.
The artifact that gets saved is refit on *all* rows.
"""

from __future__ import annotations

import argparse
import logging
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline

from realestate.data.features import (
    CARD_FACT_FEATURES,
    FEATURE_COLUMNS,
    TARGET,
    build_feature_frame,
    target_to_price,
)
from realestate.model import registry
from realestate.model.candidates import CANDIDATES, DEFAULT_MODEL, XGB_PARAMS

__all__ = ["XGB_PARAMS", "build_pipeline", "select_model", "train_model"]

log = logging.getLogger(__name__)


# The newest listings differ from the rest even in a flat market: at six dates
# in Nov-Dec 2026 they were listed 0.5-3.3% below a model of the older ones and
# read up to 2.5 points worse. Past these, the retrain email says to look.
MOVED_PCT = 5.0
MOVED_ERROR_PTS = 4.0

# (positions to fit on, positions to grade) per fold
Folds = list[tuple[np.ndarray, np.ndarray]]


@dataclass
class TrainResult:
    pipeline: Pipeline
    metrics: dict[str, Any]
    metadata: dict[str, Any]


# Location detail a request may leave out, finest first. Each entry is one extra
# copy of the training rows with those columns blanked.
LOCATION_DROPOUT: list[list[str]] = [
    ["postal_prefix"],
    ["postal_prefix", "quarter"],
    ["postal_prefix", "quarter", "district"],
]


# Fewest district-carrying hold-out rows worth publishing an error figure for.
MIN_DISTRICT_ONLY_ROWS = 50

# A quarter with at most this many listings is graded on its own: the model has
# little to go on there. Over four reshuffles of the scrape days (December 2026)
# the typical error was 2.6 points higher with 1-2 listings than with more, and
# no higher from 3 on.
FEW_LISTINGS = 2

# Condition and rented-out are only read off cards since late December 2026, so
# whether they help is decided by each retrain, not assumed: they need this
# many training listings that mention one, must cut the error on those by this
# much, and may not make requests that leave them out worse than this.
MIN_CARD_FACT_ROWS = 1000
CARD_FACT_MIN_GAIN_PTS = 1.0
CARD_FACT_MAX_COST_PTS = 0.5

# The price range quoted with every estimate: this share of held-out asking
# prices fell inside it.
RANGE_LEVEL = 0.8


def listing_groups(df: pd.DataFrame) -> pd.Series:
    """One label per flat: city, address and size rounded to 1 m2.

    The same flat relisted under a new expose id (often at a new price) gets
    the same label, so it can't sit on both sides of a split and flatter the
    hold-out. Two different flats of the same size in the same quarter share a
    label too (addresses are often only "Quarter, City (plz)"), which only
    keeps them together -- harmless.
    """
    fallback = df["expose_id"] if "expose_id" in df else pd.Series(df.index, index=df.index)
    address = df["address"] if "address" in df else pd.Series(None, index=df.index)
    area = pd.to_numeric(df["living_area_sqm"], errors="coerce").round(0)
    return (
        df["city"].astype(str)
        + "|"
        + address.fillna(fallback.astype(str)).astype(str)
        + "|"
        + area.astype(str)
    )


def split_holdout(
    df: pd.DataFrame, groups: np.ndarray, *, test_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray, str]:
    """Positions of the older and the newest rows, and how they were chosen.

    ``time``: the newest ``test_size`` of the listings by ``first_seen_at``,
    without the ones that are the same flat as an older listing. ``group`` (no
    dates, e.g. the bundled sample): a random split that still keeps each flat
    on one side.
    """
    seen = df.get("first_seen_at")
    if seen is not None and seen.notna().all():
        order = np.argsort(pd.to_datetime(seen, utc=True).to_numpy(), kind="stable")
        cut = int(round(len(order) * (1 - test_size)))
        train, test = order[:cut], order[cut:]
        in_train = set(groups[train])
        test = test[np.array([g not in in_train for g in groups[test]], dtype=bool)]
        if len(test) >= 20:
            return np.sort(train), np.sort(test), "time"
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(splitter.split(df, groups=groups))
    return train, test, "group"


def grading_folds(df: pd.DataFrame, groups: np.ndarray, *, n_splits: int) -> tuple[Folds, str]:
    """Folds that hold out every listing once, and what they keep together.

    ``scrape_day``: all listings first seen on one day (a scrape never runs past
    midnight UTC). The rest is what the model learns from, minus other listings
    of the held-out flats. ``group`` (no dates, or too few days): each flat.
    """
    seen = df.get("first_seen_at")
    if seen is not None and seen.notna().all():
        days = pd.to_datetime(seen, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        if len(set(days)) >= n_splits:
            folds = GroupKFold(n_splits=n_splits).split(df, groups=days)
            return [(fit[~np.isin(groups[fit], groups[val])], val) for fit, val in folds], (
                "scrape_day"
            )
    return list(GroupKFold(n_splits=n_splits).split(df, groups=groups)), "group"


def places_by_city(x: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """Per city, the districts, quarters and postal prefixes it has listings in.

    The model itself only knows the names, and some exist in several cities
    ("Mitte"), so the API needs this to tell a quarter of the wrong city.
    """
    return {
        str(city): {
            col: sorted(map(str, rows[col].dropna().unique())) for col in LOCATION_DROPOUT[-1]
        }
        for city, rows in x.groupby("city", observed=True)
    }


def quarters_with_few(x: pd.DataFrame) -> dict[str, list[str]]:
    """Per city, the quarters with only ``FEW_LISTINGS`` listings or fewer."""
    out = {}
    for city, rows in x.groupby("city", observed=True):
        counts = rows["quarter"].astype("object").value_counts()
        out[str(city)] = sorted(map(str, counts.index[counts <= FEW_LISTINGS]))
    return out


def build_pipeline(model_type: str = DEFAULT_MODEL) -> Pipeline:
    return CANDIDATES[model_type].build()


def _with_dropout(x: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """The rows as scraped plus one copy per ``LOCATION_DROPOUT`` level, each of
    them both with and without the optional details (floor, energy class), and
    all of those again without the card facts when the model uses them.

    A demo visitor rarely knows the energy class, and a listing that leaves it
    out isn't a typical flat, so "missing" has to be taught as "not told".
    """
    copies = [x] + [_blank(x, cols) for cols in LOCATION_DROPOUT]
    copies += [_without_details(copy) for copy in copies]
    if _card_facts_in(x):
        copies += [_without_card_facts(copy) for copy in copies]
    return pd.concat(copies, ignore_index=True), np.tile(y, len(copies))


def _blank(x: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = x.copy()
    for col in cols:
        out[col] = out[col].where(pd.Series(False, index=out.index))  # keeps the dtype
    return out


def _without_details(x: pd.DataFrame) -> pd.DataFrame:
    """As if floor and energy class had not been given."""
    return _blank(x, ["floor", "energy_class_ordinal"]).assign(
        floor_missing=np.int8(1), energy_class_missing=np.int8(1)
    )


def _card_facts_in(x: pd.DataFrame) -> list[str]:
    return [col for col in CARD_FACT_FEATURES if col in x.columns]


def _without_card_facts(x: pd.DataFrame) -> pd.DataFrame:
    """As if nothing had been said about condition or being rented out."""
    return _blank(x, _card_facts_in(x))


def _fit(x: pd.DataFrame, y: np.ndarray, model_type: str = DEFAULT_MODEL) -> Pipeline:
    return build_pipeline(model_type).fit(*_with_dropout(x, y))


def _metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    true_eur = target_to_price(y_true_log)
    pred_eur = target_to_price(y_pred_log)
    err = pred_eur - true_eur
    ape = np.abs(err) / true_eur
    return {
        "n": int(len(y_true_log)),
        "mae_eur": float(np.mean(np.abs(err))),
        "rmse_eur": float(np.sqrt(np.mean(err**2))),
        "median_ae_eur": float(np.median(np.abs(err))),
        "mape_pct": float(np.mean(ape) * 100),
        "median_ape_pct": float(np.median(ape) * 100),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "r2_eur": float(r2_score(true_eur, pred_eur)),
    }


def _requests(x: pd.DataFrame) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """The listings as requests carrying less and less information: grade name
    -> (which listings it is graded on, all of them as that request).

    ``holdout`` is the listings as scraped (postal code included). The demo
    page asks for neither postal code nor district: it sends a quarter
    (``_quarter``, graded on the listings that have one) or no location at all
    (``_city_only``). An API request can also name just a district
    (``_district_only``). Each also
    comes as ``_no_details``: the same request without floor and energy class.

    All of them leave out the card facts, which few requests will carry, so a
    model that uses them isn't graded on knowing more than it will be told.
    What the facts add is graded separately, on the listings that have them.
    """
    bare = _without_card_facts(x)
    every = np.ones(len(x), dtype=bool)
    requests = {
        "holdout": (every, bare),
        "holdout_city_only": (every, _blank(bare, LOCATION_DROPOUT[-1])),
    }
    for name, column, blanked in (
        ("holdout_quarter", "quarter", ["postal_prefix"]),
        ("holdout_district_only", "district", ["postal_prefix", "quarter"]),
    ):
        requests[name] = (x[column].notna().to_numpy(), _blank(bare, blanked))
    for name, (has, rows) in list(requests.items()):
        requests[f"{name}_no_details"] = (has, _without_details(rows))
    if facts := _card_facts_in(x):
        has = x[facts].notna().any(axis=1).to_numpy()
        requests["holdout_card_facts"] = (has, x)
        requests["holdout_card_facts_hidden"] = (has, bare)
    return {k: v for k, v in requests.items() if v[0].sum() >= MIN_DISTRICT_ONLY_ROWS}


def _holdout_grades(
    x: pd.DataFrame, y: np.ndarray, model_type: str, folds: Folds
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    """Grade every kind of request on the whole of ``x``, each row by the fold
    model that didn't see it, and measure the price range each kind needs.

    ``holdout_quarter_few`` is ``holdout_quarter`` on just the listings whose
    quarter that fold model knew from ``FEW_LISTINGS`` others at most.
    """
    requests = _requests(x)
    predicted = {name: np.empty(len(y)) for name in requests}
    few = np.zeros(len(y), dtype=bool)
    for fit_idx, val_idx in folds:
        pipe = _fit(x.iloc[fit_idx], y[fit_idx], model_type)
        for name, (_, rows) in requests.items():
            predicted[name][val_idx] = pipe.predict(rows.iloc[val_idx])
        thin, val = quarters_with_few(x.iloc[fit_idx]), x.iloc[val_idx]
        few[val_idx] = [
            quarter in thin.get(city, ())
            for city, quarter in zip(val["city"], val["quarter"], strict=True)
        ]
    # grade name -> (its predictions, the listings it is graded on)
    graded = {name: (predicted[name], has) for name, (has, _) in requests.items()}
    if few.sum() >= MIN_DISTRICT_ONLY_ROWS:
        for details in ("", "_no_details"):
            graded[f"holdout_quarter_few{details}"] = (predicted[f"holdout_quarter{details}"], few)
    grades = {name: _metrics(y[has], pred[has]) for name, (pred, has) in graded.items()}
    ranges = {
        name: _price_ranges((y - pred)[has])
        for name, (pred, has) in graded.items()
        if not name.startswith("holdout_card_facts")
    }
    return grades, ranges


def _newest_grades(
    x: pd.DataFrame, y: np.ndarray, model_type: str, older: np.ndarray, newest: np.ndarray
) -> dict[str, dict[str, float]]:
    """Grade the newest listings with a model that learned from the older ones."""
    pipe = _fit(x.iloc[older], y[older], model_type)
    rows = _without_card_facts(x.iloc[newest])
    grades = {}
    for name, request in (
        ("newest", rows),
        ("newest_city_only", _blank(rows, LOCATION_DROPOUT[-1])),
    ):
        predicted = pipe.predict(request)
        grades[name] = _metrics(y[newest], predicted)
        grades[name]["listed_vs_estimate_pct"] = float(
            np.expm1(np.median(y[newest] - predicted)) * 100
        )
    return grades


def _price_ranges(residuals: np.ndarray) -> dict[str, Any]:
    """The range around an estimate that held ``RANGE_LEVEL`` of the hold-out's
    asking prices, as log offsets (true = estimate * exp(offset)).

    One range per amount of detail, for every city. Checked at six dates in
    Nov-Dec 2026 by measuring it on the older 80% and quoting it for the newest
    20%: it held 74-81% of their asking prices, 80% on the latest data. Per-city
    ranges (shrunk towards this one) held less, so they were dropped.
    """
    q = [(1 - RANGE_LEVEL) / 2, (1 + RANGE_LEVEL) / 2]
    low, high = (float(v) for v in np.quantile(residuals, q))
    return {
        "level": RANGE_LEVEL,
        "n": int(len(residuals)),
        "log_low": round(low, 4),
        "log_high": round(high, 4),
    }


@dataclass
class Selection:
    chosen: str
    incumbent: str | None
    switched: bool
    reason: str
    # per candidate: CV metrics as scraped ("cv") and as city-only requests
    scores: dict[str, dict[str, dict[str, float]]]

    def as_dict(self, margin_pts: float) -> dict[str, Any]:
        return {
            "rule": "lowest CV city-only median APE, then as-scraped; keep the "
            f"incumbent unless beaten by >= {margin_pts:g} pts",
            "chosen": self.chosen,
            "incumbent": self.incumbent,
            "switched": self.switched,
            "reason": self.reason,
            "candidates": {
                name: {
                    "cv_median_ape_pct": m["cv"]["median_ape_pct"],
                    "cv_city_only_median_ape_pct": m["cv_city_only"]["median_ape_pct"],
                    "cv_mape_pct": m["cv"]["mape_pct"],
                    "cv_r2_eur": m["cv"]["r2_eur"],
                }
                for name, m in self.scores.items()
            },
        }


def _cv_metrics(
    x: pd.DataFrame, y: np.ndarray, model_type: str, cv: Folds
) -> dict[str, dict[str, float]]:
    # Dropout copies are made inside each fold, never before splitting: a blanked
    # copy of a validation row in the training folds would leak its price.
    oof = np.empty(len(y))
    oof_city_only = np.empty(len(y))
    for fit_idx, val_idx in cv:
        pipe = _fit(x.iloc[fit_idx], y[fit_idx], model_type)
        val = x.iloc[val_idx]
        oof[val_idx] = pipe.predict(val)
        oof_city_only[val_idx] = pipe.predict(_blank(val, LOCATION_DROPOUT[-1]))
    return {"cv": _metrics(y, oof), "cv_city_only": _metrics(y, oof_city_only)}


def select_model(
    x: pd.DataFrame,
    y: np.ndarray,
    *,
    candidates: list[str],
    incumbent: str | None,
    margin_pts: float,
    cv: Folds,
) -> Selection:
    """Cross-validate every candidate on the same folds and pick one.

    Ranked by city-only median % error (no neighbourhood, like the demo's default
    request, but keeping floor and energy class), then by as-scraped error. The
    incumbent -- the live model's type -- is kept unless the best candidate beats
    its city-only error by at least ``margin_pts``.
    """
    scores = {name: _cv_metrics(x, y, name, cv) for name in candidates}

    def key(name: str) -> tuple[float, float]:
        m = scores[name]
        return (m["cv_city_only"]["median_ape_pct"], m["cv"]["median_ape_pct"])

    best = min(candidates, key=key)
    label = CANDIDATES[best].label
    if incumbent not in scores:
        return Selection(best, incumbent, False, f"{label} scored best", scores)
    if best == incumbent:
        return Selection(best, incumbent, False, f"{label} scored best; no change", scores)

    gain = key(incumbent)[0] - key(best)[0]
    old_label = CANDIDATES[incumbent].label
    if gain < margin_pts:
        reason = (
            f"{label} beat {old_label} by only {gain:.1f} pts city-only "
            f"(< {margin_pts:g}); keeping {old_label}"
        )
        return Selection(incumbent, incumbent, False, reason, scores)
    reason = f"switched {old_label} -> {label}: {gain:.1f} pts better city-only"
    return Selection(best, incumbent, True, reason, scores)


@dataclass
class CardFacts:
    """Whether this retrain uses the card facts, and the evidence."""

    used: bool
    reason: str
    n_listings: int  # training listings that mention at least one
    error_without_pct: float | None = None  # on those, from a model without the facts
    error_with_pct: float | None = None  # on those, from a model given them
    cost_pts: float | None = None  # what requests that leave them out lose
    cv: dict[str, dict[str, float]] | None = None  # grades with the facts left out

    def as_dict(self) -> dict[str, Any]:
        return {
            "used": self.used,
            "reason": self.reason,
            "n_listings": self.n_listings,
            "cv_error_without_pct": self.error_without_pct,
            "cv_error_with_pct": self.error_with_pct,
            "cost_pts": self.cost_pts,
        }


def choose_card_facts(
    x: pd.DataFrame, y: np.ndarray, *, model_type: str, cv: Folds, live_uses: bool
) -> CardFacts:
    """Cross-validate the chosen model type with and without the card facts.

    ``x`` carries them. A model that already uses them keeps them while they
    help at all, so the demo's fields don't come and go with weekly noise.
    """
    has = x[CARD_FACT_FEATURES].notna().any(axis=1).to_numpy()
    n = int(has.sum())
    if n < MIN_CARD_FACT_ROWS:
        reason = f"not used yet: {n} training listings mention one, {MIN_CARD_FACT_ROWS} needed"
        return CardFacts(False, reason, n)

    base = x[FEATURE_COLUMNS]
    hidden = _without_card_facts(x)
    names = ("base", "base_city", "with", "hidden", "hidden_city")
    oof = {name: np.empty(len(y)) for name in names}
    for fit_idx, val_idx in cv:
        without = _fit(base.iloc[fit_idx], y[fit_idx], model_type)
        oof["base"][val_idx] = without.predict(base.iloc[val_idx])
        oof["base_city"][val_idx] = without.predict(
            _blank(base.iloc[val_idx], LOCATION_DROPOUT[-1])
        )
        using = _fit(x.iloc[fit_idx], y[fit_idx], model_type)
        oof["with"][val_idx] = using.predict(x.iloc[val_idx])
        oof["hidden"][val_idx] = using.predict(hidden.iloc[val_idx])
        oof["hidden_city"][val_idx] = using.predict(
            _blank(hidden.iloc[val_idx], LOCATION_DROPOUT[-1])
        )

    graded = {name: _metrics(y, pred) for name, pred in oof.items()}
    cost = max(
        graded["hidden"]["median_ape_pct"] - graded["base"]["median_ape_pct"],
        graded["hidden_city"]["median_ape_pct"] - graded["base_city"]["median_ape_pct"],
    )
    before = _metrics(y[has], oof["base"][has])["median_ape_pct"]
    after = _metrics(y[has], oof["with"][has])["median_ape_pct"]
    needed = 0.0 if live_uses else CARD_FACT_MIN_GAIN_PTS
    used = before - after >= needed and cost <= CARD_FACT_MAX_COST_PTS
    reason = (
        f"{'used' if used else 'not used'}: error on the {n} listings that mention one "
        f"{before:.1f}% -> {after:.1f}% (needs {needed:g} pts), requests without them "
        f"{cost:+.1f} pts (at most {CARD_FACT_MAX_COST_PTS:+g})"
    )
    cv_grades = {"cv": graded["hidden"], "cv_city_only": graded["hidden_city"]}
    return CardFacts(used, reason, n, before, after, cost, cv_grades)


def train_model(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    seed: int = 42,
    cv_folds: int = 5,
    min_rows: int = 50,
    candidates: list[str] | None = None,
    incumbent: str | None = None,
    switch_margin_pts: float = 1.0,
    live_uses_card_facts: bool = False,
) -> TrainResult:
    """Choose, train and grade one model.

    ``candidates`` defaults to just the default type (fast -- what tests want);
    the CLI passes every type so the weekly retrain chooses between them.
    """
    candidates = list(candidates or [DEFAULT_MODEL])
    unknown = set(candidates) - set(CANDIDATES)
    if unknown:
        raise ValueError(f"unknown model type(s) {sorted(unknown)}; known: {sorted(CANDIDATES)}")

    feats = build_feature_frame(df).dropna(subset=[TARGET])
    if len(feats) < max(min_rows, 50):
        raise ValueError(f"need >={max(min_rows, 50)} usable rows to train, got {len(feats)}")

    x = feats[FEATURE_COLUMNS + CARD_FACT_FEATURES]
    y = feats[TARGET].to_numpy()
    rows = df.loc[feats.index]
    groups = listing_groups(rows).to_numpy()
    train_pos, test_pos, split_method = split_holdout(rows, groups, test_size=test_size, seed=seed)
    x_tr, y_tr = x.iloc[train_pos], y[train_pos]
    log.info(
        "set aside from choosing: %d %s listings (%d dropped as relistings of a training flat)",
        len(test_pos),
        "newest" if split_method == "time" else "grouped random",
        len(feats) - len(train_pos) - len(test_pos),
    )

    folds = min(cv_folds, max(2, len(x_tr) // 20))
    cv = list(
        GroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(
            x_tr, groups=groups[train_pos]
        )
    )
    selection = select_model(
        x_tr[FEATURE_COLUMNS],
        y_tr,
        candidates=candidates,
        incumbent=incumbent,
        margin_pts=switch_margin_pts,
        cv=cv,
    )
    chosen = selection.chosen
    log.info("model selection: %s", selection.reason)
    card_facts = choose_card_facts(
        x_tr, y_tr, model_type=chosen, cv=cv, live_uses=live_uses_card_facts
    )
    log.info("condition / rented out: %s", card_facts.reason)
    if not card_facts.used:
        x = x[FEATURE_COLUMNS]

    folds_by_day, holdout_method = grading_folds(rows, groups, n_splits=cv_folds)
    holdout_grades, price_ranges = _holdout_grades(x, y, chosen, folds_by_day)
    newest_grades = (
        _newest_grades(x, y, chosen, train_pos, test_pos) if split_method == "time" else {}
    )

    # the deployed artifact is refit on every row
    final_pipe = _fit(x, y, chosen)

    metadata = {
        "trained_at": datetime.now(UTC).isoformat(),
        "feature_columns": list(x.columns),
        "card_facts": card_facts.as_dict(),
        "target": TARGET,
        "n_rows_total": int(len(feats)),
        "n_rows_train": int(len(x_tr)),
        "n_rows_test": int(len(test_pos)),
        "holdout_method": holdout_method,
        "cv_folds": folds,
        "test_size": test_size,
        "seed": seed,
        "model_type": chosen,
        "model_label": CANDIDATES[chosen].label,
        "model_params": CANDIDATES[chosen].estimator_params(final_pipe),
        "native_categories": CANDIDATES[chosen].native_categories,
        "per_sqm_target": CANDIDATES[chosen].per_sqm,
        "selection": selection.as_dict(switch_margin_pts),
        "location_dropout": LOCATION_DROPOUT,
        "details_dropout": ["floor", "energy_efficiency_class"],
        "cities": sorted(map(str, pd.Series(df.get("city")).dropna().unique())),
        # rows per city the model actually learned from; the API only offers a
        # city once it has enough of them
        "city_rows": {str(k): int(v) for k, v in feats["city"].value_counts().items()},
        "places": places_by_city(feats),
        # the ones to quote ``holdout_quarter_few`` for
        "quarters_with_few": quarters_with_few(feats),
        "versions": {
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    scores = (card_facts.cv if card_facts.used else None) or selection.scores[chosen]
    metrics = {
        "cv": scores["cv"],
        "cv_city_only": scores["cv_city_only"],
        **holdout_grades,
        **newest_grades,
        # not a grade: the price range per grade, read by the API
        "ranges": price_ranges,
    }
    return TrainResult(final_pipe, metrics, metadata)


def grades(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    """The graded splits of a metrics dict, without the non-grade entries."""
    return {k: v for k, v in metrics.items() if isinstance(v, dict) and "median_ape_pct" in v}


def newest_check(metrics: dict[str, Any]) -> tuple[str, bool] | None:
    """How the newest listings compare with all of them, in a sentence, and
    whether they stand out enough for a person to look. None without dates."""
    newest = metrics.get("newest")
    if newest is None:
        return None
    listed, error = newest["listed_vs_estimate_pct"], newest["median_ape_pct"]
    overall = metrics["holdout"]["median_ape_pct"]
    moved = abs(listed) >= MOVED_PCT or error - overall >= MOVED_ERROR_PTS
    text = (
        f"newest {newest['n']} listings, priced by a model of the older ones: median APE "
        f"{error:.1f}% (all listings {overall:.1f}%), listed {listed:+.1f}% vs its estimates"
    )
    return (f"{text}. CHECK: prices or listings may have changed" if moved else text), moved


class TrainingBlocked(RuntimeError):
    """A safety guard refused to (re)train."""


def check_not_worse(
    new_metrics: dict[str, Any],
    *,
    max_regression_pts: float,
    holdout_method: str | None = None,
) -> None:
    """Refuse to replace the live model with one that grades clearly worse.

    Compares hold-out median % error, as scraped and city-only, against the
    current ``latest`` artifact.
    Skipped when there is no current model, when it was the sample bootstrap
    (180 rows, 3 cities -- not a fair yardstick for a model on real data), or
    when the two were graded on differently chosen hold-outs: holding out whole
    scrape days reads ~2 points worse than the old random split for the same
    model, and that is the harder test, not a worse model. The newest-listings
    grade is not compared: when the market moves it gets worse, and that is when
    a fresh model is needed most.
    """
    current = registry.latest_version()
    if current is None:
        return
    meta = registry.read_metadata(current)
    if meta.get("source") == "sample":
        return
    live_method = meta.get("holdout_method", "random")
    if holdout_method is not None and holdout_method != live_method:
        log.info(
            "live model %s was graded on a %s hold-out, this one on a %s one; "
            "not comparing their errors",
            current,
            live_method,
            holdout_method,
        )
        return
    live = registry.read_metrics(current)
    # graded both as scraped and as a city-only request (artifacts from before
    # city-only grading only have the first)
    for split, what in (("holdout", "hold-out"), ("holdout_city_only", "city-only")):
        old = live.get(split, {}).get("median_ape_pct")
        new = new_metrics.get(split, {}).get("median_ape_pct")
        if old is not None and new is not None and new > old + max_regression_pts:
            raise TrainingBlocked(
                f"new model's {what} median error {new:.1f}% is more than "
                f"{max_regression_pts:g} pts worse than live model {current} ({old:.1f}%); "
                "keeping the live model (rerun with --force to deploy anyway)"
            )


def live_model_type() -> str | None:
    """The live artifact's model type; artifacts from before automatic
    selection were always the default type."""
    current = registry.latest_version()
    if current is None:
        return None
    return registry.read_metadata(current).get("model_type", DEFAULT_MODEL)


def live_uses_card_facts() -> bool:
    current = registry.latest_version()
    if current is None:
        return False
    columns = registry.read_metadata(current).get("feature_columns") or []
    return any(col in columns for col in CARD_FACT_FEATURES)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _load_frame(from_sample: bool, *, allow_blocked_scrape: bool = False) -> pd.DataFrame:
    from realestate.data.clean import clean

    if from_sample:
        from pathlib import Path

        path = Path(__file__).resolve().parents[3] / "sample" / "listings_sample.csv"
        # as text: a number would lose the leading zero of "04159"
        return clean(pd.read_csv(path, dtype={"postal_code": str}))

    from sqlalchemy import select

    from realestate.data.clean import load_listings
    from realestate.db.models import ScrapeRun
    from realestate.db.session import session_scope

    with session_scope() as session:
        last = session.scalars(
            select(ScrapeRun)
            .where(ScrapeRun.finished_at.is_not(None), ScrapeRun.dry_run.is_(False))
            .order_by(ScrapeRun.id.desc())
        ).first()
        # "interrupted" (stopped, or the unit's timeout) kept every listing it
        # committed; "aborted" runs never finished, so they aren't the latest here
        if last is not None and last.status not in ("success", "partial", "interrupted"):
            if allow_blocked_scrape:
                log.warning(
                    "latest scrape run #%d ended %r; training anyway (--allow-blocked-scrape)",
                    last.id,
                    last.status,
                )
                return clean(load_listings(session))
            raise TrainingBlocked(
                f"latest scrape run #{last.id} ended {last.status!r}; refusing to retrain on it"
            )
        return clean(load_listings(session))


def _selection_table(selection: dict[str, Any]) -> str:
    lines = [f"{'model':<22} {'city-only':>10} {'as scraped':>11} {'R2(EUR)':>8}"]
    ranked = sorted(
        selection["candidates"].items(),
        key=lambda kv: (kv[1]["cv_city_only_median_ape_pct"], kv[1]["cv_median_ape_pct"]),
    )
    for name, m in ranked:
        mark = " <- deployed" if name == selection["chosen"] else ""
        lines.append(
            f"{CANDIDATES[name].label:<22} {m['cv_city_only_median_ape_pct']:>9.1f}% "
            f"{m['cv_median_ape_pct']:>10.1f}% {m['cv_r2_eur']:>8.3f}{mark}"
        )
    return "\n".join(lines)


def _print_report(result: TrainResult, saved_to: str) -> None:
    selection = result.metadata["selection"]
    print("candidates (CV median abs. % error on the training split):")
    print(_selection_table(selection))
    print(selection["reason"])
    print(f"condition / rented out: {result.metadata['card_facts']['reason']}")
    print(f"held out by: {result.metadata['holdout_method']}")
    if check := newest_check(result.metrics):
        print(check[0])
    ranges = result.metrics.get("ranges", {})
    for split, m in grades(result.metrics).items():
        if split == "cv_city_only":  # already in the candidates table
            continue
        band = ranges.get(split)
        band_txt = (
            f"  {band['level']:.0%} range {_pct(band['log_low'])} .. {_pct(band['log_high'])}"
            if band
            else ""
        )
        print(
            f"{split:>32}  n={m['n']:<5} "
            f"MAE EUR {m['mae_eur']:>10,.0f}  "
            f"median APE {m['median_ape_pct']:>5.1f}%  "
            f"MAPE {m['mape_pct']:>5.1f}%  "
            f"R2(EUR) {m['r2_eur']:.3f}{band_txt}"
        )
    print(f"saved -> {saved_to}")


def _pct(log_offset: float) -> str:
    return f"{(np.exp(log_offset) - 1) * 100:+.0f}%"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="realestate-train", description="Train the price model.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--from-sample",
        action="store_true",
        help="Train from sample/listings_sample.csv instead of the database.",
    )
    parser.add_argument(
        "--no-save", action="store_true", help="Train and report but do not persist."
    )
    parser.add_argument(
        "--email", action="store_true", help="Email a one-line summary (VPS timer use)."
    )
    parser.add_argument(
        "--allow-blocked-scrape",
        action="store_true",
        help="Train even if the latest scrape run was blocked/failed (manual runs only: "
        "e.g. a code fix to ship on the data already in the database).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Deploy even if the new model grades worse than the live one.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from realestate.config import get_settings
    from realestate.notify import send_email

    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()

    def _notify(subject: str, body: str) -> None:
        if args.email:
            send_email(subject, body, settings=settings)

    # the bundled sample is a small deliberate bootstrap set; only the DB path
    # is held to the production row floor.
    min_rows = 50 if args.from_sample else settings.min_train_rows
    try:
        df = _load_frame(args.from_sample, allow_blocked_scrape=args.allow_blocked_scrape)
        log.info("training on %d cleaned rows", len(df))
        result = train_model(
            df,
            test_size=args.test_size,
            seed=args.seed,
            min_rows=min_rows,
            candidates=settings.train_candidates,
            incumbent=live_model_type(),
            switch_margin_pts=settings.train_switch_margin_pts,
            live_uses_card_facts=live_uses_card_facts(),
        )
        result.metadata["source"] = "sample" if args.from_sample else "database"
        if not args.no_save and not args.force:
            check_not_worse(
                result.metrics,
                max_regression_pts=settings.max_error_regression_pts,
                holdout_method=result.metadata["holdout_method"],
            )
    except (ValueError, TrainingBlocked) as exc:
        print(f"training aborted: {exc}", file=sys.stderr)
        _notify("retrain skipped", str(exc))
        return 1
    except Exception as exc:
        # a bug or the DB being down: still say so by email, then fail the unit
        _notify("retrain failed", f"{type(exc).__name__}: {exc}")
        raise

    saved_to = "(not saved)"
    if not args.no_save:
        saved_to = str(
            registry.save(result.pipeline, metrics=result.metrics, metadata=result.metadata)
        )
        if pruned := registry.prune():
            log.info("removed %d old model versions: %s", len(pruned), ", ".join(pruned))
    _print_report(result, saved_to)
    hold = result.metrics["holdout"]
    city = result.metrics["holdout_city_only"]
    selection = result.metadata["selection"]
    newest, moved = newest_check(result.metrics) or ("no first-seen dates", False)
    subject = "retrained, switched model type" if selection["switched"] else "retrained"
    _notify(
        f"{subject}, check the newest listings" if moved else subject,
        f"{result.metadata['model_label']} on rows={result.metadata['n_rows_total']}: "
        f"{result.metadata['holdout_method']} hold-out of all listings, median APE "
        f"{hold['median_ape_pct']:.1f}% "
        f"(city-only {city['median_ape_pct']:.1f}%), "
        f"MAE EUR {hold['mae_eur']:,.0f} R2(log) {hold['r2_log']:.3f}\n"
        f"{newest}\n"
        f"{selection['reason']}\n"
        f"condition / rented out: {result.metadata['card_facts']['reason']}\n\n"
        f"{_selection_table(selection)}\n\n{saved_to}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
