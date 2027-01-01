"""Model training, the artifact registry, and prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from realestate.data.quarters import QUARTERS
from realestate.model import registry
from realestate.model import train as train_mod
from realestate.model.candidates import CANDIDATES
from realestate.model.predict import PricePredictor
from realestate.model.train import (
    TrainingBlocked,
    build_pipeline,
    check_not_worse,
    live_model_type,
    train_model,
)


@pytest.fixture
def synthetic_listings() -> pd.DataFrame:
    """A few hundred listings whose price is a noisy function of the features."""
    rng = np.random.default_rng(0)
    n = 400
    cities = rng.choice(["berlin", "hamburg", "leipzig"], n)
    area = rng.uniform(30, 160, n)
    rooms = np.clip((area / 28).round(), 1, 6)
    floor = rng.integers(0, 8, n).astype(float)
    rates = {"berlin": 6500, "hamburg": 5500, "leipzig": 3200}
    city_factor = pd.Series(cities).map(rates).to_numpy()
    price = area * city_factor * rng.normal(1.0, 0.08, n)
    return pd.DataFrame(
        {
            "expose_id": [f"e{i}" for i in range(n)],
            "city": cities,
            "district": rng.choice(["A", "B", "C", "D"], n),
            "postal_code": rng.choice(["10115", "20095", "04103"], n),
            "address": [f"{QUARTERS[c][0]}, District (10115)" for c in cities],
            "price_eur": price,
            "living_area_sqm": area,
            "rooms": rooms,
            "floor": floor,
            "energy_efficiency_class": rng.choice(["A", "C", "E", None], n),
            "property_type": "apartment",
            "listing_status": "active",
        }
    )


CITY_RATES = {"muenchen": 8000, "berlin": 5000, "leipzig": 3000}  # EUR per m2


@pytest.fixture
def located_listings() -> pd.DataFrame:
    """Like real scraped data: every listing has a district and postal code, and
    both belong to exactly one city -- so location detail fully determines city."""
    rng = np.random.default_rng(1)
    rows = []
    for city, rate in CITY_RATES.items():
        for d in range(4):
            district, plz = f"{city}-d{d}", f"{city[:1].upper()}{d}000"
            district_factor = 0.85 + 0.1 * d
            for _ in range(60):
                area = rng.uniform(35, 140)
                rows.append(
                    {
                        "city": city,
                        "district": district,
                        "postal_code": plz,
                        "address": f"{QUARTERS[city][0]}, {district} ({plz})",
                        "living_area_sqm": area,
                        "rooms": float(np.clip(round(area / 28), 1, 6)),
                        "price_eur": area * rate * district_factor * rng.normal(1.0, 0.06),
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def _tmp_model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_models_root", lambda: tmp_path)


EXPECTED_METRICS = {
    "cv",
    "cv_city_only",
    "holdout",
    "holdout_no_details",
    "holdout_quarter",
    "holdout_quarter_no_details",
    "holdout_city_only",
    "holdout_city_only_no_details",
    "holdout_district_only",
    "holdout_district_only_no_details",
    "ranges",  # not a grade: the price range per grade
}


# -- training ---------------------------------------------------------
def test_train_model_reports_reasonable_metrics(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(synthetic_listings, seed=0)

    assert set(result.metrics) == EXPECTED_METRICS
    holdout = result.metrics["holdout"]
    # the synthetic signal is strong -> the model should be well within 25% MAPE
    assert holdout["mape_pct"] < 25
    assert holdout["r2_eur"] > 0.6
    assert result.metadata["feature_columns"]
    assert result.metadata["n_rows_total"] == len(synthetic_listings)


def test_sample_postcodes_keep_their_leading_zero() -> None:
    df = train_mod._load_frame(from_sample=True)
    assert df["postal_code"].str.fullmatch(r"\d{5}").all()
    assert df.loc[df["city"] == "leipzig", "postal_code"].str.startswith("04").all()


def test_metadata_lists_places_per_city(located_listings: pd.DataFrame) -> None:
    places = train_model(located_listings, seed=0).metadata["places"]
    assert set(places) == set(CITY_RATES)
    assert places["berlin"]["district"] == [f"berlin-d{d}" for d in range(4)]
    assert places["berlin"]["quarter"] == [QUARTERS["berlin"][0]]
    assert places["muenchen"]["postal_prefix"] == ["000", "100", "200", "300"]


def test_quarters_with_few_listings_are_counted_per_city() -> None:
    df = pd.DataFrame(
        {
            "city": ["berlin"] * 6 + ["hannover"] * 4,
            "quarter": ["Mitte"] * 3 + ["Moabit"] * 2 + [None] + ["Mitte"] + ["List"] * 3,
            "living_area_sqm": 70.0,
        }
    )
    few = train_mod.quarters_with_few(_features(df))
    assert few == {"berlin": ["Moabit"], "hannover": ["Mitte"]}


def test_quarters_with_few_listings_get_their_own_grade(synthetic_listings: pd.DataFrame) -> None:
    # 40 quarters of 3 listings, scraped on 3 days: the model that grades one has
    # only seen the other two. Their prices are noisier than the rest.
    df = synthetic_listings.assign(quarter="Big", city="berlin", address=None)
    df["first_seen_at"] = pd.to_datetime("2026-09-01", utc=True) + pd.to_timedelta(
        np.arange(len(df)) % 5, unit="D"
    )
    small = np.arange(120)
    df.loc[df.index[small], "quarter"] = [f"Small {i // 3}" for i in small]
    df.loc[df.index[small], "price_eur"] *= np.random.default_rng(3).choice([0.6, 1.5], 120)
    result = train_model(df, seed=0)
    metrics, ranges = result.metrics, result.metrics["ranges"]

    for details in ("", "_no_details"):
        few, usual = f"holdout_quarter_few{details}", f"holdout_quarter{details}"
        assert metrics[few]["n"] == ranges[few]["n"] == 120
        assert metrics[usual]["n"] == len(df)
        assert metrics[few]["median_ape_pct"] > metrics[usual]["median_ape_pct"] + 5
        assert ranges[few]["log_high"] > ranges[usual]["log_high"]
    # the live model learns from all three, so none of them is "few" any more
    assert result.metadata["quarters_with_few"] == {"berlin": []}


def test_no_few_listings_grade_from_a_handful(synthetic_listings: pd.DataFrame) -> None:
    df = synthetic_listings.assign(quarter="Big", address=None)
    df.loc[df.index[:40], "quarter"] = [f"Small {i}" for i in range(40)]
    result = train_model(df, seed=0)
    assert "holdout_quarter_few" not in result.metrics
    assert sum(map(len, result.metadata["quarters_with_few"].values())) == 40


def test_train_model_rejects_tiny_frames() -> None:
    with pytest.raises(ValueError, match="need >="):
        train_model(pd.DataFrame({"price_eur": [1.0] * 10, "living_area_sqm": [1.0] * 10}))


def test_train_model_honours_min_rows(synthetic_listings: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="need >=100000"):
        train_model(synthetic_listings, min_rows=100_000)


def test_pipeline_handles_unseen_category(synthetic_listings: pd.DataFrame) -> None:
    pipe = build_pipeline().fit(_features(synthetic_listings), _target(synthetic_listings))
    novel = synthetic_listings.iloc[:3].copy()
    novel["district"] = "NEVER_SEEN"
    preds = pipe.predict(_features(novel))
    assert np.isfinite(preds).all()


# -- registry ------------------------------------------------------
def test_registry_round_trip(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(synthetic_listings, seed=0)
    path = registry.save(result.pipeline, metrics=result.metrics, metadata=result.metadata)
    assert path.exists()

    loaded = registry.load()
    assert loaded.version in registry.list_versions()
    assert loaded.metrics == result.metrics
    assert loaded.metadata["target"] == "price_log"


def test_registry_latest_pointer(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(synthetic_listings, seed=0)
    registry.save(result.pipeline, metrics={}, metadata={}, version="2020-01-01T00-00-00Z")
    registry.save(result.pipeline, metrics={}, metadata={}, version="2026-01-01T00-00-00Z")
    assert registry.latest_version() == "2026-01-01T00-00-00Z"


def test_prune_keeps_the_newest_and_the_live_version(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(synthetic_listings, seed=0)
    versions = [f"2026-0{m}-01T00-00-00Z" for m in range(1, 6)]
    for version in versions:
        registry.save(result.pipeline, metrics={}, metadata={}, version=version)
    # rolled back to the oldest one
    (registry._models_root() / "latest.txt").write_text(versions[0], encoding="utf-8")

    assert registry.prune(keep=2) == versions[1:3]
    assert registry.list_versions() == [versions[0], *versions[3:]]
    assert registry.latest_version() == versions[0]


def test_load_without_any_model_raises() -> None:
    with pytest.raises(FileNotFoundError):
        registry.load()


# -- deploy guard -------------------------------------------------
def _live_model(median_ape: float, **metadata: str) -> None:
    registry.save(
        build_pipeline(),
        metrics={"holdout": {"median_ape_pct": median_ape}},
        metadata=metadata,
    )


def _new(median_ape: float) -> dict:
    return {"holdout": {"median_ape_pct": median_ape}}


def test_guard_allows_first_model() -> None:
    check_not_worse(_new(40.0), max_regression_pts=3.0)


def test_guard_allows_change_within_slack() -> None:
    _live_model(15.5)
    check_not_worse(_new(18.4), max_regression_pts=3.0)


def test_guard_blocks_clearly_worse_model() -> None:
    _live_model(15.5)
    with pytest.raises(TrainingBlocked, match="keeping the live model"):
        check_not_worse(_new(18.6), max_regression_pts=3.0)


def test_guard_ignores_sample_bootstrap_model() -> None:
    # The 180-row sample model isn't a fair yardstick for one on real data.
    _live_model(10.0, source="sample")
    check_not_worse(_new(20.0), max_regression_pts=3.0)


def test_guard_blocks_city_only_regression() -> None:
    registry.save(
        build_pipeline(),
        metrics={
            "holdout": {"median_ape_pct": 15.0},
            "holdout_city_only": {"median_ape_pct": 17.0},
        },
        metadata={},
    )
    new = {"holdout": {"median_ape_pct": 15.0}, "holdout_city_only": {"median_ape_pct": 20.5}}
    with pytest.raises(TrainingBlocked, match="city-only"):
        check_not_worse(new, max_regression_pts=3.0)


def test_guard_does_not_compare_differently_chosen_holdouts() -> None:
    # Holding out whole scrape days reads ~2 pts worse than the old random split for
    # the same model; the first retrain under it must not be blocked for that.
    _live_model(12.5)  # no holdout_method recorded: a random split
    check_not_worse(_new(16.1), max_regression_pts=3.0, holdout_method="scrape_day")
    _live_model(12.5, holdout_method="scrape_day")
    with pytest.raises(TrainingBlocked):
        check_not_worse(_new(16.1), max_regression_pts=3.0, holdout_method="scrape_day")


# -- a hold-out that means what it says -----------------------------------------
def _dated(df: pd.DataFrame) -> pd.DataFrame:
    """With first-seen dates and, like real cards, an address per flat."""
    out = df.copy()
    out["first_seen_at"] = pd.date_range("2026-09-01", periods=len(out), freq="h", tz="UTC")
    out["address"] = [
        f"Str. {i}, {QUARTERS[city][i % 5]}, District (10115)" for i, city in enumerate(out["city"])
    ]
    return out


def test_the_newest_listings_are_set_aside_when_dates_are_known(
    synthetic_listings: pd.DataFrame,
) -> None:
    df = _dated(synthetic_listings)
    groups = train_mod.listing_groups(df).to_numpy()
    train, test, method = train_mod.split_holdout(df, groups, test_size=0.2, seed=0)
    assert method == "time"
    assert df["first_seen_at"].iloc[test].min() > df["first_seen_at"].iloc[train].max()
    assert not set(groups[train]) & set(groups[test])


def test_every_listing_is_graded_by_a_model_that_missed_its_scrape_day(
    synthetic_listings: pd.DataFrame,
) -> None:
    df = _dated(synthetic_listings)
    df.loc[df.index[-1], ["city", "address", "living_area_sqm"]] = df.loc[
        df.index[0], ["city", "address", "living_area_sqm"]
    ]  # the first flat, listed again on the last day
    groups = train_mod.listing_groups(df).to_numpy()
    days = df["first_seen_at"].dt.date.to_numpy()
    folds, method = train_mod.grading_folds(df, groups, n_splits=5)
    assert method == "scrape_day"
    assert sorted(np.concatenate([val for _, val in folds])) == list(range(len(df)))
    for fit, val in folds:
        assert not set(days[fit]) & set(days[val])
        assert not set(groups[fit]) & set(groups[val])

    result = train_model(df, seed=0)
    assert result.metadata["holdout_method"] == "scrape_day"
    assert result.metrics["holdout"]["n"] == len(df)
    assert result.metrics["newest"]["n"] == result.metadata["n_rows_test"] < len(df) / 4


def test_grading_without_enough_scrape_days_keeps_each_flat_together(
    synthetic_listings: pd.DataFrame,
) -> None:
    df = _dated(synthetic_listings)
    df["first_seen_at"] = df["first_seen_at"].min()
    groups = train_mod.listing_groups(df).to_numpy()
    folds, method = train_mod.grading_folds(df, groups, n_splits=5)
    assert method == "group"
    assert all(not set(groups[fit]) & set(groups[val]) for fit, val in folds)


def test_a_price_jump_shows_up_in_the_newest_listings(synthetic_listings: pd.DataFrame) -> None:
    df = _dated(synthetic_listings)
    steady = train_model(df, seed=0).metrics
    text, moved = train_mod.newest_check(steady)
    assert not moved
    assert "CHECK" not in text

    df.loc[df.index[int(len(df) * 0.8) :], "price_eur"] *= 1.15
    jumped = train_model(df, seed=0).metrics
    text, moved = train_mod.newest_check(jumped)
    assert moved
    assert "CHECK" in text
    assert 9 < jumped["newest"]["listed_vs_estimate_pct"] < 21
    assert train_mod.newest_check({"holdout": steady["holdout"]}) is None  # no dates


def test_a_relisted_flat_never_sits_on_both_sides(synthetic_listings: pd.DataFrame) -> None:
    # the same flat listed again later at a new price
    df = _dated(synthetic_listings)
    first = df.iloc[0]
    relisting = first.copy()
    relisting["expose_id"] = "relisted"
    relisting["price_eur"] = first["price_eur"] * 0.95
    relisting["first_seen_at"] = df["first_seen_at"].max() + pd.Timedelta(days=1)
    df = pd.concat([df, relisting.to_frame().T], ignore_index=True).infer_objects()

    groups = train_mod.listing_groups(df).to_numpy()
    train, test, _ = train_mod.split_holdout(df, groups, test_size=0.2, seed=0)
    newest = len(df) - 1
    assert 0 in train
    assert newest not in test  # dropped: it would grade the model on a flat it learned


def test_without_dates_the_split_still_keeps_each_flat_on_one_side(
    synthetic_listings: pd.DataFrame,
) -> None:
    groups = train_mod.listing_groups(synthetic_listings).to_numpy()
    train, test, method = train_mod.split_holdout(synthetic_listings, groups, test_size=0.2, seed=0)
    assert method == "group"
    assert not set(groups[train]) & set(groups[test])


def test_price_ranges_are_measured_on_the_holdout(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(_dated(synthetic_listings), seed=0)
    ranges = result.metrics["ranges"]
    assert set(ranges) == EXPECTED_METRICS - {"cv", "cv_city_only", "ranges"}
    for grade, band in ranges.items():
        assert band["level"] == train_mod.RANGE_LEVEL
        assert band["log_low"] < 0 < band["log_high"], grade
        assert band["n"] == result.metrics[grade]["n"]
    # knowing less about the flat means a wider range
    city_only, located = ranges["holdout_city_only"], ranges["holdout"]
    assert (city_only["log_high"] - city_only["log_low"]) > (
        located["log_high"] - located["log_low"]
    )


# -- automatic model selection -------------------------------------------
def _fake_scores(monkeypatch: pytest.MonkeyPatch, city_only: dict[str, float]) -> None:
    """Make each candidate's CV score a fixed number instead of fitting."""

    def fake(x, y, model_type, cv):  # noqa: ARG001
        m = {"median_ape_pct": city_only[model_type], "mape_pct": 0.0, "r2_eur": 0.0}
        return {"cv": dict(m), "cv_city_only": dict(m)}

    monkeypatch.setattr(train_mod, "_cv_metrics", fake)


def _select(incumbent: str | None, margin: float = 1.0) -> train_mod.Selection:
    return train_mod.select_model(
        pd.DataFrame(),
        np.array([]),
        candidates=["xgboost", "hist_gradient_boosting", "linear_regression"],
        incumbent=incumbent,
        margin_pts=margin,
        cv=None,
    )


def test_selection_picks_best_when_nothing_is_live(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_scores(
        monkeypatch, {"xgboost": 18, "hist_gradient_boosting": 16, "linear_regression": 30}
    )
    sel = _select(None)
    assert sel.chosen == "hist_gradient_boosting"
    assert not sel.switched


def test_selection_keeps_incumbent_within_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    # 0.6 pts better is inside the noise: don't flip the deployed type for it
    _fake_scores(
        monkeypatch, {"xgboost": 17.0, "hist_gradient_boosting": 16.4, "linear_regression": 30}
    )
    sel = _select("xgboost")
    assert sel.chosen == "xgboost"
    assert not sel.switched
    assert "keeping XGBoost" in sel.reason


def test_selection_switches_on_a_clear_win(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_scores(
        monkeypatch, {"xgboost": 18.0, "hist_gradient_boosting": 16.5, "linear_regression": 30}
    )
    sel = _select("xgboost")
    assert sel.chosen == "hist_gradient_boosting"
    assert sel.switched
    assert sel.reason.startswith("switched XGBoost -> HistGradientBoosting")


def test_selection_ignores_an_incumbent_that_is_no_longer_a_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_scores(
        monkeypatch, {"xgboost": 18, "hist_gradient_boosting": 16, "linear_regression": 30}
    )
    assert _select("random_forest").chosen == "hist_gradient_boosting"


def test_train_model_chooses_between_all_candidates(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(synthetic_listings, seed=0, candidates=list(CANDIDATES))
    meta = result.metadata
    assert set(meta["selection"]["candidates"]) == set(CANDIDATES)
    assert meta["model_type"] == meta["selection"]["chosen"]
    assert meta["model_label"] == CANDIDATES[meta["model_type"]].label
    # the price is a non-linear city x area interaction: a tree model must win
    assert meta["model_type"] != "linear_regression"
    assert set(result.metrics) == EXPECTED_METRICS
    assert sum(meta["city_rows"].values()) == meta["n_rows_total"]


def test_train_model_rejects_unknown_candidate(synthetic_listings: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="unknown model type"):
        train_model(synthetic_listings, candidates=["xgboost", "catboost"])


def test_live_model_type_defaults_for_older_artifacts() -> None:
    assert live_model_type() is None
    registry.save(build_pipeline(), metrics={}, metadata={})  # no "model_type" key
    assert live_model_type() == "xgboost"


@pytest.mark.parametrize("model_type", ["hist_gradient_boosting", "random_forest"])
def test_non_default_model_types_serve_predictions(
    synthetic_listings: pd.DataFrame, model_type: str
) -> None:
    result = train_model(synthetic_listings, seed=0, candidates=[model_type])
    registry.save(result.pipeline, metrics=result.metrics, metadata=result.metadata)
    predictor = PricePredictor.load()
    assert predictor.metadata["model_type"] == model_type
    # a city-only request, and one naming a district the model never saw
    for record in (
        {"city": "berlin", "living_area_sqm": 80.0},
        {"city": "berlin", "living_area_sqm": 80.0, "district": "Nowhere"},
    ):
        out = predictor.predict_one(record)
        assert 100_000 < out.price_eur < 2_000_000


# -- prediction ---------------------------------------------------
def test_predict_one_after_training(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(synthetic_listings, seed=0)
    registry.save(result.pipeline, metrics=result.metrics, metadata=result.metadata)

    predictor = PricePredictor.load()
    out = predictor.predict_one(
        {
            "city": "berlin",
            "district": "A",
            "postal_code": "10115",
            "address": "X, A (10115)",
            "living_area_sqm": 90.0,
            "rooms": 3.0,
            "floor": 2.0,
            "energy_efficiency_class": "C",
        }
    )
    assert 150_000 < out.price_eur < 1_500_000
    assert out.price_per_sqm_eur == pytest.approx(out.price_eur / 90.0, rel=1e-6)
    assert out.model_version == predictor.version


@pytest.mark.parametrize("city", list(CITY_RATES))
def test_city_only_request_prices_like_that_city(located_listings: pd.DataFrame, city: str) -> None:
    # The demo page sends no postal code and defaults district/quarter to "any".
    # Training rows always have them, so without location dropout the model never
    # learned what "city only" means and priced every city about the same.
    pipe = train_model(located_listings, seed=0).pipeline
    request = pd.DataFrame([{"city": city, "living_area_sqm": 70.0, "rooms": 3.0}])
    per_sqm = float(np.exp(pipe.predict(_features(request))[0])) / 70.0
    assert per_sqm == pytest.approx(CITY_RATES[city], rel=0.15)


def test_unseen_postal_code_falls_back_to_city_level(located_listings: pd.DataFrame) -> None:
    pipe = train_model(located_listings, seed=0).pipeline
    base = {"city": "muenchen", "living_area_sqm": 70.0, "rooms": 3.0}
    city_only = pipe.predict(_features(pd.DataFrame([base])))[0]
    unseen = pipe.predict(_features(pd.DataFrame([{**base, "postal_code": "99999"}])))[0]
    assert unseen == pytest.approx(city_only, abs=1e-6)


def test_metrics_grade_city_only_requests(located_listings: pd.DataFrame) -> None:
    metrics = train_model(located_listings, seed=0).metrics
    assert metrics["holdout_city_only"]["n"] == metrics["holdout"]["n"]
    assert metrics["holdout_city_only"]["median_ape_pct"] < 20


def test_no_district_only_grade_from_a_handful_of_listings(
    synthetic_listings: pd.DataFrame,
) -> None:
    df = synthetic_listings.assign(district=None)
    df.loc[df.index[:40], "district"] = "A"  # fewer than the 50 a grade needs
    assert "holdout_district_only" not in train_model(df, seed=0).metrics


def test_leaving_out_the_energy_class_is_not_priced_as_a_clue(
    synthetic_listings: pd.DataFrame,
) -> None:
    # Listings that don't state an energy class are cheap here (as run-down flats
    # might be). Someone who merely doesn't know it must not get their price.
    df = synthetic_listings.copy()
    df["energy_efficiency_class"] = "C"
    df.loc[df.index[::8], "energy_efficiency_class"] = None
    df.loc[df.index[::8], "price_eur"] *= 0.5
    pipe = train_model(df, seed=0).pipeline

    def rate(**details: object) -> float:
        request = {"city": "berlin", "living_area_sqm": 80.0, "rooms": 3.0, **details}
        return float(np.exp(pipe.predict(_features(pd.DataFrame([request])))[0])) / 80

    assert rate(energy_efficiency_class="C") == pytest.approx(6500, rel=0.12)
    assert rate() > 5000  # 3250 is what listings with none stated go for


def test_details_dropout_hides_floor_and_energy_consistently(
    synthetic_listings: pd.DataFrame,
) -> None:
    x = _features(synthetic_listings)
    xd, yd = train_mod._with_dropout(x, np.arange(len(x), dtype=float))
    assert len(xd) == len(yd) == 8 * len(x)
    hidden = xd.iloc[4 * len(x) :]
    assert hidden[["floor", "energy_class_ordinal"]].isna().all().all()
    assert (hidden[["floor_missing", "energy_class_missing"]] == 1).all().all()
    assert list(xd.iloc[: len(x)]["floor_missing"]) == list(x["floor_missing"])
    assert list(yd[4 * len(x) : 5 * len(x)]) == list(range(len(x)))


# -- how location reaches the model -----------------------------------
def test_xgboost_reads_location_as_categories_and_learns_rate_per_sqm() -> None:
    from realestate.model.candidates import CategoryCaster, PerSqmRegressor

    pipe = build_pipeline("xgboost")
    assert isinstance(pipe.named_steps["pre"], CategoryCaster)
    assert isinstance(pipe.named_steps["model"], PerSqmRegressor)
    assert pipe.named_steps["model"].estimator.get_params()["enable_categorical"]
    # the other candidates keep ordinal codes and the plain log-price target
    hgb = build_pipeline("hist_gradient_boosting")
    assert not isinstance(hgb.named_steps["pre"], CategoryCaster)
    assert not isinstance(hgb.named_steps["model"], PerSqmRegressor)


def test_category_caster_maps_unseen_and_missing_to_missing() -> None:
    from realestate.model.candidates import CategoryCaster

    train = pd.DataFrame({"district": pd.Categorical(["Mitte", "Pankow", None])})
    caster = CategoryCaster(["district"]).fit(train)
    out = caster.transform(pd.DataFrame({"district": pd.Categorical(["Pankow", "Nowhere", None])}))[
        "district"
    ]
    assert list(out.cat.categories) == ["Mitte", "Pankow"]
    assert out.iloc[0] == "Pankow"
    assert out.iloc[1:].isna().all()


def test_per_sqm_regressor_scales_price_with_area() -> None:
    from sklearn.dummy import DummyRegressor

    from realestate.model.candidates import PerSqmRegressor

    x = pd.DataFrame({"living_area_sqm": [50.0, 100.0, 80.0]})
    rate = 5000.0
    y = np.log(rate * x["living_area_sqm"].to_numpy())
    model = PerSqmRegressor(DummyRegressor()).fit(x, y)  # learns one constant rate
    prices = np.exp(model.predict(pd.DataFrame({"living_area_sqm": [40.0, 120.0]})))
    assert prices == pytest.approx([rate * 40, rate * 120])


def test_xgboost_metadata_records_location_handling(synthetic_listings: pd.DataFrame) -> None:
    meta = train_model(synthetic_listings, seed=0).metadata
    assert meta["native_categories"] is True
    assert meta["per_sqm_target"] is True
    assert meta["model_params"]["n_estimators"] > 0  # the XGBoost params, unwrapped


def test_older_ordinal_artifacts_still_serve(synthetic_listings: pd.DataFrame) -> None:
    # The live model before Dec 2026 was an ordinal-code pipeline; a deploy must
    # keep serving it until the next retrain replaces it.
    from dataclasses import replace

    old = replace(CANDIDATES["xgboost"], native_categories=False, per_sqm=False)
    feats = _features(synthetic_listings)
    y = np.log(synthetic_listings["price_eur"].to_numpy())
    registry.save(old.build().fit(feats, y), metrics={}, metadata={"model_type": "xgboost"})
    out = PricePredictor.load().predict_one({"city": "berlin", "living_area_sqm": 80.0})
    assert 100_000 < out.price_eur < 2_000_000


def _features(df: pd.DataFrame) -> pd.DataFrame:
    from realestate.data.features import FEATURE_COLUMNS, build_feature_frame

    return build_feature_frame(df)[FEATURE_COLUMNS]


def _target(df: pd.DataFrame) -> np.ndarray:
    from realestate.data.features import TARGET, build_feature_frame

    return build_feature_frame(df)[TARGET].to_numpy()


# -- condition and rented out: used only when a retrain shows they help ---------
def _with_card_facts(df: pd.DataFrame, *, effect: float) -> pd.DataFrame:
    """Half the listings say new build or needs work; ``effect`` is how far that
    moves the log price either way."""
    rng = np.random.default_rng(3)
    out = _dated(df)
    condition = rng.choice(["new_build", "needs_renovation"], len(out)).astype(object)
    condition[rng.random(len(out)) < 0.5] = None
    out["condition"] = condition
    out["is_rented"] = None
    sign = pd.Series(condition).map({"new_build": 1.0, "needs_renovation": -1.0}).fillna(0.0)
    out["price_eur"] = out["price_eur"] * np.exp(effect * sign.to_numpy(dtype=float))
    return out


def test_card_facts_wait_for_enough_listings(synthetic_listings: pd.DataFrame) -> None:
    result = train_model(_with_card_facts(synthetic_listings, effect=0.3), seed=0)
    assert result.metadata["card_facts"]["used"] is False
    assert "not used yet" in result.metadata["card_facts"]["reason"]
    assert "condition_ordinal" not in result.metadata["feature_columns"]


def test_card_facts_that_say_nothing_about_price_are_turned_down(
    synthetic_listings: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_mod, "MIN_CARD_FACT_ROWS", 50)
    result = train_model(_with_card_facts(synthetic_listings, effect=0.0), seed=0)
    assert result.metadata["card_facts"]["used"] is False
    assert "condition_ordinal" not in result.metadata["feature_columns"]


def test_card_facts_that_help_are_used_and_never_flatter_the_grades(
    synthetic_listings: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_mod, "MIN_CARD_FACT_ROWS", 50)
    monkeypatch.setattr(train_mod, "MIN_DISTRICT_ONLY_ROWS", 20)
    # 400 rows are few for leaving facts out to cost nothing; that half of the
    # rule has its own test below
    monkeypatch.setattr(train_mod, "CARD_FACT_MAX_COST_PTS", 5.0)
    df = _with_card_facts(synthetic_listings, effect=0.3)
    result = train_model(df, seed=0)
    assert result.metadata["card_facts"]["used"] is True

    m = result.metrics
    given, hidden = m["holdout_card_facts"], m["holdout_card_facts_hidden"]
    assert given["median_ape_pct"] < hidden["median_ape_pct"] - 5
    # the headline is what a request without them gets
    assert m["holdout"]["median_ape_pct"] > given["median_ape_pct"]

    registry.save(result.pipeline, metrics=m, metadata=result.metadata)
    assert train_mod.live_uses_card_facts() is True
    predictor = PricePredictor.load()
    flat = {"city": "berlin", "living_area_sqm": 80.0, "rooms": 3.0}
    new, plain, old = (
        predictor.predict_one({**flat, **extra}).price_eur
        for extra in ({"condition": "new_build"}, {}, {"condition": "needs_renovation"})
    )
    assert new > plain > old
    assert predictor.unrecognised_fields({**flat, "condition": "new_build"}) == []


def test_card_facts_are_turned_down_when_requests_without_them_suffer(
    synthetic_listings: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(train_mod, "MIN_CARD_FACT_ROWS", 50)
    monkeypatch.setattr(train_mod, "CARD_FACT_MAX_COST_PTS", -100.0)  # any cost is too much
    result = train_model(_with_card_facts(synthetic_listings, effect=0.3), seed=0)
    assert result.metadata["card_facts"]["cv_error_with_pct"] is not None
    assert result.metadata["card_facts"]["used"] is False


# -- realestate-train entrypoint -----------------------------------------------
def _capture_email(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "realestate.notify.send_email",
        lambda subject, body, **_: sent.append((subject, body)),
    )
    return sent


def test_train_command_saves_reports_and_emails(
    monkeypatch: pytest.MonkeyPatch, synthetic_listings: pd.DataFrame
) -> None:
    sent = _capture_email(monkeypatch)
    monkeypatch.setattr(train_mod, "_load_frame", lambda *_, **__: synthetic_listings)

    assert train_mod.main(["--email"]) == 0
    assert registry.latest_version() is not None
    assert sent[0][0].startswith("retrained")
    assert "hold-out of all listings, median APE" in sent[0][1]


def test_train_command_reports_a_skipped_retrain(
    monkeypatch: pytest.MonkeyPatch, synthetic_listings: pd.DataFrame
) -> None:
    sent = _capture_email(monkeypatch)
    monkeypatch.setattr(train_mod, "_load_frame", lambda *_, **__: synthetic_listings.head(20))

    assert train_mod.main(["--email"]) == 1  # under the row floor
    assert registry.latest_version() is None
    assert sent[0][0] == "retrain skipped"


def test_train_command_emails_an_unexpected_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture_email(monkeypatch)

    def db_down(*_: object, **__: object) -> pd.DataFrame:
        raise ConnectionError("could not connect to server")

    monkeypatch.setattr(train_mod, "_load_frame", db_down)

    with pytest.raises(ConnectionError):
        train_mod.main(["--email"])
    assert sent == [("retrain failed", "ConnectionError: could not connect to server")]


def test_a_blocked_dry_run_does_not_stop_the_retrain(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from realestate.db.models import Base, Listing, ScrapeRun, utcnow

    engine = create_engine("sqlite+pysqlite:///:memory:")
    Base.metadata.create_all(engine)

    @contextmanager
    def scope():
        with Session(engine) as session:
            yield session
            session.commit()

    monkeypatch.setattr("realestate.db.session.session_scope", scope)
    with scope() as session:
        session.add(Listing(expose_id="a", city="berlin", price_eur=300_000, living_area_sqm=60))
        session.add(ScrapeRun(status="success", finished_at=utcnow()))
        session.add(ScrapeRun(status="blocked", finished_at=utcnow(), dry_run=True))
    assert len(train_mod._load_frame(False)) == 1

    with scope() as session:  # a real one still does, whatever a dry run says after it
        session.add(ScrapeRun(status="blocked", finished_at=utcnow()))
        session.add(ScrapeRun(status="success", finished_at=utcnow(), dry_run=True))
    with pytest.raises(TrainingBlocked, match="blocked"):
        train_mod._load_frame(False)
