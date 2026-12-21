# Model card — German apartment price predictor

## What it does

Given a few attributes of a German apartment listing, it predicts the **asking
price in euros**. Served at `POST /predict` on
<https://germany-real-estate.oganbayril.com>.

- **Type:** a regressor on `ln(price)`, chosen automatically at each weekly
  retrain from four model types (see [Model selection](#model-selection)) and
  wrapped in an sklearn `Pipeline`. XGBoost takes the location columns as
  categories and learns ln(price per m²), with size multiplied back in; the
  other candidates get ordinal-encoded location codes and learn ln(price) (see
  [Location handling](#location-handling-december-2026)). Predictions are
  exponentiated back to euros. The live type
  is `model_label` in [/model](https://germany-real-estate.oganbayril.com/model);
  until the first automatic selection it was always XGBoost.
- **Inputs:** `city`, `living_area_sqm` (required); `rooms`, `floor`,
  `postal_code`, `district`, `quarter`, `energy_efficiency_class` (optional).
  Engineered: `area_per_room`, an energy-class ordinal, and missing-value flags.
- **Output:** `predicted_price_eur`, `predicted_price_per_sqm_eur`, the model
  version, and the model's own typical error (`typical_error_pct`).

## Training data

Apartment-for-sale listings from **immowelt.de**, collected by this project's
scraper from public search-results pages (no detail pages — those are behind a
bot wall). Fields therefore come from the results cards only.

- **Scope:** Berlin, Hamburg, München, Köln, Leipzig (since September 2026);
  Frankfurt, Stuttgart, Düsseldorf, Dresden, Hannover (since late October).
  A city appears on the demo only once the model has `RE_MIN_CITY_ROWS`
  (default 150) of its listings; since 19 December 2026 all ten do.
- **Target:** the listed **asking** price, not a transaction price.
- **Size:** grows with every scrape. The model retrains weekly on everything
  collected so far; the live row count is on
  [/model-card](https://germany-real-estate.oganbayril.com/model-card) (plain
  language) and [/model](https://germany-real-estate.oganbayril.com/model) (JSON).
- **Bootstrap:** a fresh deployment with an empty database (fewer than
  `RE_MIN_TRAIN_ROWS`, default 200) trains on the bundled
  `sample/listings_sample.csv` (180 rows, Berlin only) until enough real data
  exists.

## Performance

Each training run reports two evaluations, in euro terms (predictions are
exponentiated back from log price):

- **CV:** 5-fold out-of-fold predictions on the 80% train split.
- **Hold-out:** a 20% split the model never sees while fitting.

Metrics: median absolute % error, MAPE, MAE, RMSE, median absolute error, and
R² on both log and euro scale. They are saved with every artifact
(`models/<timestamp>/metrics.json`) and served live at
[/model](https://germany-real-estate.oganbayril.com/model), and the hold-out
median % error is what `/predict` returns as `typical_error_pct` (the
city-only one, below, for requests without location detail). They aren't
copied here because the model retrains every week and this file would go stale.

A recent snapshot, to show the scale: model `2026-12-19T04-37-30Z`, 5,986 rows
(4,788 train / 1,198 hold-out), hold-out median APE 12.5 %, MAPE 18.1 %,
R² (log) 0.89, R² (euro) 0.84; city-only median APE 18.9 %. Read: roughly
**half of predictions land within ~12.5 %** of the asking price when the
quarter or postal code is known, ~19 % from the city alone. (At 1,197 rows
and 5 cities in October these were 16.7 % and 20.1 %.) The gap between log-R² and euro-R² is the long right
tail: a few large errors on expensive flats dominate the squared and absolute
euro metrics.

Hold-out is graded twice: on the listings as scraped, and again as **city-only
requests** (`holdout_city_only` at `/model`: the same flats with district,
quarter and postal code removed). The second is what the demo page sends unless
a district or quarter is picked, and it is less precise (18.9 % median APE vs
12.5 % for model `2026-12-19T04-37-30Z`). `/predict` returns that city-only figure as
`typical_error_pct` when a request has no location detail.

Why it's graded separately: every scraped listing has a postal code and nearly
all a quarter (only ~18 % name a district), so a model fit on them alone never sees a request without them. Up to
`2026-10-10T04-03-47Z` that is exactly what happened: given only a city, the
model fell back to roughly one price everywhere (about 3,500-4,400 EUR/m2 for
a 70 m2 flat in München and Leipzig alike) and a city-only hold-out median APE
of ~27 %. Each fit now also trains on copies of its rows with location detail
blanked (postal code; then quarter; then district), and an unseen location
value encodes the same as a missing one, so it falls back to the coarser level
it does know. Cost: hold-out error on fully located listings rose from ~16 % to
~17.5 %, and differences between districts within a city come out flatter than
the raw data shows.

### How good is that?

Checked on 21 December 2026 by refitting the live setup on 6,428 listings
(5-fold CV unless noted):

| test | median APE (located) | median APE (city only) |
|---|---|---|
| random folds, as in the weekly report | 13.0-13.2 % | 18.6 % |
| no listing from the same building in training | 13.3 % | 18.6 % |
| trained on the oldest 80 %, tested on the newest 20 % | 14.9 % | 19.4 % |
| no model: postcode's median price per m² x area | 18.2 % | - |

- About 40 % of located estimates land within 10 %, and 67 % within 20 %.
- Near-duplicate listings aren't what makes the score. The newest-20 % test is
  the closest to real use, so ~15 % is the cautious figure to quote.
- **A district without a quarter is only slightly better than the city alone:**
  ~16.5 %, against ~13 % with a quarter. Retrains since then grade it
  separately (`holdout_district_only`, on hold-out listings that name a
  district), and `/predict` quotes that figure for district-only requests, or
  the city-only one if the live model has no such grade.
- **Every grade above keeps the floor and energy class**, which ~70 % and ~74 %
  of listings state. Without the two, the error was ~17 % with a quarter and
  ~22 % for city, size and rooms alone, the least the demo accepts. Nearly all
  of that is the energy class. See the next section.
- Misses above 50 % (5 % of listings) are most common among the cheapest fifth
  (9 %) and the largest fifth (8 %), not the most expensive (4 %).

### Requests without floor or energy class

Listings that state no energy class aren't typical flats, so a model trained
only on listings as scraped treats "not told" as a clue. Since 21 December 2026
each fit therefore also trains on a second set of copies with floor and energy
class removed, at every location level. 5-fold CV on 6,428 listings, mean of
three seeds, median APE:

| request | before | with those copies |
|---|---|---|
| as scraped | 12.9 % | 13.5 % |
| as scraped, no floor or energy class | 17.2 % | 15.7 % |
| city only | 18.5 % | 18.8 % |
| city, size and rooms only | 22.2 % | 21.8 % |

It costs half a point on fully described listings to gain 1.5 on the requests
visitors are more likely to send. Every hold-out grade now has a `_no_details`
twin, and `/predict` quotes it when a request has no energy class. Snapshots
above this date are from the earlier training.

## Model selection

### Automatic, at every retrain (since 2026-10-29)

The candidates live in `src/realestate/model/candidates.py`: XGBoost,
`HistGradientBoostingRegressor`, a random forest, and linear regression as a
floor. Each gets the same location-dropout copies, with unknown and missing
location values both mapped to NaN. They differ in how location reaches the
estimator: XGBoost as categories with a per-m² target, the rest as ordinal
codes (see [Location handling](#location-handling-december-2026)). (The tree models handle NaN natively; linear
regression imputes.)

Each Saturday `realestate-train`:

1. Cross-validates every candidate (5 folds) on the **training split only**.
   The hold-out is never used for choosing, so the published hold-out metrics
   stay an honest estimate for whatever was chosen.
2. Ranks them by **city-only median APE** -- the demo's default request, and
   the main use -- then by as-scraped median APE.
3. Keeps the live model's type unless the best candidate beats it by at least
   `RE_TRAIN_SWITCH_MARGIN_PTS` (default 1) points city-only. The manual runs
   below showed the top two moving by 1-2 points between splits, so a smaller
   lead is noise; this stops the deployed type flipping week to week.
4. Fits the chosen type, grades it on the hold-out, refits on every row, and
   goes through the deploy guard (see [Retraining](#retraining)).

The full table, the reason for the choice, and whether the type changed are
saved in the artifact's `metadata.json` (`selection`) and sent in the retrain
email. `realestate-compare-models` still prints the same candidates on one
hold-out for a manual look.

Every automatic selection since it went live (7 November - 19 December 2026)
has kept XGBoost. The 19 December run, on 4,788 training rows (5-fold CV), the
first with XGBoost's [new location handling](#location-handling-december-2026):

| model | median APE (city only) | median APE (located) | MAPE | R² (euro) |
|---|---|---|---|---|
| **XGBoost (chosen)** | **18.5 %** | **13.6 %** | **18.6 %** | **0.845** |
| hist gradient boosting | 19.3 % | 16.6 % | 22.0 % | 0.811 |
| random forest | 19.5 % | 18.6 % | 25.3 % | 0.753 |
| linear regression | 29.0 % | 25.6 % | 34.8 % | -0.611 |

XGBoost leads by 0.8 points on the ranking metric (city-only) and by 3 with
location detail. Part of that is the location handling, which the other
candidates don't have, so this isn't a like-for-like test of the algorithms.

### Location handling (December 2026)

Until December every candidate saw district, quarter and postal prefix as
ordinal codes: each value an arbitrary integer, so the trees had to carve
neighbourhoods out of code ranges. Experiments on a copy of the live data
(5,161 listings), averaged over three splits -- the production hold-out plus
5-fold CV on two other seeds:

| XGBoost variant | median APE (located) | median APE (city only) | MAPE |
|---|---|---|---|
| ordinal codes (live until Dec 2026) | 15.2 % | 18.6 % | 19.9 % |
| ordinal codes, tuned (40 random settings) | 14.8 % | 18.7 % | 19.6 % |
| location as categories | 13.5 % | 18.3 % | 18.8 % |
| **categories + per-m² target (now live)** | **12.9 %** | **18.5 %** | **17.9 %** |
| categories + per-m² + tuned | 12.8 % | 18.4 % | 17.8 % |
| CatBoost (own categorical handling) | 15.2 % | 19.0 % | 20.1 % |
| CatBoost + per-m² target | 14.7 % | 18.6 % | 19.6 % |
| target encoding of location | 13.7 % | 18.4 % | 18.9 % |
| target encoding + per-m² target | 13.0 % | 18.5 % | 18.0 % |

- **Categories** (`enable_categorical`) let a split group districts directly;
  the biggest single gain. `CategoryCaster` fixes the categories at fit time,
  so an unseen value is missing -- the same fallback as before.
- **Per-m² target** (`PerSqmRegressor`): location mostly sets the rate per
  m², size multiplies it in. The pipeline still returns ln(price), so metrics,
  the registry and the API are unchanged.
- **Tuning** looked ~0.5 points better on the split it was tuned on and gave
  ~0.1 on fresh splits -- mostly selection luck, so the parameters stay as
  they were.
- **CatBoost** was no better than the old model on its own, and with the same
  per-m² target still 1.8 points behind on located listings, at ~30x the fit
  time (~30 s vs ~1 s); not added.
- **Target encoding** with the per-m² target ties with categories; categories
  need less code.
- **LightGBM** wasn't tried: `HistGradientBoostingRegressor` is sklearn's
  histogram-based boosting, modelled on LightGBM, and is already a candidate.
- **City-only error doesn't move** in any variant: with only city, size and
  rooms, ~18 % is what the card data supports. Getting below it needs more
  listing detail, not a different model.

Because selection ranks on city-only error and keeps the live type unless
beaten by a point, this was an upgrade of the XGBoost candidate rather than a
new one; selection on its own would never have switched to it.

### History: manual comparisons

XGBoost was the first thing tried and never actually benchmarked against
alternatives — `realestate-compare-models` (`src/realestate/model/compare.py`)
closes that gap. It fits a linear regression, a random forest, sklearn's
`HistGradientBoostingRegressor`, and `XGBRegressor` on the same train/hold-out
split with identical preprocessing, so only the estimator varies.

First run, at 667 cleaned rows, actually favored the alternative:
`HistGradientBoostingRegressor` edged out `XGBRegressor` on every metric. With
more data the picture changed. Re-run against the live database (912 cleaned
rows, one 20% hold-out):

| model | median APE | MAPE | R² (euro) | MAE |
|---|---|---|---|---|
| linear regression | 24.2 % | 29.3 % | -0.44 | €223,300 |
| random forest | 18.4 % | 22.8 % | 0.700 | €156,150 |
| hist gradient boosting | **16.8 %** | 22.1 % | 0.723 | €145,040 |
| XGBoost (deployed) | 17.6 % | **21.5 %** | **0.794** | **€140,230** |

Both boosted-tree methods still clearly beat linear regression and random
forest — gradient boosting is the right family of model here. (Linear
regression's R² actually went negative: ordinal-encoding four categorical
columns and feeding the result to a linear model doesn't hold up as the
category cardinality grows, which is a reason to not use that encoding for a
linear model, not a data problem.) XGBoost and HistGradientBoosting are now a
genuine toss-up — HistGradientBoosting still wins on median APE, but XGBoost
leads on MAE, R², and MAPE, a reversal from the first run. That reversal is
itself the lesson: the earlier "HistGradientBoosting is better" reading was
mostly sample noise at 667 rows, not a real, stable gap. XGBoost stays in
production. The database is still small for this kind of comparison, so this
isn't a closed question — re-run `realestate-compare-models` again as more
data accumulates, rather than trusting either single snapshot.

### Re-run with location dropout (2026-10-12, 1,197 rows)

After location dropout was added (see above), the comparison was re-run with
every candidate trained the same way and graded twice, on listings as scraped
and as city-only requests. A 240-row hold-out moves by 1-2 points between
splits, so these are means over three splits (seeds 42, 1, 7):

| model | median APE (located) | median APE (city only) | MAE | R² (euro) |
|---|---|---|---|---|
| linear regression | 24.5 % | 23.9 % | €175,700 | -0.33 |
| random forest | 20.2 % | 20.4 % | €138,400 | 0.719 |
| hist gradient boosting | 16.9 % | 20.1 % | €122,500 | 0.747 |
| XGBoost (shared preprocessing) | 17.6 % | 20.2 % | €119,400 | 0.778 |
| **XGBoost (production pipeline)** | **16.7 %** | **19.8 %** | **€115,700** | **0.782** |

The production pipeline is best or tied-best on every column, but its lead
over HistGradientBoosting (0.2-0.3 points of median APE) is smaller than the
split-to-split noise, so this is still "both boosted-tree models are about
equally good", not a clear win. Linear regression and random forest barely
change between the two grades because they barely use location at all.
Re-run with `realestate-compare-models`.

## Limitations & intended use

- **Asking ≠ sold.** It models what sellers list, which runs above achieved
  prices, especially in a soft market.
- **Small, non-random sample.** About 6,000 rows across 10 cities (Berlin
  alone is over a quarter; Stuttgart and Hannover have ~200 each), skewed toward
  whichever districts and filter combinations the scraper's sitemap-derived
  discovery has sampled so far. Not representative of the German market.
- **Floor was mostly missing until 21 December 2026.** The scraper read "3.
  Geschoss" but not "Geschoss 2/5" or "EG", so only 34 % of listings had a floor
  and none were marked ground floor. Repaired from the stored card line: 70 %.
- **Thin features.** No year built, condition, heating type, or amenities — those
  live on detail pages the scraper doesn't fetch. Two identical-on-paper flats in
  very different states get the same prediction. Since 21 December 2026 the
  scraper stores what the cards do reveal (new build or renovated, building
  year, rented out, balcony, parking, commission-free); the model doesn't use
  it yet, until enough listings have it to test whether it helps.
- **No calibrated uncertainty.** `typical_error_pct` is just the hold-out median
  APE, offered as a rough ± guide, not a prediction interval.
- **Intended use:** a portfolio demonstration of an end-to-end ML system
  (scrape → store → train → serve → deploy). **Not** for valuation, lending, or
  any real financial decision.

## Retraining

`realestate-train` runs weekly on the VPS and picks the model type first (see
[Model selection](#model-selection)). It refuses to retrain if the latest
scrape failed or the dataset is below `RE_MIN_TRAIN_ROWS`. It also won't replace
the live model with one whose hold-out median error, as scraped or city-only, is
more than `RE_MAX_ERROR_REGRESSION_PTS` (default 3) percentage points worse; the margin
absorbs the week-to-week wobble from the hold-out split changing as data grows,
so it only catches a real regression (e.g. a bad scrape). On success it
restarts the API so the new artifact (`models/<timestamp>/`) is picked up. Each
artifact ships its own `metrics.json` and `metadata.json`.
