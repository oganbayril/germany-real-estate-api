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
- **City limits:** only flats in the cities themselves. Until late December 2026
  the scraper also followed search links for the counties around Leipzig and
  München, so 108 and 61 listings from towns such as Markkleeberg, Wurzen or
  Grünwald counted as those cities. The links are now skipped and cleaning drops
  the listings already stored (a postal code outside the city's and an address
  naming another place); `/stats` leaves them out too.
- **Target:** the listed **asking** price, not a transaction price.
- **Size:** grows with every scrape. The model retrains weekly on everything
  collected so far; the live row count is on
  [/model-card](https://germany-real-estate.oganbayril.com/model-card) (plain
  language) and [/model](https://germany-real-estate.oganbayril.com/model) (JSON).
- **Bootstrap:** a fresh deployment with an empty database (fewer than
  `RE_MIN_TRAIN_ROWS`, default 200) trains on the bundled
  `sample/listings_sample.csv` (180 rows: 60 each from Berlin, Hamburg and
  Leipzig) until enough real data exists.

## Performance

Each training run reports three evaluations, in euro terms (predictions are
exponentiated back from log price):

- **Hold-out, the published figures (`holdout*`):** every listing is priced once,
  by a model that saw nothing from the day it was scraped and no other listing of
  the same flat (same city, address and rounded area). Five rounds, each
  leaving out a fifth of the listings, whole scrape days at a time.
- **Newest listings (`newest`, `newest_city_only`):** the newest 20 % by the date
  they were first seen, priced by a model of the older 80 %. This is the early
  warning: when asking prices move, these are listed above or below its
  estimates (`listed_vs_estimate_pct`). At 5 % either way, or an error 4 points
  above the hold-out's, the retrain email asks for a look.
- **CV:** 5-fold out-of-fold predictions on the older 80 %, with each flat's
  listings kept in one fold. Used to pick the model type.

`/model` names what was held out as `holdout_method`: `scrape_day`, or `group`
(each flat) for data without dates, like the bundled sample. Before
23 December 2026 it was a random 20 %, and until the first retrain after
26 December the newest 20 % (`time`).

Metrics: median absolute % error, MAPE, MAE, RMSE, median absolute error, and
R² on both log and euro scale. They are saved with every artifact
(`models/<timestamp>/metrics.json`) and served live at
[/model](https://germany-real-estate.oganbayril.com/model), and the hold-out
median % error for the kind of request is what `/predict` returns as
`typical_error_pct`, next to a `price_range` (below).

<!-- live:grades -->
The live model, retrained 2 January 2027 and graded on all 7,935 cleaned listings,
each by a model that saw nothing from the day it was scraped:

| request | median APE | 8 in 10 asking prices, relative to the estimate |
|---|---|---|
| quarter or postal code, floor and energy class | 15.7 % | −28% to +36% |
| quarter, no floor or energy class | 18.4 % | −31% to +42% |
| quarter the model knows from 1-2 listings, floor and energy class | 18.2 % | −34% to +37% |
| city only | 19.2 % | −30% to +46% |
| city, size and rooms only | 22.1 % | −34% to +52% |
<!-- /live:grades -->

(This table is refreshed after each retrain by `scripts/update_docs.py`;
everything with a date on it below is a one-off measurement.)

**Why not a random split.** Until 19 December 2026 the hold-out was a random
20 %, and the headline was 12.5 % (18.9 % city only). That last model was then
scored on the 1,135 listings first seen after it was trained, relistings left
out: **15.4 %** (18.9 % city only).

The gap isn't the market moving. A model trained on the older 80 % estimates the
newest listings about right on balance (they are listed 0.5 % below it, 95 %
interval −2.3 % to +1.3 %). It comes from flats of one neighbourhood picked up by
the same scrape, which resemble each other: with random folds, some of them are
in the training data. Scoring the same newest listings, 26 December 2026:

| folds keep together | median APE, newest listings | all listings |
|---|---|---|
| the same flat only (as in cross-validation) | 13.5 % | 13.6 % |
| the same place, same week | 15.3 % | 15.0 % |
| everything from one scrape day | 16.8 % | 16.0 % |

So cross-validation reads about two points better than the hold-out.

**Why all listings and not just the newest.** Repeating the retrain at six dates
from mid-November to 26 December, the figure on all listings stayed between
15.9 % and 16.8 %, while the one on the newest 20 % moved between 16.1 % and
19.0 % with no change in the model. So the first is the published one, and the
second is watched for changes in the market.

<!-- live:newest -->
The 2 January 2027 retrain: 16.0 % on the 1,450 newest listings (15.7 % on all), which
were listed 0.9 % below its estimates.
<!-- /live:newest -->

**Older listings still help.** Trained on everything before four dates in
December and tested on the week after each: 16.7 % with all listings, 17.7 % with
the last 8 weeks, 18.7 % with 6 and 19.1 % with 4. The oldest listing is from
12 September 2026, so nothing is stale yet.

Hold-out is graded once per kind of request the API takes: as scraped; with
the postal code removed (`holdout_quarter`); with only a district
(`holdout_district_only`, on the ~8 % of listings that name one); with
a quarter the model knows from only one or two listings
(`holdout_quarter_few`, below); with nothing below the city
(`holdout_city_only`); and each again without floor and energy class
(`_no_details`). With only its required fields filled in, the demo sends the
barest of these, `holdout_city_only_no_details`. `/predict` quotes the grade
matching the request. The district-only grade is measured on a different and much smaller set (about 560
listings), so it isn't comparable with the rows above. Immowelt's cards named
the district until its October 2026 layout change (63 % of September's listings,
2-4 % a month since), so the demo no longer asks for one; the API still takes it.

**Quarters with one or two listings (since 29 December 2026).** 117 of the 527
quarters have no more than that, and `/predict` used to quote them the same
error and range as all others. On 7,367 listings, mean of four ways of dealing
the scrape days into folds, median APE:

| listings the model had from that quarter | 1-2 | 3 or more |
|---|---|---|
| quarter, floor and energy class | 17.7 % | 15.1 % |
| quarter, no floor or energy class | 20.4 % | 17.8 % |

The gap is 2.6 points either way (95 % interval, resampling whole quarters:
0.5 to 5.7, and 0.1 to 6.3 without the details) and gone from three listings on.
The common 80 % range held only ~75 % of these asking prices, partly because
estimates there run about 5 % high (other quarters: within 1 %). So these
requests now get their own error and range, measured on the listings whose
quarter had one or two others in training; the range sits lower, not just wider.
The quarter is still worth giving: priced from the city alone, the same flats
have a median error of 23.3 %.

Why city-only is graded separately: every scraped listing has a postal code and nearly
all a quarter (only ~8 % name a district), so a model fit on them alone never sees a request without them. Up to
`2026-10-10T04-03-47Z` that is exactly what happened: given only a city, the
model fell back to roughly one price everywhere (about 3,500-4,400 EUR/m2 for
a 70 m2 flat in München and Leipzig alike) and a city-only hold-out median APE
of ~27 %. Each fit now also trains on copies of its rows with location detail
blanked (postal code; then quarter; then district), and an unseen location
value encodes the same as a missing one, so it falls back to the coarser level
it does know. Cost: hold-out error on fully located listings rose from ~16 % to
~17.5 %, and differences between districts within a city come out flatter than
the raw data shows.

### Price ranges (since 23 December 2026)

`/predict` returns a range next to the estimate: the 10th and 90th
percentiles of log(asking ÷ estimate) on the hold-out, for the grade that
matches the request, applied to the estimate (`metrics.ranges` at `/model`).
It is one width per kind of request. Measured on the older 80 % and quoted for
the newest 20 %, at six dates in November and December 2026, the 80 % ranges
held 74-81 % of asking prices (80 % on the latest data).

An earlier check, with ranges measured on the newest listings only, by replaying a deployment: trained on the 5,785 listings first seen
up to 17 December, then scored the 589 first seen after that.

- **The quoted error held up:** 16.9 % median APE quoted at training, 16.2 %
  on the later listings (19.3 % against 20.6 % quoted for city-only).
- **The 80 % ranges held 78-81 %** of the later asking prices, depending on the
  kind of request.
- **Ranges per city were tried and dropped.** With 20-150 hold-out listings a
  city they were too noisy: 75-76 % coverage overall, 50 % in Düsseldorf.
- **36 % of located estimates were within 10 %** of the asking price and 22 %
  were more than 30 % off; from the city alone, 28 % and 31 %.

So the demo shows the range under the estimate: on its own, a single number
that is more than 30 % off for one flat in five reads as more certain than it
is.

### How good is that?

Checked on 21 December 2026 by refitting the live setup on 6,428 listings
(5-fold CV unless noted; before the no-details training below):

| test | median APE (located) | median APE (city only) |
|---|---|---|
| random folds, as in the weekly report | 13.0-13.2 % | 18.6 % |
| no listing from the same building in training | 13.3 % | 18.6 % |
| trained on the oldest 80 %, tested on the newest 20 % | 14.9 % | 19.4 % |
| no model: postcode's median price per m² x area | 18.2 % | - |

- About 40 % of located estimates land within 10 % on random folds (36 % on
  newer listings, above), and 67 % within 20 %.
- Near-duplicate listings aren't what makes the score. The newest-20 % test is
  the closest to real use, and is what training reports since 23 December.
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
twin, and `/predict` quotes it when a request has no energy class. The
21 December table above is from the earlier training; the live figures
include these copies.

### What would make it better (23 December 2026)

- **More of the same listings: little.** Training on a growing share of the
  data, tested on the same grouped hold-out (mean of three splits):

  | listings trained on | 1,000 | 1,800 | 2,600 | 3,600 | 4,400 | 5,100 |
  |---|---|---|---|---|---|---|
  | median APE, located | 17.5 % | 15.9 % | 15.2 % | 14.4 % | 14.0 % | 13.9 % |
  | median APE, city only | 20.0 % | 19.2 % | 19.0 % | 18.9 % | 19.0 % | 19.0 % |

  City-only has been flat since ~2,000 listings and located gains under half a
  point per 1,000 now. Scraping faster mainly keeps the data current.
- **Tuning and extra location features: nothing clear.** Depth 4 or 6, a
  slower learning rate, `min_child_weight` 10, stronger regularisation of the
  categories, the full 5-digit postcode as a category, postcode coordinates
  (GeoNames), and total floors with a top-floor flag were each within ±0.5
  points of the current model on grouped splits. The floors pair gained ~1
  point on the newest-listings test only, so it's worth a retest once the
  repaired floors (21 December) make up more of the data.
- **What the cards say but the model couldn't use** is the likelier gain. Of
  those facts, condition and rented out are now tested at every retrain (next
  section); building year and balcony are stored but not tried yet.

### Condition and rented out (tested at every retrain)

Some cards say whether a flat is a new build, renovated or in need of work, and
whether it is rented out. The scraper can read that since 21 December 2026, but
no stored listing had it on 23 December, so whether it helps was unknown.
Rather than assume it does, each retrain (`choose_card_facts` in
`model/train.py`) cross-validates the chosen model type with and without the
two, on the same folds, and uses them only if:

- at least 1,000 training listings mention one;
- the median error on those listings drops by at least 1 point (once in use:
  as long as it doesn't rise, so the demo's fields don't come and go); and
- requests that leave them out lose at most half a point. As with the energy
  class, the model trains on copies without them for that reason.

The rule was tried on the real listings with made-up facts. Random ones were
turned down five times out of five; ones that moved prices by 15-20 % were
picked up (18.1 % to 15.2 % on the listings that mention one); an effect a third
that size was turned down, so a small real gain would be missed. The choice leaves
out the newest listings and the 1,000 must be among the older 80 %, so expect a
first real verdict some weeks after the new scraper is deployed.

<!-- live:card-facts -->
Latest verdict (2 January 2027): not used yet: 466 training listings mention one, 1000 needed.
<!-- /live:card-facts -->

An early look on 26 December 2026, with 494 cleaned listings that mention one
(too few for the rule above): on those, the error fell from 13.0 % to 11.2 %
(mean of four repeats, better in all four), and requests without them lost
0.1-0.3 points. Compared with what the model expects without them, rented-out
flats are listed about 13 % lower and first occupancies about 7 % higher. The
groups are small (111 and 172), so the sizes are rough.

Every published figure and price range is for requests without these facts,
even when the model uses them. `holdout_card_facts` and
`holdout_card_facts_hidden` grade the same listings with and without. The API
takes `condition` and `is_rented` already and lists them under `ignored` until
the live model uses them; the demo shows the two fields only then. `/model`
gives the latest verdict as `card_facts`.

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
   The newest listings are never used for choosing, so their grade is untouched
   by the choice. The hold-out covers all listings, including those the choice
   was made on; picking one of four types can only flatter it slightly.
2. Ranks them by **city-only median APE**, then by as-scraped median APE. Like
   the demo's default request, city-only names no neighbourhood; unlike it, it
   keeps the floor and energy class of listings that state them.
3. Keeps the live model's type unless the best candidate beats it by at least
   `RE_TRAIN_SWITCH_MARGIN_PTS` (default 1) points city-only. The manual runs
   below showed the top two moving by 1-2 points between splits, so a smaller
   lead is noise; this stops the deployed type flipping week to week.
4. Grades the chosen type on the hold-out and the newest listings, refits on every row, and
   goes through the deploy guard (see [Retraining](#retraining)).

The full table, the reason for the choice, and whether the type changed are
saved in the artifact's `metadata.json` (`selection`) and sent in the retrain
email. `realestate-compare-models` still prints the same candidates on one
split, the newest 20 %, for a manual look.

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
- **City-only error doesn't move** in any variant: without the neighbourhood,
  ~18 % is what the card data supports. That is with floor and energy class; for
  city, size and rooms alone it was [~22 %](#requests-without-floor-or-energy-class).
  Getting below it needs more listing detail, not a different model.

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
- **Small, non-random sample.** <!-- live:sample -->7,935 listings across 10 cities (Berlin 27%, Hannover only 268)<!-- /live:sample -->,
  skewed toward
  whichever districts and filter combinations the scraper's sitemap-derived
  discovery has sampled so far. Not representative of the German market.
  - *Uneven between quarters:* until January 2027 the search links in use
    included a page for only about 30 % of the quarters; the others were found
    through citywide searches alone. Since then every quarter is visited in turn,
    those with the fewest listings for the ads they have more often, so this should
    even out over the following months.
  - *Too many penthouses and lofts:* 11 % of the pages fetched up to 29 December
    2026 were searches for one of the two. They are no longer opened.
  - *Probably too few new builds:* Immowelt's new-build searches show every visitor
    a captcha and are skipped, so a new flat is only found through other searches.
  - *Too few private sellers:* until January 2027 the scraper skipped every ad with
    a short id, the kind private sellers' ads have.
- **Floor was mostly missing until 21 December 2026.** The scraper read "3.
  Geschoss" but not "Geschoss 2/5" or "EG", so only 34 % of listings had a floor
  and none were marked ground floor. Repaired from the stored card line: 70 %.
- **Thin features.** No year built, heating type, or amenities, and condition only
  where a card mentions it — the rest is on detail pages the scraper doesn't fetch. Two identical-on-paper flats in
  very different states get the same prediction. Since 21 December 2026 the
  scraper stores what the cards do reveal (new build or renovated, building
  year, rented out, balcony, parking, commission-free); condition and
  rented out are used once a retrain shows they help, the rest isn't yet.
- **Ranges are right on average, not per flat.** The 80 % range is one width
  per kind of request, measured on all listings. It doesn't widen for an
  unusual flat, and per city it can hold noticeably more or less than 8 in 10.
- **Intended use:** a portfolio demonstration of an end-to-end ML system
  (scrape → store → train → serve → deploy). **Not** for valuation, lending, or
  any real financial decision.

## Retraining

`realestate-train` runs weekly on the VPS and picks the model type first (see
[Model selection](#model-selection)). It refuses to retrain if the latest
scrape failed or the dataset is below `RE_MIN_TRAIN_ROWS`. It also won't replace
the live model with one whose hold-out median error, as scraped or city-only, is
more than `RE_MAX_ERROR_REGRESSION_PTS` (default 3) percentage points worse; the margin
absorbs the week-to-week wobble as data grows,
so it only catches a real regression (e.g. a bad scrape). The comparison is
skipped when the live model was graded on a different kind of hold-out
(`holdout_method`), as on the first retrain after 26 December. The newest-listings
grade doesn't block anything: it gets worse when the market moves, which is when a
fresh model is needed most. On success it
restarts the API so the new artifact (`models/<timestamp>/`) is picked up. Each
artifact ships its own `metrics.json` and `metadata.json`; the 12 newest are
kept, plus the live one if it is older (after a rollback).
