"""Refresh the live numbers in README.md and MODEL_CARD.md from the running API.

    python scripts/update_docs.py                 # rewrite the files in place
    python scripts/update_docs.py --url http://127.0.0.1:8000

Only text between ``<!-- live:NAME -->`` and ``<!-- /live:NAME -->`` is touched;
everything else in those files is written by hand. Runs every Saturday after the
retrain (.github/workflows/update-docs.yml). Standard library only, so the
workflow needs no install step.

Numbers that look wrong stop it before anything is written: a stale README is
better than a nonsensical one.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
API = "https://germany-real-estate.oganbayril.com"
FILES = ("README.md", "MODEL_CARD.md")
# spelled out: strftime's month names depend on the machine's locale
MONTHS = [
    *("January", "February", "March", "April", "May", "June"),
    *("July", "August", "September", "October", "November", "December"),
]

# (grade at /model, how the model card describes that kind of request)
GRADES = (
    ("holdout", "quarter or postal code, floor and energy class"),
    ("holdout_quarter_no_details", "quarter, no floor or energy class"),
    ("holdout_quarter_few", "quarter the model knows from 1-2 listings, floor and energy class"),
    ("holdout_city_only", "city only"),
    ("holdout_city_only_no_details", "city, size and rooms only"),
)
# left out of the table when the model has none: trained before this grade was
# added, or with too few such listings
OPTIONAL_GRADES = {"holdout_quarter_few"}


def graded(model: dict[str, Any]) -> list[tuple[str, str]]:
    have = model["metrics"]
    return [(g, label) for g, label in GRADES if g in have or g not in OPTIONAL_GRADES]


def fetch_model(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{url.rstrip('/')}/model", timeout=30) as resp:
        return json.load(resp)


def check(model: dict[str, Any]) -> None:
    """Raise ValueError unless every number the blocks quote is there and plausible."""
    if not (model.get("n_rows_total") or 0) >= 1000 or not model.get("city_rows"):
        raise ValueError("row counts missing or implausibly low")
    for grade, _ in graded(model):
        error = model["metrics"][grade]["median_ape_pct"]
        band = model["metrics"]["ranges"][grade]
        if not 3 <= error <= 50 or not band["log_low"] < 0 < band["log_high"]:
            raise ValueError(f"implausible {grade}: {error}, {band}")
    newest = model["metrics"]["newest"]
    if not 3 <= newest["median_ape_pct"] <= 50 or not abs(newest["listed_vs_estimate_pct"]) <= 30:
        raise ValueError(f"implausible newest: {newest}")
    if model.get("holdout_method") != "scrape_day":
        raise ValueError(f"unexpected hold-out method {model.get('holdout_method')!r}")


def render(model: dict[str, Any]) -> dict[str, str]:
    """Block name -> its text."""
    metrics = model["metrics"]
    trained = datetime.fromisoformat(model["trained_at"])
    day = f"{trained.day} {MONTHS[trained.month - 1]} {trained.year}"
    rows, cities = model["n_rows_total"], model["city_rows"]
    # the most a request can say, and the least the demo accepts
    full, least = "holdout", "holdout_city_only_no_details"
    located, bare = (metrics[g]["median_ape_pct"] for g in (full, least))
    located_range, bare_range = (" to ".join(_band(metrics["ranges"][g])) for g in (full, least))
    newest = metrics["newest"]
    listed = newest["listed_vs_estimate_pct"]
    facts = (model.get("card_facts") or {}).get("reason", "not tested by this model")

    by_size = sorted(cities, key=cities.get)
    table = "\n".join(
        f"| {label} | {metrics[g]['median_ape_pct']:.1f} % | "
        f"{' to '.join(_band(metrics['ranges'][g]))} |"
        for g, label in graded(model)
    )
    return {
        "summary": (
            f"\nAs of the {day} retrain: {rows:,} listings across {len(cities)} cities, "
            f"model type {model['model_label']}.\nPricing each by a model that saw "
            f"nothing from the day it was scraped, half of\nestimates are within "
            f"~{located:.0f}% of the asking price when the neighbourhood, floor and\n"
            f"energy class are known, and ~{bare:.0f}% from city, size and rooms alone, the "
            f"least the\ndemo accepts. 8 in 10 asking prices fall within {located_range} of the "
            f"estimate in\nthe first case and {bare_range} in the second; the demo shows the "
            "range for the\ndetails it was given.\n"
        ),
        "grades": (
            f"\nThe live model, retrained {day} and graded on all {rows:,} cleaned listings,\n"
            "each by a model that saw nothing from the day it was scraped:\n\n"
            "| request | median APE | 8 in 10 asking prices, relative to the estimate |\n"
            f"|---|---|---|\n{table}\n"
        ),
        "newest": (
            f"\nThe {day} retrain: {newest['median_ape_pct']:.1f} % on the {newest['n']:,} newest "
            f"listings ({located:.1f} % on all), which\nwere listed {abs(listed):.1f} % "
            f"{'below' if listed < 0 else 'above'} its estimates.\n"
        ),
        "sample": (
            f"{rows:,} listings across {len(cities)} cities ({_name(by_size[-1])} "
            f"{cities[by_size[-1]] / rows:.0%}, {_name(by_size[0])} only {cities[by_size[0]]:,})"
        ),
        "card-facts": f"\nLatest verdict ({day}): {facts}.\n",
    }


def _band(band: dict[str, float]) -> tuple[str, str]:
    low, high = (round((math.exp(band[k]) - 1) * 100) for k in ("log_low", "log_high"))
    return f"−{abs(low)}%", f"+{high}%"


def _name(slug: str) -> str:
    umlauts = {"muenchen": "München", "koeln": "Köln", "duesseldorf": "Düsseldorf"}
    return umlauts.get(slug, slug.capitalize())


def apply(text: str, blocks: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match["name"]
        if name not in blocks:
            raise ValueError(f"no such live block: {name}")
        return f"<!-- live:{name} -->{blocks[name]}<!-- /live:{name} -->"

    return re.sub(
        r"<!-- live:(?P<name>[\w-]+) -->.*?<!-- /live:(?P=name) -->", replace, text, flags=re.S
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh live numbers in the docs.")
    parser.add_argument("--url", default=API)
    args = parser.parse_args(argv)

    try:
        model = fetch_model(args.url)
        check(model)
        blocks = render(model)
        updated = {f: apply((ROOT / f).read_text(encoding="utf-8"), blocks) for f in FILES}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"docs not updated: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    for name, text in updated.items():
        path = ROOT / name
        if text != path.read_text(encoding="utf-8"):
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"updated {name} from model {model['version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
