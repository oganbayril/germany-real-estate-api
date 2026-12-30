"""scripts/update_docs.py: the live numbers in README.md and MODEL_CARD.md."""

from __future__ import annotations

import copy
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("update_docs", ROOT / "scripts/update_docs.py")
docs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(docs)

_BAND = {"level": 0.8, "n": 1338, "log_low": -0.3425, "log_high": 0.3148}
MODEL = {
    "version": "2026-12-26T04-59-27Z",
    "trained_at": "2026-12-26T04:59:27+00:00",
    "n_rows_total": 7213,
    "city_rows": {"berlin": 2000, "muenchen": 900, "hannover": 230},
    "model_label": "XGBoost",
    "holdout_method": "scrape_day",
    "card_facts": {"used": False, "reason": "not used yet: 198 of 1000"},
    "metrics": {
        **{grade: {"median_ape_pct": 16.3, "n": 1338} for grade, _ in docs.GRADES},
        "newest": {"median_ape_pct": 16.1, "n": 1338, "listed_vs_estimate_pct": -0.5},
        "ranges": {grade: _BAND for grade, _ in docs.GRADES},
    },
}


def test_blocks_quote_the_model() -> None:
    blocks = docs.render(MODEL)
    assert "26 December 2026" in blocks["summary"]
    assert "7,213 listings across 3 cities" in blocks["summary"]
    assert "~16%" in blocks["summary"]
    assert "−29% to +37%" in blocks["summary"]
    assert "Berlin 28%, Hannover only 230" in blocks["sample"]
    assert "198 of 1000" in blocks["card-facts"]
    assert "16.1 % on the 1,338 newest" in blocks["newest"]
    assert "0.5 % below its estimates" in blocks["newest"]


def test_summary_gives_the_range_the_demo_shows_by_default() -> None:
    model = copy.deepcopy(MODEL)
    least = "holdout_city_only_no_details"
    model["metrics"][least]["median_ape_pct"] = 21.9
    model["metrics"]["ranges"][least] = {**_BAND, "log_low": -0.4155, "log_high": 0.4187}
    summary = " ".join(docs.render(model)["summary"].split())
    assert "~22% from city, size and rooms alone" in summary
    assert "−29% to +37% of the estimate in the first case" in summary
    assert "−34% to +52% in the second" in summary


def test_a_model_without_the_few_listings_grade_still_updates_the_docs() -> None:
    label = dict(docs.GRADES)["holdout_quarter_few"]
    assert label in docs.render(MODEL)["grades"]
    older = copy.deepcopy(MODEL)
    del older["metrics"]["holdout_quarter_few"], older["metrics"]["ranges"]["holdout_quarter_few"]
    docs.check(older)
    assert label not in docs.render(older)["grades"]


@pytest.mark.parametrize("name", docs.FILES)
def test_only_marked_text_changes_and_twice_is_the_same(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    once = docs.apply(text, docs.render(MODEL))
    assert "7,213" in once
    assert docs.apply(once, docs.render(MODEL)) == once

    def by_hand(s: str) -> str:
        return re.sub(r"(<!-- live:([\w-]+) -->).*?(<!-- /live:\2 -->)", r"\1\3", s, flags=re.S)

    assert by_hand(once) == by_hand(text)


@pytest.mark.parametrize(
    "broken",
    [
        {"n_rows_total": 12},
        {"holdout_method": "group"},
        {"metrics": {k: v for k, v in MODEL["metrics"].items() if k != "newest"}},
        {"metrics": {}},
        {"metrics": {**MODEL["metrics"], "holdout": {"median_ape_pct": 0.0, "n": 1}}},
    ],
)
def test_implausible_numbers_change_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken: dict
) -> None:
    for name in docs.FILES:
        (tmp_path / name).write_text("<!-- live:sample -->old<!-- /live:sample -->", "utf-8")
    monkeypatch.setattr(docs, "ROOT", tmp_path)
    monkeypatch.setattr(docs, "fetch_model", lambda _url: {**copy.deepcopy(MODEL), **broken})
    assert docs.main([]) == 1
    assert "old" in (tmp_path / "README.md").read_text("utf-8")
