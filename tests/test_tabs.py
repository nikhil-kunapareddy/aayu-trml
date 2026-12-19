from datetime import date
from itertools import product

import pandas as pd
import pytest

from aayu_trml.model import Dataset, Settings
from aayu_trml.tabs import CHARTS, TABS, View, render, stage_columns
from tests.conftest import make_export


def lines(text):
    return text.plain.split("\n")


@pytest.fixture
def ds(export):
    return Dataset.load(export)


@pytest.mark.parametrize(("tab", "width"), list(product(TABS, (40, 80, 140))))
def test_every_tab_and_chart_fits_the_width(ds, tab, width):
    for chart in range(len(CHARTS[tab])):
        for period in range(len(ds.periods())):
            out = render(ds, View(tab=tab, chart=chart, period=period), width)
            assert max(len(line) for line in lines(out)) <= width, (tab, chart, period)
            assert tab.upper() in lines(out)[0]


def test_headers_follow_the_period(ds):
    assert lines(render(ds, View(tab="steps"), 80))[2].startswith(" Last 30 days · ")
    may = lines(render(ds, View(tab="steps", period=1), 80))[2]
    assert may.startswith(" May 2026 · 1–27 May vs April")   # the export's newest day (28 May) is left out
    assert lines(render(ds, View(tab="steps", period=2), 80))[2].startswith(" April 2026 vs March")


def test_sleep_header_names_the_night(ds):
    hyp = ds.hypnogram("2026-05", None)
    first = hyp["nights"][0]
    header = lines(render(ds, View(period=1, night=first), 80))[2]
    assert header.startswith(" Fri 1 May · 11:00 PM → 5:10 AM") and header.endswith(f"night 1 of {len(hyp['nights'])}")


def test_sleep_charts(ds):
    breakdown = render(ds, View(), 80).plain
    assert "Awake ┤" in breakdown and "Sleep breakdown" in breakdown and "Score" in breakdown
    assert "Hours asleep per night" in render(ds, View(chart=1), 80).plain
    assert "Stage mix, average a night over" in render(ds, View(chart=2), 80).plain


def test_stage_columns_show_short_awakenings():
    t = pd.Timestamp("2026-05-01 00:00")
    segs = [(t, t + pd.Timedelta(minutes=9), "Deep"),
            (t + pd.Timedelta(minutes=9), t + pd.Timedelta(minutes=10), "Awake"),
            (t + pd.Timedelta(minutes=10), t + pd.Timedelta(minutes=17), "Light"),
            (t + pd.Timedelta(minutes=17), t + pd.Timedelta(minutes=20), "REM")]
    # 4 columns of 5 minutes: Deep; Deep + 1 awake minute; Light; Light 2 min + REM 3 min
    assert stage_columns(segs, t, t + pd.Timedelta(minutes=20), 4) == [0.0, 6.0, 2.0, 4.0]
    assert stage_columns(segs[:1], t, t + pd.Timedelta(minutes=20), 2) == [0.0, None]


def test_body_asks_for_a_birth_date_without_one(ds):
    assert "--born YYYY-MM-DD" in render(ds, View(tab="body"), 80).plain


def test_body_with_a_birth_date_shows_markers_and_details(export):
    ds = Dataset.load(export, Settings(born=date(1990, 1, 1), units="kg"))
    out = render(ds, View(tab="body"), 90).plain
    assert "Weight 71.7 kg" in out and "Steps" in out and "younger older" in out
    assert "observational studies" not in out
    assert "observational studies" in render(ds, View(tab="body", details=True), 90).plain


def test_missing_metrics_show_messages_not_errors(tmp_path):
    folder = make_export(tmp_path / "e", activity=[{"date": f"2026-05-{d:02d}", "steps": 4000, "calories": 150}
                                                   for d in range(1, 20)])
    ds = Dataset.load(folder)
    for tab, chart in ((t, c) for t in TABS for c in range(len(CHARTS[t]))):
        render(ds, View(tab=tab, chart=chart), 80)
    assert "No data for this period" in render(ds, View(tab="beats"), 80).plain
    assert "No weigh-ins" in render(ds, View(tab="body"), 80).plain
