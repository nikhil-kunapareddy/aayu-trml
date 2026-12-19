import os

import pandas as pd
import pytest

from aayu_trml.model import LAST30, AayuError, Dataset, daily, find_export, weekly
from tests.conftest import make_export, make_night


def test_find_export_takes_the_folder_itself(export):
    assert find_export(export) == export


def test_find_export_picks_the_newest_export_inside(tmp_path):
    old = make_export(tmp_path / "1234567890_1700000000000", activity=[])
    new = make_export(tmp_path / "1234567890_1800000000000", activity=[])
    os.utime(old, (2_000_000_000, 2_000_000_000))   # newer mtime, older stamp: the stamp wins
    (tmp_path / "notes").mkdir()
    assert find_export(tmp_path) == new


@pytest.mark.parametrize(("make", "says"), [
    (lambda p: p / "missing", "doesn't exist"),
    (lambda p: (p / "f.csv").write_text("x") and p / "f.csv", "is a file"),
    (lambda p: p, "No Zepp export"),
])
def test_find_export_explains_what_is_wrong(tmp_path, make, says):
    with pytest.raises(AayuError, match=says):
        find_export(make(tmp_path))


def test_empty_export_is_an_error(tmp_path):
    with pytest.raises(AayuError, match="No sleep, activity or weight data"):
        Dataset.load(make_export(tmp_path / "e", activity=[], nights=[]))


def test_newest_day_is_left_out_of_daily_totals_but_not_sleep(tmp_path):
    folder = make_export(
        tmp_path / "e",
        nights=[make_night("2026-05-10", "2026-05-09 23:00", "2026-05-10 07:00", [("LIGHT", 480)])],
        activity=[{"date": "2026-05-09", "steps": 9000, "calories": 300},
                  {"date": "2026-05-10", "steps": 124, "calories": 6}],
        heartrate=[{"date": d, "heartRate": 55} for d in ("2026-05-09", "2026-05-10")],
    )
    ds = Dataset.load(folder)
    assert ds.d.activity["date"].max() == pd.Timestamp("2026-05-09")
    assert ds.d.resting_hr["date"].max() == pd.Timestamp("2026-05-09")
    assert ds.d.sleep["date"].max() == pd.Timestamp("2026-05-10")
    assert ds.last_day == pd.Timestamp("2026-05-09") and ds.last_night == pd.Timestamp("2026-05-10")
    assert len(ds.raw.activity) == 2   # the raw export is untouched


def test_zero_step_days_become_gaps(tmp_path):
    folder = make_export(tmp_path / "e", activity=[
        {"date": "2026-05-08", "steps": 0, "calories": 1},
        {"date": "2026-05-09", "steps": 5000, "calories": 200},
        {"date": "2026-05-10", "steps": 10, "calories": 1},   # newest day: dropped
    ])
    ds = Dataset.load(folder)
    assert daily(ds.d.activity, "steps", pd.Timestamp("2026-05-08"), pd.Timestamp("2026-05-10")) == [None, 5000, None]


def test_periods_and_windows(export):
    ds = Dataset.load(export)
    assert ds.periods() == [LAST30, "2026-05", "2026-04"]
    w = ds.window(LAST30)
    assert w.end == ds.last_day and (w.end - w.start).days == 29
    assert ds.window(LAST30, sleep=True).end == ds.last_night
    may = ds.window("2026-05")
    assert (may.start, may.end) == (pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-31"))


def test_daily_fills_missing_days_with_none():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-05-01", "2026-05-03", "2026-05-03"]), "x": [1.0, 2.0, 4.0]})
    assert daily(df, "x", pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-04")) == [1.0, None, 3.0, None]


def test_weekly_runs_monday_to_sunday():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-05-04", "2026-05-10", "2026-05-11"]), "x": [1.0, 3.0, 10.0]})
    weeks = weekly(df, "x", pd.Timestamp("2026-05-12"), 3)
    assert [s.strftime("%a %d") for s, _ in weeks] == ["Mon 27", "Mon 04", "Mon 11"]
    assert [v for _, v in weeks] == [None, 2.0, 10.0]
