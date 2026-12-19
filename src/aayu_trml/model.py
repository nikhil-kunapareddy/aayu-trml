"""The loaded export and the periods it covers. Pure data: nothing here draws.

Two rules shape the daily numbers (steps, calories, resting heart rate):

- The export's newest day is left out. A watch syncs in batches, so the last
  day in an export is usually only partly there, even when the export was made
  after that day ended.
- A day with 0 steps means the watch wasn't worn. The engine drops it (as the
  Mac app does), so charts show a gap and averages skip it.

Sleep is left as it is: a night is recorded whole once it ends.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from aayu_trml.engine import bioage, data, series
from aayu_trml.engine.data import Data, ExportError
from aayu_trml.engine.payload import BioAge, Hypnogram, KPIs, Units
from aayu_trml.engine.series import DEFAULT_TARGETS, SleepTargets, Window

LAST30 = "last30"
_STAMP = re.compile(r"_(\d{13})$")   # Zepp names export folders <user id>_<milliseconds>


class AayuError(Exception):
    """A problem to show the person running the command, in plain words."""


@dataclass(frozen=True)
class Settings:
    """What the Mac app keeps in Settings; here they come from command-line flags."""

    units: Units = "lbs"
    targets: SleepTargets = DEFAULT_TARGETS
    born: date | None = None   # None: the birth month in the Zepp profile, if any


def is_export(path: Path) -> bool:
    """Whether `path` holds Zepp metric folders (SLEEP/, ACTIVITY/, …)."""
    return path.is_dir() and any((path / m).is_dir() for m in data.METRICS)


def find_export(path: Path) -> Path:
    """The export at `path`: the folder itself, or the newest export folder directly inside it.

    Lets ``aayu-trml data/`` work when data/ holds one or more unzipped exports.
    """
    if not path.exists():
        raise AayuError(f"{path} doesn't exist.")
    if not path.is_dir():
        raise AayuError(f"{path} is a file. Point aayu-trml at the unzipped export folder instead.")
    if is_export(path):
        return path
    exports = [c for c in path.iterdir() if is_export(c)]
    if not exports:
        raise AayuError(f"No Zepp export in {path}. Unzip the export and point aayu-trml at the folder "
                        "that holds SLEEP/, ACTIVITY/, BODY/ and the rest.")

    def newest(c: Path) -> tuple[int, float]:
        stamp = _STAMP.search(c.name)
        return (int(stamp[1]) if stamp else 0, c.stat().st_mtime)

    return max(exports, key=newest)


def _trim(raw: Data) -> Data:
    """`raw` with the newest day's daily totals left out (see module docstring)."""
    newest = raw.latest_date()
    act, hr = raw.activity, raw.resting_hr
    if newest is not None:
        act = act[act["date"] != newest]
        hr = hr[hr["date"] != newest]
    return dataclasses.replace(raw, activity=act.reset_index(drop=True), resting_hr=hr.reset_index(drop=True))


@dataclass
class Dataset:
    """One export, loaded once, with the numbers each period needs (computed on first use)."""

    folder: Path
    raw: Data
    d: Data
    settings: Settings = field(default_factory=Settings)
    _cache: dict[tuple[Any, ...], Any] = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, path: Path, settings: Settings | None = None) -> Dataset:
        folder = find_export(path)
        try:
            raw = data.load(str(folder))
        except ExportError as e:
            raise AayuError(f"Couldn't read {e.metric} in {folder}: {e.reason}.") from e
        if raw.latest_date() is None:
            raise AayuError(f"No sleep, activity or weight data in {folder}.")
        return cls(folder, raw, _trim(raw), settings or Settings())

    # ── dates ────────────────────────────────────────────────────────────────
    @property
    def last_night(self) -> pd.Timestamp:
        """The newest night (its wake-up date), or the newest day with any data."""
        sleep = self.d.sleep
        return pd.Timestamp(sleep["date"].max()) if not sleep.empty else self.last_day

    @property
    def last_day(self) -> pd.Timestamp:
        """The newest whole day of daily totals (the export's newest day is partial)."""
        ends = [pd.Timestamp(f["date"].max()) for f in (self.d.activity, self.d.resting_hr) if not f.empty]
        latest = self.raw.latest_date()
        assert latest is not None
        return max(ends).normalize() if ends else latest

    def periods(self) -> list[str]:
        """'last30', then each month with data, newest first: what [ and ] step through."""
        return [LAST30, *reversed(self.d.months())]

    def window(self, period: str, *, sleep: bool = False) -> Window:
        """The dates `period` covers. The last 30 days end on the newest night (sleep) or whole day."""
        if period == LAST30:
            return Window.last_days(self.last_night if sleep else self.last_day)
        return Window.for_month(period)

    def previous(self, w: Window) -> Window:
        return series._previous(w)

    # ── numbers (cached) ─────────────────────────────────────────────────────
    def _cached(self, key: tuple[Any, ...], compute: Any) -> Any:
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    def kpis(self, period: str, *, sleep: bool = False) -> KPIs:
        w = self.window(period, sleep=sleep)
        return self._cached(("kpis", period, sleep),
                            lambda: series.kpis(self.d, w, self.settings.units, self.settings.targets))

    def hypnogram(self, period: str, night: str | None) -> Hypnogram | None:
        w = self.window(period, sleep=True)
        return self._cached(("hyp", period, night), lambda: series.hypnogram(self.d, w, night))

    def bio_age(self, period: str) -> BioAge | None:
        end = min(self.window(period, sleep=True).end, self.last_night)
        return self._cached(("bio", end), lambda: bioage.bio_age(self.d, end, self.settings.born))

    def stage_shares(self, period: str) -> list[Any]:
        w = self.window(period, sleep=True)
        return self._cached(("stages", period), lambda: series.stage_shares(self.d, w))


def daily(df: pd.DataFrame, col: str, start: pd.Timestamp, end: pd.Timestamp) -> list[float | None]:
    """`col` for each day from `start` to `end` (a day's mean if it has several rows; None if none)."""
    if df.empty:
        return [None] * ((end - start).days + 1)
    by_day = df.set_index(df["date"].dt.normalize())[col].groupby(level=0).mean()
    values = by_day.reindex(pd.date_range(start, end, freq="D"))
    return [None if pd.isna(v) else float(v) for v in values]


def weekly(df: pd.DataFrame, col: str, end: pd.Timestamp, weeks: int) -> list[tuple[pd.Timestamp, float | None]]:
    """The mean of `col` for each of the `weeks` weeks (Monday to Sunday) up to the one holding `end`."""
    last_sunday = end + pd.Timedelta(days=6 - end.day_of_week)
    sundays = pd.date_range(end=last_sunday, periods=weeks, freq="W-SUN")
    if df.empty:
        return [(s - pd.Timedelta(days=6), None) for s in sundays]
    means = df.set_index("date")[col].resample("W-SUN").mean().reindex(sundays)
    return [(s - pd.Timedelta(days=6), None if pd.isna(v) else float(v)) for s, v in means.items()]
