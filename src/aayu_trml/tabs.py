"""The five tabs as Rich ``Text``, laid out for a given width (layout A).

Every tab is the same stack: the tab bar, a dated header, a stats line, one
big chart (``.`` cycles the tab's charts), a sparkline strip and the key hints.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd
from rich.text import Text

from aayu_trml import chart, theme
from aayu_trml.chart import Line
from aayu_trml.engine import series
from aayu_trml.engine.payload import BioAge, Hypnogram
from aayu_trml.engine.series import Window
from aayu_trml.model import LAST30, Dataset, daily, weekly

TABS = ("sleep", "effort", "steps", "beats", "body")
CHARTS = {
    "sleep": ("Sleep breakdown", "Hours asleep", "Stage mix"),
    "effort": ("Calories", "Workouts"),
    "steps": ("Daily steps", "Weekly average"),
    "beats": ("Resting heart rate", "Weekly average"),
    "body": ("Weight and bio age",),
}
HEIGHT = 9                   # target rows in a chart
STAGE_ROW = {"Awake": 6, "REM": 4, "Light": 2, "Deep": 0}
STAGE_ORDER = ("Deep", "Light", "REM", "Awake")
TREND_WEEKS = 26             # the weekly-average charts
STRIP_WEEKS = 12             # the weekly sparklines
STEPS_GOAL = 10_000
BIO_BAR = 12                 # bar characters for the ±3 years a marker can count

Stat = tuple[str, str, str | None]   # label, value, change ("▲4") or None
Key = tuple[str, str]                # key, what it does


@dataclass(frozen=True)
class View:
    """What's on screen: the tab, the period ([ ]), the chart (.), the night (↑/↓), bio-age details (i)."""

    tab: str = "sleep"
    period: int = 0          # index into Dataset.periods(); 0 is the last 30 days
    chart: int = 0           # index into CHARTS[tab]
    night: str | None = None  # 'YYYY-MM-DD'; None is the period's last night
    details: bool = False


@dataclass
class Page:
    header: str
    stats: list[Stat]
    body: Text
    strip: list[Text]   # parts of the line under the chart; they wrap as a unit
    keys: list[Key]


# ── Formatting ────────────────────────────────────────────────────────────────
# strftime's "%-d" isn't portable (Windows), so day numbers are formatted by hand.
def dm(t: pd.Timestamp) -> str:
    return f"{t.day} {t.strftime('%b')}"


def md(t: pd.Timestamp) -> str:
    return f"{t.strftime('%b')} {t.day}"


def clock(t: pd.Timestamp) -> str:
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"


def hour(t: pd.Timestamp) -> str:
    return f"{t.hour % 12 or 12} {'AM' if t.hour < 12 else 'PM'}"


def hm(minutes: float) -> str:
    h, m = divmod(round(minutes), 60)
    return f"{h}h {m:02d}m" if h else f"{m}m"


def arrow(delta: float | None, fmt: Callable[[float], str]) -> str | None:
    """▲/▼ and the size of a change; None for no change or no comparison."""
    if delta is None or delta == 0:
        return None
    return ("▲" if delta > 0 else "▼") + fmt(abs(delta))


def thousands(v: float) -> str:
    if abs(v) < 1000:
        return f"{v:.0f}"
    return f"{v / 1000:.0f}k" if v % 1000 == 0 else f"{v / 1000:.1f}k"


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


# ── Chrome ────────────────────────────────────────────────────────────────────
def tab_bar(active: str, width: int) -> Text:
    gap = " " * (4 if width >= 56 else 2)
    names = Text(" ")
    names.append("‹", style=theme.DIM)
    names.append(gap)
    under = Text()
    for t in TABS:
        if t == active:
            under.append(" " * (len(names.plain) - len(under.plain)))
            under.append("━" * len(t), style=theme.ACCENT[t])
            names.append(t.upper(), style=f"bold {theme.ACCENT[t]}")
        else:
            names.append(t, style=theme.DIM)
        names.append(gap)
    names.append("›", style=theme.DIM)
    return names + Text("\n") + under


def flow(items: Sequence[Text], width: int, sep: str = "    ") -> Text:
    """`items` on one line, separated by `sep`, wrapping to a new line when the next won't fit."""
    out = Text(" ")
    col = 1
    for item in items:
        n = len(item.plain)
        if col > 1 and col + len(sep) + n > width:
            out.append("\n ")
            col = 1
        elif col > 1:
            out.append(sep)
            col += len(sep)
        out.append_text(item)
        col += n
    return out


def stats_line(stats: Sequence[Stat], width: int) -> Text:
    items = []
    for label, value, change in stats:
        t = Text(label + " ", style=theme.DIM)
        t.append(value, style=f"bold {theme.INK}")
        if change:
            t.append(" " + change, style=theme.DIM)
        items.append(t)
    return flow(items, width)


def keys_line(keys: Sequence[Key], width: int) -> Text:
    items = []
    for key, what in keys:
        t = Text(key, style=theme.INK)
        t.append(" " + what, style=theme.AXIS)
        items.append(t)
    return flow(items, width, sep="   ")


def period_header(ds: Dataset, period: str, *, sleep: bool = False) -> str:
    w = ds.window(period, sleep=sleep)
    if period == LAST30:
        return f"Last 30 days · {dm(w.start)} – {dm(w.end)}"
    end = min(w.end, ds.last_night if sleep else ds.last_day)
    name = w.start.strftime("%B %Y")
    return name if end >= w.end else f"{name} · {w.start.day}–{dm(end)}"


def period_names(period: str, w: Window) -> tuple[str, str]:
    """How the legend names this period and the one before."""
    if period == LAST30:
        return "last 30 days", "30 days before"
    return w.start.strftime("%B"), (w.start - pd.Timedelta(days=1)).strftime("%B")


def day_ticks(start: pd.Timestamp, n: int) -> list[tuple[float, str]]:
    return [(i / n, md(start + pd.Timedelta(days=i))) for i in range(0, n, 7)]


def month_ticks(starts: Sequence[pd.Timestamp], every: int = 1) -> list[tuple[float, str]]:
    """A tick where the month changes along `starts` (one timestamp per column group)."""
    ticks, seen = [], 0
    for i, t in enumerate(starts):
        if i == 0 or t.month != starts[i - 1].month:
            if seen % every == 0:
                ticks.append((i / len(starts), t.strftime("%b")))
            seen += 1
    return ticks


def common_keys(tab: str, view: View) -> list[Key]:
    keys: list[Key] = [("←/→", "tab")]
    n = len(CHARTS[tab])
    if n > 1:
        keys.append((".", f"next chart ({view.chart % n + 1}/{n})"))
    return keys


def message(text: str) -> Text:
    return Text("   " + text, style=theme.DIM)


def pad(values: list[float | None], n: int) -> list[float | None]:
    return values + [None] * (n - len(values))


# ── sleep ─────────────────────────────────────────────────────────────────────
def stage_columns(segs: Sequence[tuple[pd.Timestamp, pd.Timestamp, str]], start: pd.Timestamp,
                  stop: pd.Timestamp, columns: int) -> list[float | None]:
    """The hypnogram row for each of `columns` slices of the night.

    A slice shows Awake if any awake minute falls in it (a column is several
    minutes wide, and short awakenings are what the score counts), else the
    stage that fills most of it; None where no stage was recorded.
    """
    step = (stop - start) / columns
    values: list[float | None] = []
    first = 0
    for x in range(columns):
        a, b = start + step * x, start + step * (x + 1)
        while first < len(segs) and segs[first][1] <= a:
            first += 1
        filled: dict[str, float] = {}
        for s_start, s_end, stage in segs[first:]:
            if s_start >= b:
                break
            filled[stage] = filled.get(stage, 0.0) + (min(b, s_end) - max(a, s_start)).total_seconds()
        if not filled:
            values.append(None)
        elif "Awake" in filled:
            values.append(float(STAGE_ROW["Awake"]))
        else:
            values.append(float(STAGE_ROW[max(filled, key=lambda s: filled[s])]))
    return values


def hypnogram_chart(hyp: Hypnogram | None, width: int) -> Text:
    if hyp is None or not hyp["segments"]:
        return message("No sleep stages recorded for this night.")
    start, stop = _ts(hyp["start"]), _ts(hyp["end"])
    labels = {row: stage for stage, row in STAGE_ROW.items()}
    plot = max(chart.MIN_COLUMNS, width - chart.gutter_for(list(labels.values())) - 1)
    segs = [(_ts(s["start"]), _ts(s["end"]), s["stage"]) for s in hyp["segments"]]
    values = stage_columns(segs, start, stop, plot)
    hours = (stop - start).total_seconds() / 3600
    every = next((h for h in (1, 2, 3, 4, 6) if hours / h <= plot / 9), 6)
    times = pd.date_range(start.ceil("h"), stop, freq=f"{every}h")
    ticks = [((t - start) / (stop - start), hour(t)) for t in times]
    stage_of = {row: stage for stage, row in STAGE_ROW.items()}
    return chart.step_chart([Line(values, lambda v: theme.STAGE[stage_of[int(v)]])], width=width, height=7,
                            fmt=str, ticks=ticks, caption="Sleep breakdown", labels=labels, scale=(0, 6))


def hours_chart(ds: Dataset, w: Window, width: int) -> Text:
    n = (w.end - w.start).days + 1
    hours = daily(ds.d.sleep, "totalHours", w.start, w.end)
    return chart.step_chart([Line(hours, theme.sleep_hours)], width=width, height=HEIGHT,
                            fmt=lambda v: f"{v:g}h", ticks=day_ticks(w.start, n),
                            caption="Hours asleep per night (rose under 6 h, emerald 7 h and up)")


def stage_mix(ds: Dataset, period: str, w: Window, width: int) -> Text:
    shares = {s["stage"]: s for s in ds.stage_shares(period)}
    nights = len(w.clip(ds.d.sleep))
    if not nights or not sum(s["minutes"] for s in shares.values()):
        return message("No sleep stages in this period.")
    bar_w = max(6, width - 25)
    out = Text()
    for stage in STAGE_ORDER:
        s = shares[stage]
        out.append(f"   {stage:<6} ", style=theme.INK)
        out.append_text(chart.bar(s["share"], bar_w, theme.STAGE[stage]))
        out.append(f"  {s['share'] * 100:>3.0f}%  {hm(s['minutes'] / nights):>6}\n", style=theme.DIM)
    out.append("\n" + " " * 10 + f"Stage mix, average a night over {nights} nights", style=theme.INK)
    return out


def sleep_page(ds: Dataset, view: View, width: int) -> Page:
    period = ds.periods()[view.period]
    w = ds.window(period, sleep=True)
    k = ds.kpis(period, sleep=True)
    hyp = ds.hypnogram(period, view.night)
    score = "—" if k["sleep_score"] is None else str(k["sleep_score"])
    stats: list[Stat] = [("Score", score, arrow(k["sleep_score_change"], lambda v: f"{v:g}"))]
    if hyp is not None:
        start, stop = _ts(hyp["start"]), _ts(hyp["end"])
        i, n = hyp["nights"].index(hyp["night"]), len(hyp["nights"])
        header = f"{start.strftime('%a')} {dm(start)} · {clock(start)} → {clock(stop)} · night {i + 1} of {n}"
        deep = next((t["minutes"] for t in hyp["totals"] if t["stage"] == "Deep"), 0)
        stats += [("Asleep", hm(hyp["asleep"]), None), ("Deep", hm(deep), None)]
        if hyp["awakenings"] is not None:
            stats.append(("Woke", f"{hyp['awakenings']}×", None))
        last = pd.Timestamp(hyp["night"])
    else:
        header, last = period_header(ds, period, sleep=True), w.end

    draw = [lambda: hypnogram_chart(hyp, width), lambda: hours_chart(ds, w, width),
            lambda: stage_mix(ds, period, w, width)]
    body = draw[view.chart % len(draw)]()

    recent = ds.d.sleep[ds.d.sleep["date"] <= last].tail(14)["totalHours"].dropna().tolist()
    strip: list[Text] = []
    if recent:
        spark = Text(f"Last {len(recent)} nights  ", style=theme.DIM)
        spark.append_text(chart.sparkline(recent, 4, 9, theme.sleep_hours))
        avg = Text("avg ", style=theme.DIM)
        avg.append(hm(sum(recent) / len(recent) * 60), style=theme.INK)
        strip = [spark, avg]
    keys = [*common_keys("sleep", view), ("↑/↓", "night"), ("[ ]", "month"), ("q", "quit")]
    return Page(header, stats, body, strip, keys)


# ── effort ────────────────────────────────────────────────────────────────────
def workouts_chart(ds: Dataset, w: Window, width: int) -> Text:
    mondays = [s for s, _ in weekly(ds.d.sport.assign(n=1), "n", w.end, 8)]
    sport = ds.d.sport
    rows = []
    for monday in mondays:
        week = sport[(sport["date"] >= monday) & (sport["date"] < monday + pd.Timedelta(days=7))]
        rows.append((monday, len(week), week["sportName"].value_counts()))
    most = max((n for _, n, _ in rows), default=0)
    if not most:
        return message("No workouts in the last 8 weeks.")
    names = [" · ".join(f"{name} {c}" for name, c in kinds.items()) for _, _, kinds in rows]
    bar_w = max(4, min(24, width - 12 - 6 - max(map(len, names))))
    out = Text("   Week of\n", style=theme.DIM)
    for (monday, n, _), kinds_text in zip(rows, names, strict=True):
        out.append(f"   {dm(monday):>6}   ", style=theme.INK)
        out.append_text(chart.bar(n / most, bar_w, theme.AMBER, track=None))
        out.append(" " * (bar_w - round(n / most * bar_w)))
        out.append(f"  {n}", style=theme.INK)
        if n:
            out.append("   " + kinds_text, style=theme.DIM)
        out.append("\n")
    out.append("\n" + " " * 12 + "Workouts per week", style=theme.INK)
    return out


def effort_page(ds: Dataset, view: View, width: int) -> Page:
    period = ds.periods()[view.period]
    w = ds.window(period)
    n = (w.end - w.start).days + 1
    prev = ds.previous(w)
    cal = daily(ds.d.activity, "calories", w.start, w.end)
    now = [v for v in cal if v is not None]
    before = [v for v in daily(ds.d.activity, "calories", prev.start, prev.end) if v is not None]
    avg = sum(now) / len(now) if now else None
    avg_before = sum(before) / len(before) if before else None
    change = round((avg - avg_before) / avg_before * 100) if avg is not None and avg_before else None
    sport = w.clip(ds.d.sport)
    kinds = sport["sportName"].value_counts()
    stats: list[Stat] = [("Calories", "—" if avg is None else f"{avg:,.0f}/day", arrow(change, lambda v: f"{v:g}%")),
                         ("Workouts", str(len(sport)), None)]
    if len(kinds):
        stats.append(("Mostly", f"{kinds.index[0]} ({kinds.iloc[0]})", None))

    def calories() -> Text:
        avg7 = {_ts(c["date"]).normalize(): c["avg7"] for c in series.calories(ds.d, w)}
        rolled = [avg7.get(w.start + pd.Timedelta(days=i)) for i in range(n)]
        return chart.step_chart(
            [Line(rolled, theme.GHOST, ghost=True), Line(cal, theme.AMBER)], width=width, height=HEIGHT,
            fmt=lambda v: f"{v:,.0f}", ticks=day_ticks(w.start, n), caption="Calories burned per day",
            legend=[("daily", theme.AMBER), ("7-day average (dotted)", theme.GHOST)])

    draw = [calories, lambda: workouts_chart(ds, w, width)]
    body = draw[view.chart % len(draw)]()

    per_week = [(s, len(ds.d.sport[(ds.d.sport["date"] >= s) & (ds.d.sport["date"] < s + pd.Timedelta(days=7))]))
                for s, _ in weekly(ds.d.sport.assign(n=1), "n", w.end, 8)]
    counts = [c for _, c in per_week]
    spark = Text("Workouts, last 8 weeks  ", style=theme.DIM)
    spark.append_text(chart.sparkline(counts, 0, max(counts) or 1, theme.AMBER))
    spark.append(f"  {sum(counts)} sessions", style=theme.DIM)
    strip = [spark]
    if now:
        best = max(range(n), key=lambda i: cal[i] if cal[i] is not None else -1)
        strip.append(Text(f"best day {cal[best]:,.0f} kcal ({md(w.start + pd.Timedelta(days=best))})", style=theme.DIM))
    keys = [*common_keys("effort", view), ("[ ]", "month"), ("q", "quit")]
    return Page(period_header(ds, period), stats, body, strip, keys)


# ── steps and beats: a daily chart and a weekly trend ─────────────────────────
def trend_chart(values: list[tuple[pd.Timestamp, float | None]], color: str, fmt: Callable[[float], str],
                caption: str, width: int) -> Text:
    return chart.step_chart([Line([v for _, v in values], color)], width=width, height=HEIGHT, fmt=fmt,
                            ticks=month_ticks([s for s, _ in values]), caption=caption)


def weekly_strip(df: pd.DataFrame, col: str, end: pd.Timestamp, color: str,
                 fmt: Callable[[float], str]) -> list[Text]:
    weeks = [v for _, v in weekly(df, col, end, STRIP_WEEKS) if v is not None]
    if not weeks:
        return []
    spark = Text(f"Last {STRIP_WEEKS} weeks  ", style=theme.DIM)
    spark.append_text(chart.sparkline(weeks, color=color))
    return [spark, Text(f"weekly avg {fmt(min(weeks))}–{fmt(max(weeks))}", style=theme.DIM)]


def steps_page(ds: Dataset, view: View, width: int) -> Page:
    period = ds.periods()[view.period]
    w = ds.window(period)
    prev = ds.previous(w)
    k = ds.kpis(period)
    now = daily(ds.d.activity, "steps", w.start, w.end)
    before = daily(ds.d.activity, "steps", prev.start, prev.end)
    seen = [(i, v) for i, v in enumerate(now) if v is not None]
    stats: list[Stat] = [("Avg", "—" if k["avg_steps"] is None else f"{k['avg_steps']:,}/day",
                          arrow(k["avg_steps_change_pct"], lambda v: f"{v:.0f}%"))]
    if seen:
        best_i, best = max(seen, key=lambda t: t[1])
        stats += [("Best", f"{best:,.0f} ({md(w.start + pd.Timedelta(days=best_i))})", None),
                  ("10k+ days", str(sum(1 for _, v in seen if v >= STEPS_GOAL)), None)]
    this, last = period_names(period, w)
    n = max(len(now), len(before))
    color = theme.ACCENT["steps"]

    def days() -> Text:
        return chart.step_chart(
            [Line(pad(before, n), theme.GHOST, ghost=True), Line(pad(now, n), color)], width=width, height=HEIGHT,
            fmt=thousands, ticks=day_ticks(w.start, n), caption="Steps per day",
            legend=[(this, color), (f"{last} (dotted)", theme.GHOST)])

    draw = [days, lambda: trend_chart(weekly(ds.d.activity, "steps", w.end, TREND_WEEKS), color, thousands,
                                      f"Average steps a day, by week (last {TREND_WEEKS} weeks)", width)]
    body = draw[view.chart % len(draw)]()
    strip = weekly_strip(ds.d.activity, "steps", w.end, color, lambda v: f"{v:,.0f}")
    keys = [*common_keys("steps", view), ("[ ]", "month"), ("q", "quit")]
    versus = f" vs the {last}" if period == LAST30 else f" vs {last}"
    return Page(period_header(ds, period) + versus, stats, body, strip, keys)


def beats_page(ds: Dataset, view: View, width: int) -> Page:
    period = ds.periods()[view.period]
    w = ds.window(period)
    k = ds.kpis(period)
    hr = daily(ds.d.resting_hr, "hr", w.start, w.end)
    seen = [(i, v) for i, v in enumerate(hr) if v is not None]
    stats: list[Stat] = [("Resting", "—" if k["avg_resting_hr"] is None else f"{k['avg_resting_hr']} bpm",
                          arrow(k["avg_resting_hr_change"], lambda v: f"{v:g}"))]
    if seen:
        lo_i, lo = min(seen, key=lambda t: t[1])
        hi_i, hi = max(seen, key=lambda t: t[1])
        stats += [("Lowest", f"{lo:.0f} ({md(w.start + pd.Timedelta(days=lo_i))})", None),
                  ("Highest", f"{hi:.0f} ({md(w.start + pd.Timedelta(days=hi_i))})", None)]
    n = (w.end - w.start).days + 1
    color = theme.ACCENT["beats"]

    def bpm(v: float) -> str:
        return f"{v:.0f} bpm"

    draw = [lambda: chart.step_chart([Line(hr, color)], width=width, height=HEIGHT, fmt=bpm,
                                     ticks=day_ticks(w.start, n), caption="Resting heart rate per day"),
            lambda: trend_chart(weekly(ds.d.resting_hr, "hr", w.end, TREND_WEEKS), color, bpm,
                                f"Resting heart rate, by week (last {TREND_WEEKS} weeks)", width)]
    body = draw[view.chart % len(draw)]()
    strip = weekly_strip(ds.d.resting_hr, "hr", w.end, color, lambda v: f"{v:.0f} bpm")
    keys = [*common_keys("beats", view), ("[ ]", "month"), ("q", "quit")]
    header = period_header(ds, period) + " · each day's lowest 5% of readings"
    return Page(header, stats, body, strip, keys)


# ── body ──────────────────────────────────────────────────────────────────────
BIO_NAMES = {"steps": "Steps", "regularity": "Regularity", "bmi": "BMI", "sleep": "Sleep", "resting_hr": "Resting HR"}
BIO_VALUES: dict[str, Callable[[float], str]] = {
    "steps": lambda v: f"{v:,.0f}/day", "regularity": lambda v: f"SRI {v:.0f}", "bmi": lambda v: f"{v:.1f}",
    "sleep": lambda v: f"{v:.1f} h", "resting_hr": lambda v: f"{v:.0f} bpm"}
BIO_DETAILS = (
    "Each marker's 90-day average becomes the extra (or lower) risk of death that large studies found for it, "
    "then the years of age that carry the same risk: adult risk rises about 8.5% a year, doubling every ~8 years. "
    "A marker counts for 3 years at most, and bio age needs at least three of the five. Pace is the years of bio "
    "age gained per calendar year over the last six months.",
    "This is an estimate from observational studies, not a lab test. The markers overlap (active people tend to "
    "have lower heart rates), so adding them up somewhat overstates the total.",
    "Sources: steps, Banach et al. 2023 (Eur J Prev Cardiol); sleep regularity, Windred et al. (UK Biobank); BMI, "
    "Global BMI Mortality Collaboration 2016 (Lancet); sleep duration, Yin et al. 2017 (JAHA); resting heart rate, "
    "Zhang et al. 2016 (CMAJ).",
)


def weight_chart(ds: Dataset, end: pd.Timestamp, width: int) -> Text:
    units = ds.settings.units
    factor = series.KG_TO_LBS if units == "lbs" else 1.0
    start = (end - pd.DateOffset(months=12)).normalize()
    body = ds.d.body[ds.d.body["date"] < end + pd.Timedelta(days=1)]
    kg = body.set_index(body["date"].dt.normalize())["weight"].groupby(level=0).last()
    inside = kg[kg.index >= start]
    if inside.empty:
        return message("No weigh-ins in the last 12 months.")
    days = pd.date_range(start, end, freq="D")
    held = kg.reindex(kg.index.union(days)).ffill().reindex(days) * factor   # a weigh-in holds until the next
    values = [None if pd.isna(v) else float(v) for v in held]
    months = [d for d in days if d.day == 1]
    ticks = [((m - start).days / len(days), m.strftime("%b")) for m in months[::2]]
    return chart.step_chart([Line(values, theme.ACCENT["body"])], width=width, height=HEIGHT,
                            fmt=lambda v: f"{v:.0f} {units}", ticks=ticks,
                            caption=f"Weight, last 12 months ({len(inside)} weigh-ins)")


def bio_rows(bio: BioAge, width: int, details: bool) -> Text:
    """The bio age, then one diverging bar per marker: emerald years off to the left, rose years on to the right."""
    head = Text(f"Bio age {bio['bio_age']}" if bio["bio_age"] is not None else "Bio age —", style=f"bold {theme.INK}")
    head.append(f"  (age {bio['age']})", style=theme.DIM)
    parts = [head]
    if bio["pace"] is not None:
        parts.append(Text(f"pace {bio['pace']:.1f} yrs a year", style=theme.DIM))
    parts.append(Text(f"90 days to {dm(_ts(bio['end']))}", style=theme.DIM))
    out = flow(parts, width, sep=" · ")
    out.append("\n\n")
    half = max(2, min(BIO_BAR, (width - 3 - 11 - 10 - 1 - 10) // 2))   # bar room each side of the axis
    for mk in bio["markers"]:
        years, value = mk["years"], mk["value"]
        out.append(f"   {BIO_NAMES[mk['key']]:<11}", style=theme.INK)
        shown = "—" if value is None else BIO_VALUES[mk["key"]](value)
        out.append(f"{shown:<10}", style=theme.DIM)
        size = 0 if years is None else round(min(abs(years), 3) / 3 * half)
        left = "█" * size if years is not None and years < 0 else ""
        right = "█" * size if years is not None and years > 0 else ""
        out.append(" " * (half - len(left)))
        out.append(left, style=theme.EMERALD)
        out.append("│", style=theme.AXIS)
        out.append(right, style=theme.ROSE)
        out.append(" " * (half - len(right) + 2))
        label = "—" if years is None else (" 0.0" if years == 0 else f"{years:+.1f}".replace("-", "−")) + " yrs"
        out.append(label + "\n", style=theme.DIM)
    out.append(" " * max(0, 24 + half - len("younger")) + "younger older", style=theme.AXIS)
    if details:
        wrap = max(30, width - 4)
        for para in BIO_DETAILS:
            out.append("\n\n" + textwrap.indent(textwrap.fill(para, wrap), "   "), style=theme.DIM)
    return out


def body_page(ds: Dataset, view: View, width: int) -> Page:
    period = ds.periods()[view.period]
    w = ds.window(period, sleep=True)
    end = min(w.end, ds.last_night)
    k = ds.kpis(period, sleep=True)
    bio = ds.bio_age(period)
    units = ds.settings.units
    bmi = ds.d.body[ds.d.body["date"] < end + pd.Timedelta(days=1)]["bmi"].dropna()
    stats: list[Stat] = [
        ("Weight", "—" if k["weight"] is None else f"{k['weight']} {units}",
         arrow(k["weight_change"], lambda v: f"{v:g}")),
        ("BMI", f"{bmi.iloc[-1]:.1f}" if len(bmi) else "—", None),
        ("Bio age", "—" if bio is None or bio["bio_age"] is None else str(bio["bio_age"]), None),
    ]
    if bio is not None:
        stats.append(("Age", str(bio["age"]), None))
    body = weight_chart(ds, end, width)
    body.append("\n\n")
    if bio is None:
        body.append_text(message("Bio age needs your birth date: run with --born YYYY-MM-DD."))
    else:
        body.append_text(bio_rows(bio, width, view.details))
    keys = [("←/→", "tab"), ("i", "hide details" if view.details else "how bio age works"), ("[ ]", "month"),
            ("q", "quit")]
    return Page(period_header(ds, period, sleep=True), stats, body, [], keys)


PAGES: dict[str, Callable[[Dataset, View, int], Page]] = {
    "sleep": sleep_page, "effort": effort_page, "steps": steps_page, "beats": beats_page, "body": body_page,
}


def render(ds: Dataset, view: View, width: int, *, keys: bool = True) -> Text:
    """The whole screen for `view`, `width` columns wide."""
    width = max(40, width)
    page = PAGES[view.tab](ds, view, width - 1)
    out = tab_bar(view.tab, width)
    out.append("\n")
    out.append_text(flow([Text(part, style=theme.DIM) for part in page.header.split(" · ")], width, sep=" · "))
    out.append("\n\n")
    out.append_text(stats_line(page.stats, width))
    out.append("\n\n")
    out.append_text(page.body)
    out.append("\n")
    if page.strip:
        out.append("\n")
        out.append_text(flow(page.strip, width, sep="   "))
        out.append("\n")
    if keys:
        out.append("\n")
        out.append_text(keys_line(page.keys, width))
    return fit(out, width)


def fit(text: Text, width: int) -> Text:
    """`text` with any line still wider than `width` cut short: a terminal would wrap it into a mess."""
    lines = text.split("\n", allow_blank=True)
    for line in lines:
        line.truncate(width, overflow="ellipsis")
    return Text("\n").join(lines)
