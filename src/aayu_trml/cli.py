"""``aayu-trml <folder>``: open the dashboard, or print tabs with ``--print``."""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, time
from pathlib import Path

from rich.console import Console

from aayu_trml import __version__
from aayu_trml.engine.series import DEFAULT_TARGETS, SleepTargets
from aayu_trml.model import LAST30, AayuError, Dataset, Settings
from aayu_trml.tabs import CHARTS, TABS, View, render

EXIT_USAGE = 2


def _clock(text: str) -> time:
    if not re.fullmatch(r"\d{1,2}:\d{2}", text):
        raise argparse.ArgumentTypeError(f"{text!r} isn't a 24-hour time like 23:30")
    h, m = map(int, text.split(":"))
    try:
        return time(h, m)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a time of day") from e


def _day(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a date like 1990-04-21") from e


def _month(text: str) -> str:
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", text):
        raise argparse.ArgumentTypeError(f"{text!r} isn't a month like 2026-11")
    return text


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="aayu-trml",
        description="Your Zepp (Amazfit) health export as charts in the terminal.",
        epilog="Keys: ←/→ tab · . next chart · [ ] month · ↑/↓ night · t last 30 days · i bio-age details · q quit",
    )
    p.add_argument("folder", nargs="?", default=".", type=Path,
                   help="the unzipped Zepp export, or a folder holding exports (newest is used); default: here")
    p.add_argument("--tab", choices=[*TABS, "all"], default="sleep", help="tab to open on (default: sleep)")
    p.add_argument("--month", type=_month, metavar="YYYY-MM", help="open on a month instead of the last 30 days")
    p.add_argument("--chart", type=int, default=1, metavar="N", help="which of the tab's charts to show (1, 2, …)")
    p.add_argument("--print", dest="print_", action="store_true",
                   help="print the tab and exit instead of opening the dashboard (automatic when piped)")
    p.add_argument("--width", type=int, metavar="COLUMNS", help="width to print at (default: the terminal's)")
    p.add_argument("--kg", action="store_true", help="show weight in kg (default: lbs)")
    p.add_argument("--born", type=_day, metavar="YYYY-MM-DD",
                   help="your birth date, for the bio age (default: the birth month in your Zepp profile)")
    p.add_argument("--bedtime", type=_clock, default=DEFAULT_TARGETS.bedtime, metavar="HH:MM",
                   help="the sleep score's target bedtime, 24-hour (default: 23:30)")
    p.add_argument("--wake", type=_clock, default=DEFAULT_TARGETS.wake_time, metavar="HH:MM",
                   help="the sleep score's target wake time, 24-hour (default: 06:30)")
    p.add_argument("--no-color", action="store_true", help="print without colour (also: NO_COLOR=1)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _utf8_output() -> None:
    """Write UTF-8 even where the default is a legacy code page (Windows, when piped), so the charts' box
    characters and the arrows in --help can't raise UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    _utf8_output()
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="aayu-trml: %(message)s")
    err = Console(stderr=True, highlight=False)
    settings = Settings(units="kg" if args.kg else "lbs", targets=SleepTargets(args.bedtime, args.wake),
                        born=args.born)
    try:
        ds = Dataset.load(args.folder.expanduser(), settings)
    except AayuError as e:
        err.print(f"[bold red]aayu-trml:[/] {e}")
        return EXIT_USAGE

    periods = ds.periods()
    period = 0
    if args.month:
        if args.month not in periods:
            have = ", ".join(p for p in periods if p != LAST30)
            err.print(f"[bold red]aayu-trml:[/] no data for {args.month}. Months with data: {have}.")
            return EXIT_USAGE
        period = periods.index(args.month)
    view = View(tab="sleep" if args.tab == "all" else args.tab, period=period, chart=max(0, args.chart - 1))

    if args.print_ or not sys.stdout.isatty():
        out = Console(highlight=False, no_color=args.no_color or None, width=args.width, soft_wrap=False)
        tabs = TABS if args.tab == "all" else (view.tab,)
        for i, tab in enumerate(tabs):
            charts = range(len(CHARTS[tab])) if args.tab == "all" else (view.chart,)
            for c in charts:
                if i or c:
                    out.print()
                out.print(render(ds, replace(view, tab=tab, chart=c), out.width, keys=False))
        return 0

    from aayu_trml.app import AayuApp  # Textual loads only for the interactive dashboard

    AayuApp(ds, view).run()
    return 0
