"""The interactive dashboard: the same screens as ``--print``, driven by keys (Textual)."""

from __future__ import annotations

from dataclasses import replace

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.events import Resize
from textual.widgets import Static

from aayu_trml.model import Dataset
from aayu_trml.tabs import CHARTS, TABS, View, render

BACKGROUND = "#15171C"   # fixed and dark, so the palette reads the same in any terminal theme
H_PAD = 1                # columns of padding each side
SCROLLBAR = 1


class AayuApp(App[None]):
    """One screen: the tab bar and the current tab, redrawn on every key and resize."""

    TITLE = "aayu-trml"
    CSS = f"""
    Screen {{ background: {BACKGROUND}; }}
    #scroll {{ scrollbar-size-vertical: {SCROLLBAR}; scrollbar-background: {BACKGROUND}; }}
    #page {{ padding: 1 {H_PAD}; }}
    """
    BINDINGS = [  # noqa: RUF012 — Textual reads this class attribute
        Binding("right,l", "tab(1)", "next tab", show=False),
        Binding("left,h", "tab(-1)", "previous tab", show=False),
        Binding("full_stop", "chart(1)", "next chart", show=False),
        Binding("comma", "chart(-1)", "previous chart", show=False),
        Binding("left_square_bracket", "period(1)", "older month", show=False),
        Binding("right_square_bracket", "period(-1)", "newer month", show=False),
        Binding("t", "latest", "last 30 days", show=False),
        Binding("up,k", "night(-1)", "previous night", show=False, priority=True),
        Binding("down,j", "night(1)", "next night", show=False, priority=True),
        Binding("i", "details", "bio-age details", show=False),
        *(Binding(str(n), f"goto({n - 1})", show=False) for n in range(1, len(TABS) + 1)),
        Binding("q,escape", "quit", "quit", show=False),
    ]

    def __init__(self, ds: Dataset, view: View | None = None) -> None:
        super().__init__()
        self.ds = ds
        self.view = view or View()
        self.rendered: Text | None = None   # what's on screen, for tests

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="scroll"):
            yield Static(id="page")

    def on_mount(self) -> None:
        self.redraw()

    def on_resize(self, event: Resize) -> None:
        self.redraw(event.size.width)   # self.size can still be the old size here

    def redraw(self, columns: int | None = None) -> None:
        width = max(40, (columns or self.size.width) - 2 * H_PAD - SCROLLBAR)
        self.rendered = render(self.ds, self.view, width)
        self.query_one("#page", Static).update(self.rendered)

    def show(self, view: View) -> None:
        if view != self.view:
            self.view = view
            self.redraw()

    # ── actions ──────────────────────────────────────────────────────────────
    def action_tab(self, step: int) -> None:
        i = (TABS.index(self.view.tab) + step) % len(TABS)
        self.show(replace(self.view, tab=TABS[i], chart=0, details=False))
        self.query_one("#scroll", VerticalScroll).scroll_home(animate=False)

    def action_goto(self, i: int) -> None:
        self.action_tab(i - TABS.index(self.view.tab))

    def action_chart(self, step: int) -> None:
        n = len(CHARTS[self.view.tab])
        self.show(replace(self.view, chart=(self.view.chart + step) % n))

    def action_period(self, step: int) -> None:
        i = max(0, min(len(self.ds.periods()) - 1, self.view.period + step))
        self.show(replace(self.view, period=i, night=None))

    def action_latest(self) -> None:
        self.show(replace(self.view, period=0, night=None))

    def action_night(self, step: int) -> None:
        if self.view.tab != "sleep" or self.view.chart != 0:
            scroll = self.query_one("#scroll", VerticalScroll)
            (scroll.scroll_down if step > 0 else scroll.scroll_up)(animate=False)
            return
        hyp = self.ds.hypnogram(self.ds.periods()[self.view.period], self.view.night)
        if hyp is None:
            return
        nights = hyp["nights"]
        i = max(0, min(len(nights) - 1, nights.index(hyp["night"]) + step))
        self.show(replace(self.view, night=nights[i]))

    def action_details(self) -> None:
        if self.view.tab == "body":
            self.show(replace(self.view, details=not self.view.details))
