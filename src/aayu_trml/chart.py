"""Terminal charts drawn with box-drawing characters, as Rich ``Text``.

A step chart gives each value a run of columns and joins changes of level with
rounded corners (``╭╮╰╯``) and risers (``│``). Values are given one per
column (see ``stretch``); ``None`` leaves a gap. Nothing here knows about
health data.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rich.text import Text

from aayu_trml import theme

Color = str | Callable[[float], str]

SPARK = "▁▂▃▄▅▆▇█"
MIN_COLUMNS = 20


@dataclass(frozen=True)
class Line:
    """One series on a step chart: a value (or None) per column."""

    values: Sequence[float | None]
    color: Color
    ghost: bool = False   # dotted, no risers: a faint comparison drawn under the others


Cell = tuple[str, int] | None   # (glyph, column whose value colours it)


def _step_cells(rows: Sequence[int | None], height: int) -> list[list[Cell]]:
    """Glyphs for a step line through `rows` (0 = bottom row; None = gap): grid[row][column]."""
    grid: list[list[Cell]] = [[None] * len(rows) for _ in range(height)]
    prev: int | None = None
    for x, r in enumerate(rows):
        if r is None:
            prev = None
            continue
        if prev is None or prev == r:
            grid[r][x] = ("─", x)
        else:
            low, high = sorted((prev, r))
            for k in range(low + 1, high):
                grid[k][x] = ("│", x)
            if r > prev:   # up: leave the old level, arrive at the new one
                grid[prev][x], grid[r][x] = ("╯", x), ("╭", x)
            else:          # down
                grid[prev][x], grid[r][x] = ("╮", x), ("╰", x)
        prev = r
    return grid


def _ghost_cells(rows: Sequence[int | None], height: int) -> list[list[Cell]]:
    grid: list[list[Cell]] = [[None] * len(rows) for _ in range(height)]
    for x, r in enumerate(rows):
        if r is not None:
            grid[r][x] = ("·", x)
    return grid


def nice_scale(lo: float, hi: float, steps: int) -> tuple[float, float, float]:
    """A round (lo, hi, step) covering [lo, hi] in about `steps` steps of 1, 2 or 5 × 10ⁿ."""
    if hi <= lo:
        pad = abs(lo) * 0.05 or 1.0
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / max(steps, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw * (1 - 1e-9))
    return math.floor(lo / step + 1e-9) * step, math.ceil(hi / step - 1e-9) * step, step


def stretch(values: Sequence[float | None], width: int) -> list[float | None]:
    """Spread `values` (one per day, say) across `width` columns, each getting ~width/n columns."""
    n = len(values)
    if n == 0:
        return [None] * width
    return [values[min(n - 1, x * n // width)] for x in range(width)]


def column_of(i: int, n: int, width: int) -> int:
    """The first column of item `i` of `n` stretched across `width` columns."""
    return min(width - 1, math.ceil(i * width / n)) if n else 0


def step_chart(
    lines: Sequence[Line],
    *,
    width: int,
    height: int,
    fmt: Callable[[float], str],
    ticks: Sequence[tuple[float, str]],
    caption: str,
    legend: Sequence[tuple[str, str]] = (),
    labels: dict[int, str] | None = None,
    scale: tuple[float, float] | None = None,
    empty: str = "No data for this period",
) -> Text:
    """A step chart `width` characters wide (labels included).

    `ticks` are (position, label) pairs for the x axis, position running from 0
    (left edge of the plot) to 1 (right edge): item i of n is at i / n. Rows get value
    labels at round numbers, or the fixed `labels` ({row: text}) with `scale`
    as (lo, hi). `height` is a target: it is adjusted so every value label
    lands on a row.
    """
    values = [v for line in lines for v in line.values if v is not None]
    out = Text()
    gutter = _gutter(lines, fmt, labels, scale, height)
    plot = max(MIN_COLUMNS, width - gutter - 1)
    cols_ticks = [(min(plot - 1, math.ceil(pos * plot - 1e-9)), label) for pos, label in ticks if 0 <= pos <= 1]
    if not values:
        out.append(" " * gutter + empty, style=theme.DIM)
        return out

    tick_rows: dict[int, str] = {}
    if labels is not None and scale is not None:
        lo, hi = scale
        tick_rows = dict(labels)
    else:
        lo, hi, step = nice_scale(min(values), max(values), max(1, (height - 1) // 2))
        steps = max(1, round((hi - lo) / step))
        height = steps * max(1, round((height - 1) / steps)) + 1
        for k in range(steps + 1):
            tick_rows[round(k * (height - 1) / steps)] = fmt(lo + k * step)

    def row_of(v: float | None) -> int | None:
        if v is None:
            return None
        return max(0, min(height - 1, round((v - lo) / (hi - lo) * (height - 1))))

    layers = []
    for line in sorted(lines, key=lambda ln: not ln.ghost):   # ghosts first, so solid lines draw over them
        cols = stretch(line.values, plot) if len(line.values) != plot else list(line.values)
        rows = [row_of(v) for v in cols]
        cells = (_ghost_cells if line.ghost else _step_cells)(rows, height)
        layers.append((cells, cols, line.color))

    label_width = gutter - 3
    for row in range(height - 1, -1, -1):
        label = tick_rows.get(row, "")
        out.append(f" {label:>{label_width}} ", style=theme.DIM)
        out.append("┤" if label else "│", style=theme.AXIS)
        for x in range(plot):
            drawn: tuple[str, str] | None = None
            for cells, cols, color in layers:
                cell = cells[row][x]
                if cell is not None:
                    glyph, src = cell
                    value = cols[src]
                    assert value is not None
                    drawn = (glyph, color(value) if callable(color) else color)
            if drawn:
                out.append(drawn[0], style=drawn[1])
            else:
                out.append(" ")
        out.append("\n")

    axis = ["─"] * plot
    for col, _ in cols_ticks:
        axis[col] = "┬"
    out.append(" " * (gutter - 1) + "└" + "".join(axis) + "\n", style=theme.AXIS)
    out.append_text(_tick_labels(cols_ticks, gutter, plot))
    out.append("\n")
    out.append(" " * (gutter + max(0, (plot - len(caption)) // 2)) + caption, style=theme.INK)
    if legend:
        out.append("\n\n" + " " * gutter)
        col = gutter
        for i, (name, color) in enumerate(legend):
            n = len(name) + 2
            if i and col + 4 + n > width:
                out.append("\n" + " " * gutter)
                col = gutter
            elif i:
                out.append("    ")
                col += 4
            out.append("■ ", style=color)
            out.append(name, style=theme.DIM)
            col += n
    return out


def gutter_for(labels: Sequence[str]) -> int:
    """Columns the y labels take: a space, the widest label, a space, the axis."""
    return max((len(s) for s in labels), default=0) + 3


def _gutter(lines: Sequence[Line], fmt: Callable[[float], str], labels: dict[int, str] | None,
            scale: tuple[float, float] | None, height: int) -> int:
    if labels is not None:
        return gutter_for(list(labels.values()))
    values = [v for line in lines for v in line.values if v is not None]
    if not values:
        return gutter_for([])
    lo, hi, step = nice_scale(min(values), max(values), max(1, (height - 1) // 2))
    steps = max(1, round((hi - lo) / step))
    return gutter_for([fmt(lo + k * step) for k in range(steps + 1)])


def _tick_labels(ticks: Sequence[tuple[int, str]], gutter: int, plot: int) -> Text:
    """Labels centred under their ticks; one that would touch the previous label is left out."""
    out = Text()
    right = gutter + plot   # the chart's last column
    for col, label in sorted(ticks):
        start = min(max(0, gutter + col - len(label) // 2), right - len(label))
        if out.plain and start <= len(out.plain):
            continue
        out.append(" " * (start - len(out.plain)))
        out.append(label, style=theme.DIM)
    return out


def sparkline(values: Sequence[float], lo: float | None = None, hi: float | None = None,
              color: Color = theme.DIM) -> Text:
    """One block character per value, scaled between `lo` and `hi` (default: the values' range)."""
    out = Text()
    if not values:
        return out
    lo = min(values) if lo is None else lo
    hi = max(values) if hi is None else hi
    for v in values:
        level = 0 if hi <= lo else min(7, max(0, int((v - lo) / (hi - lo) * 7.999)))
        out.append(SPARK[level], style=color(v) if callable(color) else color)
    return out


def bar(fraction: float, width: int, color: str, track: str | None = theme.TRACK) -> Text:
    """A horizontal bar `width` long, filled to `fraction` (0–1); the rest is a faint track."""
    filled = max(0, min(width, round(fraction * width)))
    out = Text("█" * filled, style=color)
    if track:
        out.append("░" * (width - filled), style=track)
    return out
