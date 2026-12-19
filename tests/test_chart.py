import pytest

from aayu_trml import chart
from aayu_trml.chart import Line


def plain_rows(text):
    return text.plain.split("\n")


def test_step_up_and_down_use_rounded_corners():
    grid = chart._step_cells([0, 0, 2, 2, 1], 3)
    rows = ["".join(c[0] if c else " " for c in grid[r]) for r in range(2, -1, -1)]
    assert rows == [
        "  ╭─╮",
        "  │ ╰",
        "──╯  ",
    ]


def test_gap_breaks_the_line_and_restarts_flat():
    grid = chart._step_cells([1, None, 0], 2)
    assert grid[1][0] == ("─", 0)
    assert grid[0][1] is None and grid[1][1] is None
    assert grid[0][2] == ("─", 2)   # no riser from before the gap


def test_ghost_is_dots_without_risers():
    grid = chart._ghost_cells([0, 2, None], 3)
    assert grid[0][0] == ("·", 0) and grid[2][1] == ("·", 1)
    assert grid[1][1] is None and all(grid[r][2] is None for r in range(3))


@pytest.mark.parametrize(("lo", "hi", "steps", "want"), [
    (51, 60, 4, (50, 60, 5)),
    (0, 477, 4, (0, 600, 200)),
    (138, 141, 2, (138, 142, 2)),
    (5, 5, 2, (4.5, 5.5, 0.5)),    # flat data still gets a range
])
def test_nice_scale(lo, hi, steps, want):
    assert chart.nice_scale(lo, hi, steps) == pytest.approx(want)


def test_stretch_gives_each_value_a_run_of_columns():
    assert chart.stretch([1, 2, 3], 6) == [1, 1, 2, 2, 3, 3]
    assert chart.stretch([], 3) == [None, None, None]


def test_every_value_label_lands_on_a_row_and_lines_fit_the_width():
    out = chart.step_chart([Line([50, 55, 60, None, 52], "red")], width=50, height=9,
                           fmt=lambda v: f"{v:.0f} bpm", ticks=[(0, "Mon"), (0.5, "Wed")], caption="HR")
    rows = plain_rows(out)
    labelled = [r for r in rows if "┤" in r]
    assert [r.split("┤")[0].strip() for r in labelled] == ["60 bpm", "55 bpm", "50 bpm"]
    assert all(len(r) <= 50 for r in rows)
    assert rows[-1].strip() == "HR"


def test_tick_labels_never_overlap():
    ticks = [(i / 10, f"Day {i}") for i in range(10)]
    out = chart.step_chart([Line([1, 2, 3], "red")], width=40, height=5, fmt=str, ticks=ticks, caption="")
    label_row = plain_rows(out)[-2]
    words = label_row.split()
    assert 2 <= label_row.count("Day") < 10                       # crowded labels are left out…
    assert set(words[0::2]) == {"Day"} and all(w.isdigit() for w in words[1::2])   # …never run together
    assert len(label_row) <= 40


def test_solid_line_draws_over_ghost():
    out = chart.step_chart([Line([1, 1], "blue"), Line([1, 1], "grey", ghost=True)], width=30, height=3,
                           fmt=str, ticks=[], caption="")
    assert "·" not in out.plain and "─" in out.plain


def test_fixed_labels_and_scale():
    out = chart.step_chart([Line([0, 6], "x")], width=40, height=7, fmt=str, ticks=[], caption="",
                           labels={6: "Awake", 0: "Deep"}, scale=(0, 6))
    rows = plain_rows(out)
    assert rows[0].startswith(" Awake ┤") and rows[6].startswith("  Deep ┤")


def test_no_values_shows_a_message():
    out = chart.step_chart([Line([None, None], "x")], width=40, height=5, fmt=str, ticks=[], caption="c")
    assert "No data for this period" in out.plain


def test_sparkline_and_bar():
    assert chart.sparkline([0, 7, 3.5]).plain == "▁█▄"
    assert chart.sparkline([2, 2]).plain == "▁▁"
    assert chart.bar(0.5, 4, "x").plain == "██░░"
    assert chart.bar(2, 3, "x", track=None).plain == "███"
