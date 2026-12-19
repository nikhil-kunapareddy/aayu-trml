import asyncio

import pytest

from aayu_trml.app import AayuApp
from aayu_trml.cli import main
from aayu_trml.model import Dataset


def test_print_all_tabs(export, capsys):
    assert main([str(export), "--print", "--tab", "all", "--width", "80", "--no-color"]) == 0
    out = capsys.readouterr().out
    for tab in ("SLEEP", "EFFORT", "STEPS", "BEATS", "BODY"):
        assert tab in out
    assert "\x1b[" not in out


def test_parent_folder_and_month(export, capsys):
    assert main([str(export.parent), "--print", "--tab", "steps", "--month", "2026-04", "--no-color"]) == 0
    assert "April 2026" in capsys.readouterr().out


@pytest.mark.parametrize(("args", "says"), [
    (["--month", "2020-01"], "no data for 2020-01"),
    (["--tab", "sleep"], None),
])
def test_month_without_data(export, capsys, args, says):
    code = main([str(export), "--print", "--no-color", *args])
    err = capsys.readouterr().err
    if says:
        assert code == 2 and says in err
    else:
        assert code == 0 and not err


def test_missing_folder_is_a_clear_error(tmp_path, capsys):
    assert main([str(tmp_path / "nope"), "--print"]) == 2
    assert "doesn't exist" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [
    ["--bedtime", "25:00"], ["--wake", "7am"], ["--born", "1990-13-01"], ["--month", "26-1"],
])
def test_bad_flags_exit_with_usage(export, bad):
    with pytest.raises(SystemExit) as e:
        main([str(export), *bad])
    assert e.value.code == 2


def test_app_keys(export):
    async def drive():
        app = AayuApp(Dataset.load(export))
        async with app.run_test(size=(90, 40)) as pilot:
            assert app.view.tab == "sleep" and "SLEEP" in app.rendered.plain
            await pilot.press("up")
            assert app.view.night is not None and "night 8 of 9" in app.rendered.plain
            await pilot.press("full_stop", "full_stop", "full_stop")
            assert app.view.chart == 0                       # three sleep charts wrap round
            await pilot.press("right")
            assert app.view.tab == "effort" and "EFFORT" in app.rendered.plain
            await pilot.press("left_square_bracket")
            assert app.view.period == 1 and "May 2026" in app.rendered.plain
            await pilot.press("left_square_bracket", "left_square_bracket")
            assert app.view.period == 2                      # stops at the oldest month
            await pilot.press("t", "5", "i")
            assert (app.view.tab, app.view.period, app.view.details) == ("body", 0, True)
            await pilot.press("right")
            assert app.view.tab == "sleep"                   # wraps round
            await pilot.resize_terminal(60, 30)
            await pilot.pause()
            assert max(len(line) for line in app.rendered.plain.split("\n")) <= 57
            await pilot.press("q")

    asyncio.run(drive())


def test_legacy_code_page_output_becomes_utf8(monkeypatch):
    import io
    import sys

    from aayu_trml.cli import _utf8_output

    raw = io.BytesIO()
    legacy = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")   # a piped stdout on Windows
    monkeypatch.setattr(sys, "stdout", legacy)
    _utf8_output()
    print("←/→ ╭─╮", file=sys.stdout)
    sys.stdout.flush()
    assert raw.getvalue().decode("utf-8") == "←/→ ╭─╮\n"
