# aayu-trml

[![CI](https://github.com/nikhil-kunapareddy/aayu-trml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nikhil-kunapareddy/aayu-trml/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Your Zepp (Amazfit) health export as charts in the terminal: sleep, effort,
steps, heart rate and body, one big chart at a time. It's the terminal sibling
of the [Aayu](https://github.com/nikhil-kunapareddy/aayu) Mac app and uses the
same maths, so the sleep score, bio age and averages match.

```
 ‹    SLEEP    effort    steps    beats    body    ›
      ━━━━━
 Tue 18 Nov · 11:42 PM → 6:51 AM · night 30 of 30

 Score 82 ▲4    Asleep 7h 09m    Deep 1h 22m    Woke 3×

 Awake ┤──╮                              ╭─╮      ╭─
   REM ┤  │               ╭───╮          │ ╰────╮ │
 Light ┤  ╰────╮      ╭───╯   ╰───╮   ╭──╯      ╰─╯
  Deep ┤       ╰──────╯           ╰───╯
       └┬──────────┬──────────┬──────────┬─────────┬
      11 PM      1 AM       3 AM       5 AM      7 AM
                      Sleep breakdown

 Last 14 nights  ▅▆▄▇▆▅▃▆▇▆▅▆▇▆   avg 7h 02m
```
<sub>Made-up numbers. In a terminal it's in colour.</sub>

## Install

Needs Python 3.11 or later and [pipx](https://pipx.pypa.io/).

```bash
pipx install git+https://github.com/nikhil-kunapareddy/aayu-trml
```

Or from a clone: `pipx install .`

## Use

1. In the Zepp app on your phone, go to **Profile › Settings › Account** (in
   some versions, **Privacy**) and choose **Export data**.
2. Save the export to your computer and unzip it.
3. Run:

```bash
aayu-trml ~/Downloads/1234567890_1700000000000   # the unzipped export
aayu-trml ~/zepp                                  # or a folder of exports: the newest is used
```

| Key | Does |
| --- | --- |
| `←` `→` (or `h` `l`, `1`–`5`) | switch tab: sleep, effort, steps, beats, body |
| `.` `,` | next / previous chart in the tab |
| `[` `]` | older / newer month (it opens on the last 30 days) |
| `t` | back to the last 30 days |
| `↑` `↓` | previous / next night (sleep breakdown); scroll elsewhere |
| `i` | how the bio age works, and its sources (body tab) |
| `q` | quit |

| Flag | Does |
| --- | --- |
| `--tab TAB` | open on a tab |
| `--month YYYY-MM` | open on a month |
| `--print` | print the tab and exit (automatic when output is piped); `--tab all` prints every chart |
| `--width N`, `--no-color` | for `--print` (`NO_COLOR=1` works too) |
| `--kg` | weight in kg (default lbs) |
| `--born YYYY-MM-DD` | birth date for the bio age (default: the birth month in your Zepp profile) |
| `--bedtime HH:MM`, `--wake HH:MM` | the sleep score's targets (default 23:30 and 06:30) |

## What's in each tab

- **sleep**: the sleep score, a night's stages (hypnogram), hours asleep per
  night, and the stage mix.
- **effort**: calories per day with a 7-day average, and workouts per week.
- **steps**: steps per day against the period before (dotted), and a 26-week
  trend.
- **beats**: resting heart rate per day (each day's lowest 5% of readings), and
  a 26-week trend.
- **body**: weight over 12 months, and the bio age with what each marker adds.

How the numbers are read:

- The export's newest day is left out of daily totals: a watch syncs in
  batches, so that day is usually only partly there. Sleep isn't affected.
- A day with 0 steps means the watch wasn't worn, so it shows as a gap.
- Sleep times are shown as the watch recorded them.
- The bio age is an estimate from observational studies, not a lab test.
  Press `i` on the body tab for the method, its limits and the sources.

## Privacy

Everything stays on your computer. aayu-trml reads only the folder you give
it and makes no network requests.

## Development

```bash
uv sync              # Python 3.11+, dependencies and the dev tools
uv run pytest        # tests run on made-up data only
uv run ruff check src tests
uv run aayu-trml data/ --print --tab all
```

`src/aayu_trml/engine/` is copied from the Aayu backend (`backend/aayu_backend`)
with only its imports changed (and one generic written for Python 3.11): a fix
to the maths belongs in both repos.
Keep real exports in `data/`, which git ignores.

## License

MIT, see [LICENSE](LICENSE).
