"""Colours: the one place to restyle. Rich style strings, chosen for dark terminals."""

INK = "#E2E8F0"      # values, captions
DIM = "#94A3B8"      # labels, secondary text
AXIS = "#64748B"     # axes, key hints
TRACK = "#334155"    # empty part of a bar
GHOST = "#64748B"    # the dotted comparison line

ROSE = "#FB7185"
AMBER = "#FBBF24"
EMERALD = "#34D399"

ACCENT = {
    "sleep": "#A78BFA",
    "effort": "#FBBF24",
    "steps": "#22D3EE",
    "beats": "#FB7185",
    "body": "#34D399",
}

STAGE = {"Deep": "#6366F1", "Light": "#38BDF8", "REM": "#C084FC", "Awake": "#FB7185"}

SLEEP_SHORT_H = 6.0   # under this a night is drawn rose…
SLEEP_GOOD_H = 7.0    # …at or over this, emerald; amber between


def sleep_hours(hours: float) -> str:
    """Colour for a night's hours asleep."""
    return ROSE if hours < SLEEP_SHORT_H else AMBER if hours < SLEEP_GOOD_H else EMERALD
