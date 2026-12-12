"""How the policies, methods and kinds of look are named and coloured in figures, the viewer and
the video, so that every picture uses the same words and colours.

A policy is named by the method whose data it was continued on, or `NO_NEW_DATA`.
"""

from __future__ import annotations

from mtd.seeds import TRAINING
from mtd.study import NO_NEW_DATA

# The name of each policy in figure text. A line break marks where a long name may wrap.
POLICY_NAMES = {
    NO_NEW_DATA: "no new data",
    "whole": "whole attempts",
    "novelty_monitor": "novelty monitor",
    "failure_monitor": "failure monitor",
    "random_time": "random time",
    "failure_restart": "failure monitor,\nfrom the start",
}
# Names under the columns of the results page's figures: one word per line, except where that
# would make a column label taller than the others need.
TICK_NAMES = {
    **{policy: name.replace(" ", "\n") for policy, name in POLICY_NAMES.items()},
    "failure_restart": "failure\nmonitor,\nfrom the start",
}
# Names under the columns of the quick figure report_seed.py writes next to its report, which
# is narrower than the results page's figures.
REPORT_TICK_NAMES = {
    NO_NEW_DATA: "no new data",
    "whole": "whole",
    "novelty_monitor": "novelty\nmonitor",
    "failure_monitor": "failure\nmonitor",
    "random_time": "random\ntime",
    "failure_restart": "failure,\nfrom start",
}
# One colour per policy, the same in every picture.
COLORS = {
    NO_NEW_DATA: "#898781",
    "whole": "#2a78d6",
    "novelty_monitor": "#eb6834",
    "failure_monitor": "#1baf7a",
    "random_time": "#eda100",
    "failure_restart": "#e87ba4",
}
# Kinds of look whose figure name differs from their family name.
LOOK_NAMES = {TRAINING: "training look", "mixed": "several at once"}

# The kind of look several figures single out, to follow one change of the scene closely.
SURFACES = "surfaces"

SURFACE = "#fcfcfb"  # the background
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
GRID = "#e1e0d9"
SEED_LINE = "#c3c2b7"  # lines joining one study seed's values, and the axes


def look_name(family: str) -> str:
    """The name of a kind of look in figure text."""
    return LOOK_NAMES.get(family, family)


def one_line_name(policy: str) -> str:
    """The name of a policy on one line: "failure monitor, from the start"."""
    return POLICY_NAMES[policy].replace("\n", " ")


def display_name(policy: str) -> str:
    """The name of a policy on one line, starting with a capital: "Failure monitor, from the
    start", as the viewer, the video and the tables of docs/results.md name it."""
    line = one_line_name(policy)
    return line[0].upper() + line[1:]


def style(ax) -> None:
    """The background, frame and tick colours every matplotlib figure of the study shares."""
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SEED_LINE)
    ax.tick_params(colors=SECONDARY_INK, labelsize=8)
