"""Draw the confirming run next to the seeds that suggested it, from report_seed.py's output.

Writes docs/figures/confirming_run.png. One panel per confirming comparison (protocol section
"A confirming run, planned before it is run"), each a method minus "Whole attempts" on the
unfamiliar test attempts. One row for seeds 1 to 5 and one for seeds 6 to 10: a dot per seed, a
tick at the mean, a thick line for the planned interval and a thin one for the interval in which
all seeds share one draw of test attempts. A lead is confirmed when both lines of the lower row
lie right of zero.

    uv run python scripts/report_seed.py --runs records --study-seeds 1 2 3 4 5 --budget 8000
    uv run python scripts/report_seed.py --runs records --study-seeds 6 7 8 9 10 --budget 8000
    uv run python scripts/plot_confirmation.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
import numpy as np
from confirmation_chance import CONFIRMING
from plot_result import load

from mtd.labels import COLORS, GRID, INK, SECONDARY_INK, SURFACE, display_name, style
from mtd.records import UNFAMILIAR
from mtd.study import FIGURES

# The budget the confirming run is read at.
BUDGET = 8000
# Row label -> study seeds, from top to bottom.
ROWS = {"seeds 1 to 5": [1, 2, 3, 4, 5], "seeds 6 to 10\n(confirming run)": [6, 7, 8, 9, 10]}


def difference(report: dict, method: str, baseline: str) -> dict:
    """The report's row for one method minus another on the unfamiliar test attempts."""
    rows = {**report["comparisons"], **report["added_comparisons"]}
    return rows[f"{method} - {baseline}"][UNFAMILIAR]


def plot(reports: list[dict], path) -> None:
    """One panel per confirming comparison, one row per report."""
    fig, axes = plt.subplots(
        1, len(CONFIRMING), figsize=(9, 2.6), dpi=150, sharex=True, sharey=True
    )
    for ax, (method, baseline) in zip(axes, CONFIRMING, strict=True):
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axvline(0, color=INK, lw=1)
        for y, report in enumerate(reports):
            row = difference(report, method, baseline)
            planned = 100 * np.array(row["interval"])
            shared = 100 * np.array(row["shared_attempts"]["interval"])
            seeds = 100 * np.array(list(row["per_seed"].values()))
            color = COLORS[method]
            ax.plot(shared, [y, y], color=color, lw=1.5, zorder=2)
            ax.plot(planned, [y, y], color=color, lw=7, alpha=0.45, solid_capstyle="butt", zorder=2)
            ax.plot([100 * row["estimate"]] * 2, [y - 0.17, y + 0.17], color=INK, lw=2, zorder=4)
            # Seeds with the same difference are stacked, so that every seed shows.
            earlier = [np.isclose(seeds[:i], value).sum() for i, value in enumerate(seeds)]
            ax.scatter(
                seeds,
                y - 0.3 - 0.11 * np.array(earlier),
                s=26,
                color=color,
                edgecolor=SURFACE,
                linewidth=0.8,
                zorder=3,
            )
        ax.set_title(display_name(method), fontsize=9, color=INK)
        ax.set_xlabel(
            f"points above {display_name(baseline).lower()}", fontsize=8, color=SECONDARY_INK
        )
    axes[0].set_yticks(range(len(ROWS)), list(ROWS))
    axes[0].set_ylim(len(ROWS) - 0.6, -0.6)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    path = FIGURES / "confirming_run.png"
    plot([load(seeds, BUDGET) for seeds in ROWS.values()], path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
