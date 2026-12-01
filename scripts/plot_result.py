"""Draw the study figures from the reports written by report_seed.py.

Reads outputs/<name>_budget<budget>.json for every given budget and writes three pictures to
docs/figures/:

unfamiliar_success.png   Successes on the unfamiliar test attempts. One panel per budget, one
                         column per policy, one dot per study seed, a line joining each seed's
                         dots (every policy of a seed faces the same test attempts), and a bar at
                         the mean over seeds.
success_by_look.png      At the largest budget: per kind of look, the share of test attempts
                         each policy passed over all seeds, with one dot per seed.
surface_steps.png        Per method and seed: expert steps recorded in surface looks against
                         surface test attempts passed, from no new data through each budget.

A method of `mtd.collect.ADDED_METHODS` is drawn as a further policy wherever a report holds it
(report_seed.py includes it once its files exist for every seed); its line in surface_steps.png
needs it in every budget's report.

    uv run python scripts/report_seed.py --study-seeds 1 2 3 --budget 4000
    uv run python scripts/report_seed.py --study-seeds 1 2 3 --budget 8000
    uv run python scripts/plot_result.py --study-seeds 1 2 3 --budgets 4000 8000
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
import numpy as np

from mtd.collect import ADDED_METHODS, COLLECTION_METHODS
from mtd.looks import FAMILIES
from mtd.seeds import TRAINING
from mtd.study import FIGURES, NO_NEW_DATA, report_path

UNFAMILIAR = "unfamiliar"
SURFACES = "surfaces"
# The policies every report holds; `policies` adds the added methods a report holds.
PLANNED_POLICIES = (NO_NEW_DATA, *COLLECTION_METHODS)
_NAMES = {
    NO_NEW_DATA: "no new data",
    "whole": "whole attempts",
    "novelty_monitor": "novelty monitor",
    "failure_monitor": "failure monitor",
    "random_time": "random time",
    "failure_restart": "failure monitor,\nfrom the start",
}
# Names under the columns of unfamiliar_success.png: one word per line, except where that
# would make a column label taller than the others need.
_TICK_NAMES = {
    **{policy: name.replace(" ", "\n") for policy, name in _NAMES.items()},
    "failure_restart": "failure\nmonitor,\nfrom the start",
}
# One colour per policy, the same in every picture.
_COLORS = {
    NO_NEW_DATA: "#898781",
    "whole": "#2a78d6",
    "novelty_monitor": "#eb6834",
    "failure_monitor": "#1baf7a",
    "random_time": "#eda100",
    "failure_restart": "#e87ba4",
}
# Width of one policy's column, in inches, and height of one policy's bar row.
_COLUMN_WIDTH = 4.6 / len(PLANNED_POLICIES)
_ROW_HEIGHT = 2.6 / len(PLANNED_POLICIES)
_LOOK_NAMES = {TRAINING: "training look", "mixed": "several at once"}
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_SECONDARY_INK = "#52514e"
_GRID = "#e1e0d9"
_SEED_LINE = "#c3c2b7"


def load(study_seeds: list[int], budget: int) -> dict:
    """The report of one budget."""
    path = report_path(study_seeds, budget).with_suffix(".json")
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run report_seed.py for budget {budget}")
    return json.loads(path.read_text())


def policies(report: dict) -> tuple[str, ...]:
    """The policies of one report: no new data, the planned methods, then any added method."""
    first = next(iter(report["per_seed"].values()))
    return (*PLANNED_POLICIES, *(m for m in ADDED_METHODS if m in first["success"]))


def successes(report: dict, policy: str, group: str) -> np.ndarray:
    """Per study seed: test attempts of one group of looks that one policy passed."""
    return np.array(
        [
            per_seed["success"][policy][group]["successes"]
            for per_seed in report["per_seed"].values()
        ]
    )


def attempts(report: dict, group: str) -> int:
    """Test attempts of one group of looks, per study seed."""
    first = next(iter(report["per_seed"].values()))
    return first["success"][NO_NEW_DATA][group]["attempts"]


def style(ax) -> None:
    ax.set_facecolor(_SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(_SEED_LINE)
    ax.tick_params(colors=_SECONDARY_INK, labelsize=8)


def plot_unfamiliar(reports: dict[int, dict], path) -> None:
    """Dots per seed and a bar at the mean, per policy, one panel per budget."""
    columns = max(len(policies(report)) for report in reports.values())
    fig, axes = plt.subplots(
        1, len(reports), figsize=(_COLUMN_WIDTH * columns * len(reports), 3.9), dpi=150, sharey=True
    )
    for ax, (budget, report) in zip(np.atleast_1d(axes), reports.items(), strict=True):
        shown = policies(report)
        x = np.arange(len(shown))
        passed = np.stack([successes(report, policy, UNFAMILIAR) for policy in shown])
        style(ax)
        ax.grid(axis="y", color=_GRID, lw=0.6)
        ax.set_axisbelow(True)
        for seed_row in passed.T:
            ax.plot(x, seed_row, color=_SEED_LINE, lw=1, zorder=1)
        for i, policy in enumerate(shown):
            ax.scatter(
                np.full(passed.shape[1], x[i]),
                passed[i],
                s=34,
                color=_COLORS[policy],
                edgecolor=_SURFACE,
                linewidth=1,
                zorder=3,
            )
            mean = passed[i].mean()
            ax.plot([x[i] - 0.3, x[i] + 0.3], [mean, mean], color=_INK, lw=2, zorder=2)
            ax.text(x[i] + 0.34, mean, f"{mean:.0f}", va="center", fontsize=8, color=_INK)
        ax.set_xticks(x, [_TICK_NAMES[policy] for policy in shown])
        ax.set_xlim(-0.6, len(shown) - 0.2)
        ax.set_title(f"{budget:,} expert steps per method", fontsize=9, color=_INK)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel(
        f"unfamiliar test attempts passed, of {attempts(next(iter(reports.values())), UNFAMILIAR)}",
        fontsize=8,
        color=_SECONDARY_INK,
    )
    first.plot([], [], "o", color=_SECONDARY_INK, ms=5, label="one study seed")
    first.plot([], [], color=_SEED_LINE, lw=1, label="the same seed")
    first.plot([], [], color=_INK, lw=2, label="mean of the seeds")
    first.legend(fontsize=7, frameon=False, loc="upper left")
    fig.patch.set_facecolor(_SURFACE)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_by_look(report: dict, path) -> None:
    """Per kind of look: share passed over all seeds as a bar, and one dot per seed."""
    groups = (TRAINING, *FAMILIES)
    shown = policies(report)
    fig, axes = plt.subplots(
        1, len(groups), figsize=(11.5, _ROW_HEIGHT * len(shown)), dpi=150, sharey=True
    )
    y = np.arange(len(shown))
    for ax, group in zip(axes, groups, strict=True):
        style(ax)
        ax.grid(axis="x", color=_GRID, lw=0.6)
        ax.set_axisbelow(True)
        per_seed_attempts = attempts(report, group)
        for i, policy in enumerate(shown):
            share = successes(report, policy, group) / per_seed_attempts
            ax.barh(y[i], share.mean(), height=0.62, color=_COLORS[policy])
            ax.scatter(share, np.full(len(share), y[i]), s=9, color=_INK, zorder=3, clip_on=False)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "half", "all"])
        ax.set_title(
            f"{_LOOK_NAMES.get(group, group)}\n{per_seed_attempts} attempts per seed",
            fontsize=8,
            color=_INK,
        )
    axes[0].set_yticks(y, [_NAMES[policy] for policy in shown])
    axes[0].invert_yaxis()
    fig.patch.set_facecolor(_SURFACE)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_surface_steps(reports: dict[int, dict], path) -> None:
    """Expert steps recorded in surface looks against surface test attempts passed. Per
    method, a line through the means over seeds, from no new data through each budget, and one
    small dot per seed."""
    fig, ax = plt.subplots(figsize=(5.6, 3.9), dpi=150)
    style(ax)
    ax.grid(color=_GRID, lw=0.6)
    ax.set_axisbelow(True)
    first = next(iter(reports.values()))
    start = successes(first, NO_NEW_DATA, SURFACES)
    # A line runs through every budget, so it is drawn for the methods every report holds.
    in_every_report = set.intersection(*(set(policies(report)) for report in reports.values()))
    methods = [m for m in (*COLLECTION_METHODS, *ADDED_METHODS) if m in in_every_report]
    for method in methods:
        steps = np.stack(
            [
                [
                    per_seed["collection"][method]["by_family"][SURFACES]["expert_steps"]
                    for per_seed in report["per_seed"].values()
                ]
                for report in reports.values()
            ]
        )
        passed = np.stack([successes(report, method, SURFACES) for report in reports.values()])
        ax.scatter(steps, passed, s=10, color=_COLORS[method], alpha=0.55, zorder=2)
        ax.plot(
            [0, *steps.mean(axis=1)],
            [start.mean(), *passed.mean(axis=1)],
            color=_COLORS[method],
            lw=2,
            marker="o",
            ms=6,
            markeredgecolor=_SURFACE,
            zorder=3,
        )
        ax.text(
            steps[-1].mean() + 90,
            passed[-1].mean(),
            _NAMES[method],
            fontsize=8,
            color=_INK,
            va="center",
        )
    ax.set_xlabel("expert steps recorded in surface looks", fontsize=8, color=_SECONDARY_INK)
    ax.set_ylabel(
        f"surface test attempts passed, of {attempts(first, SURFACES)}",
        fontsize=8,
        color=_SECONDARY_INK,
    )
    ax.set_xlim(-80, ax.get_xlim()[1] + 700)
    ax.set_ylim(bottom=-0.5)
    fig.patch.set_facecolor(_SURFACE)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    args = parser.parse_args()

    budgets = sorted(args.budgets)
    reports = {budget: load(args.study_seeds, budget) for budget in budgets}
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_unfamiliar(reports, FIGURES / "unfamiliar_success.png")
    plot_by_look(reports[budgets[-1]], FIGURES / "success_by_look.png")
    plot_surface_steps(reports, FIGURES / "surface_steps.png")
    print(f"wrote 3 figures to {FIGURES}")


if __name__ == "__main__":
    main()
