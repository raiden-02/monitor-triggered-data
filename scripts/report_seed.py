"""Report one budget of the study: each policy's test successes and each method's expert steps.

Reads, for every given study seed, the full-test evaluations (evaluate_policy.py --set test_full)
of the policies continued with no new data and on each method's data at this budget, each
method's collection summary (collect_round.py) and the first policy's thresholds
(fit_monitor.py). It reads them from runs/, or with `--runs records` from the copies in records/,
which hold the same .json files and are kept in the repository.

For each seed: per policy, successes out of attempts in the training look, in each unfamiliar
family and over all unfamiliar looks, with Wilson intervals; per method, the expert steps per
look family, conditions used, takeovers, the step of takeover and outcomes after takeover; per
threshold, how often the monitor fired in each look when the threshold was set. Any further
`whole_<budget>` policy that has been evaluated is listed too, to show how success grows with
the amount of expert data.

Over all given seeds: each policy's successes per look family and its success rate, and the
comparisons of protocol section 6 as paired differences in success rate (bootstrap over seeds
and test attempts, `mtd.stats.paired_difference`), plus the same differences per seed. With a
single seed the bootstrap varies only the test attempts.

A method of `mtd.collect.ADDED_METHODS` is reported only when its collection summary and its
policy's full-test evaluation exist for every given seed at this budget. It is then a further
row of every table, and its comparisons (`ADDED_COMPARISONS`) are printed after the planned ones
and stored apart from them, under "added_comparisons". For failure_restart the collection table
gives the step at which the monitor fired in place of the takeover step, which is always 0 there.

Writes outputs/<name>_budget<budget>.json and .png, where <name> is "pilot" for the pilot seed,
seed<k> for one other seed, and seeds<a>-<b>-... for several. The figure shows success with its
95 percent interval per policy, one panel for the training look and one for unfamiliar looks.
plot_result.py and plot_confirmation.py draw the figures of the results page from the .json
files.

    uv run python scripts/report_seed.py --runs records --study-seeds 1 2 3 4 5 --budget 4000
    uv run python scripts/report_seed.py --study-seeds 0 --budget 4000
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt
import numpy as np

from mtd.collect import ADDED_METHODS, PLANNED_METHODS
from mtd.labels import REPORT_TICK_NAMES
from mtd.looks import FAMILIES
from mtd.records import TEST_RESULTS, UNFAMILIAR, read_outcomes
from mtd.seeds import TRAINING
from mtd.stats import paired_difference, success_rate, wilson_interval
from mtd.study import (
    FIRST_POLICY,
    NO_NEW_DATA,
    OUTPUTS,
    ROOT,
    RUNS,
    THRESHOLD_KINDS,
    collect_dir,
    collected_name,
    policy_dir,
    report_path,
    run_dir,
)

# Protocol section 6: (a, b) for "a minus b"; the first two are the main comparisons.
COMPARISONS: tuple[tuple[str, str], ...] = (
    ("failure_monitor", "whole"),
    ("failure_monitor", "random_time"),
    ("novelty_monitor", "whole"),
    ("failure_monitor", "novelty_monitor"),
)
# Protocol section "One method added after the first result": comparisons of the added method,
# reported apart from the planned ones.
ADDED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("failure_restart", "failure_monitor"),
    ("failure_restart", "whole"),
)
# Summary entries left out of the report: the per-attempt lists stay in the collection files.
_PER_ATTEMPT_LISTS = ("takeover_steps", "fired_steps")


def added_methods(runs: Path, study_seeds: list[int], budget: int) -> list[str]:
    """The added methods whose collection summary and full-test evaluation exist for every seed."""
    return [
        method
        for method in ADDED_METHODS
        if all(
            (collect_dir(seed, runs) / f"{collected_name(method, budget)}.json").exists()
            and (policy_dir(seed, collected_name(method, budget), runs) / TEST_RESULTS).exists()
            for seed in study_seeds
        )
    ]


def policy_names(budget: int, added: list[str]) -> dict[str, str]:
    """Row label -> policy folder name: no new data, the planned methods, then `added`."""
    return {
        NO_NEW_DATA: NO_NEW_DATA,
        **{method: collected_name(method, budget) for method in (*PLANNED_METHODS, *added)},
    }


def success_row(families: list[str], outcomes: np.ndarray) -> dict[str, dict]:
    """Per group (training look, each family, all unfamiliar): successes, attempts, interval."""
    families = np.array(families)
    groups = {TRAINING: families == TRAINING}
    groups.update({family: families == family for family in FAMILIES})
    groups[UNFAMILIAR] = families != TRAINING
    row = {}
    for group, mask in groups.items():
        successes, attempts = int(outcomes[mask].sum()), int(mask.sum())
        interval = wilson_interval(successes, attempts)
        row[group] = {
            "successes": successes,
            "attempts": attempts,
            "rate": interval.estimate,
            "interval": [interval.low, interval.high],
        }
    return row


def collection_rows(
    runs: Path, study_seed: int, budget: int, methods: list[str]
) -> dict[str, dict]:
    """Per method: the collection summary written by collect_round.py.

    The fired step is kept only for failure_restart, the method that reruns a condition with the
    expert; for the others it is always None.
    """
    rows = {}
    for method in methods:
        path = collect_dir(study_seed, runs) / f"{collected_name(method, budget)}.json"
        summary = json.loads(path.read_text())["summary"]
        left_out = (
            _PER_ATTEMPT_LISTS
            if method == "failure_restart"
            else (*_PER_ATTEMPT_LISTS, "fired_step")
        )
        rows[method] = {k: v for k, v in summary.items() if k not in left_out}
    return rows


def monitor_rows(runs: Path, study_seed: int) -> dict[str, dict]:
    """Per threshold: its value and, per look family, in how many of the attempts used to set
    the thresholds the monitor fired and how many of those attempts failed."""
    path = policy_dir(study_seed, FIRST_POLICY, runs) / "thresholds.json"
    thresholds = json.loads(path.read_text())["thresholds"]
    return {
        kind: {
            "threshold": thresholds[kind]["threshold"],
            "by_family": {
                family: {
                    key: row[key] for key in ("attempts", "failures", "fired", "fired_in_failures")
                }
                for family, row in thresholds[kind]["firing_by_family"].items()
            },
        }
        for kind in THRESHOLD_KINDS
    }


def dose_rows(runs: Path, study_seed: int) -> dict[str, dict]:
    """Every evaluated `whole_<budget>` policy of the seed, by budget, with no new data first."""
    rows = {}
    folders = [policy_dir(study_seed, NO_NEW_DATA, runs)]
    folders += sorted(
        (run_dir(study_seed, runs) / "policies").glob("whole_*"),
        key=lambda p: int(p.name.split("_")[1]),
    )
    for folder in folders:
        if (folder / TEST_RESULTS).exists():
            outcomes = read_outcomes(folder)
            budget = 0 if folder.name == NO_NEW_DATA else int(folder.name.split("_")[1])
            rows[str(budget)] = success_row(outcomes.families, outcomes.passed)
    return rows


def compare(
    stacked: dict[str, dict[str, np.ndarray]],
    pairs: Sequence[tuple[str, str]],
    seeds: list[int],
) -> dict[str, dict]:
    """Per pair (a, b): "a minus b" in success rate, per group of looks, pooled and per seed.

    `stacked[label][group]` holds one policy's test outcomes, shape (seeds, attempts).
    """
    comparisons = {}
    for a, b in pairs:
        rows = {}
        for group in (UNFAMILIAR, TRAINING):
            pooled = paired_difference(stacked[a][group], stacked[b][group])
            # Every seed runs the same test list, so the attempts are shared between seeds.
            shared = paired_difference(stacked[a][group], stacked[b][group], shared_attempts=True)
            per_seed = [
                float(stacked[a][group][i].mean() - stacked[b][group][i].mean())
                for i in range(len(seeds))
            ]
            rows[group] = {
                "estimate": pooled.estimate,
                "interval": [pooled.low, pooled.high],
                "verdict": pooled.verdict,
                "shared_attempts": {
                    "interval": [shared.low, shared.high],
                    "verdict": shared.verdict,
                },
                "per_seed": dict(zip(map(str, seeds), per_seed, strict=True)),
            }
        comparisons[f"{a} - {b}"] = rows
    return comparisons


def plot(rates: dict[str, dict[str, list[float]]], title: str, path) -> None:
    """Success with its 95 percent interval per policy; training look left, unfamiliar right."""
    labels = list(rates)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), dpi=130, sharey=True)
    for ax, group, name in zip(axes, (TRAINING, UNFAMILIAR), ("training look", "unfamiliar looks")):
        estimate = np.array([rates[label][group][0] for label in labels])
        low = np.array([rates[label][group][1] for label in labels])
        high = np.array([rates[label][group][2] for label in labels])
        x = np.arange(len(labels))
        ax.errorbar(
            x,
            estimate,
            # Clipped: an interval bound can sit a rounding error inside an estimate of 0 or 1.
            yerr=np.clip([estimate - low, high - estimate], 0.0, None),
            fmt="o",
            color="#2a6f97",
            ecolor="#2a6f97",
            elinewidth=1.2,
            capsize=3,
        )
        ax.axhline(estimate[0], color="#999999", lw=0.8, ls="--")
        ax.set_xticks(x, [REPORT_TICK_NAMES[label] for label in labels], fontsize=8)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_title(name, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("success rate")
    axes[0].set_ylim(0, 1.02)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def print_tables(report: dict) -> None:
    """The report's tables as plain text."""
    groups = [TRAINING, *FAMILIES, UNFAMILIAR]
    for study_seed, per_seed in report["per_seed"].items():
        print(f"\nstudy seed {study_seed}: successes / attempts")
        print(f"{'policy':<16}" + "".join(f"{g:>13}" for g in groups))
        for label, row in per_seed["success"].items():
            cells = "".join(f"{row[g]['successes']:>9}/{row[g]['attempts']:<3}" for g in groups)
            print(f"{label:<16}{cells}")
        print(f"\nstudy seed {study_seed}: expert steps per look family")
        print(f"{'method':<16}" + "".join(f"{g:>10}" for g in (TRAINING, *FAMILIES)))
        for method, row in per_seed["collection"].items():
            cells = "".join(
                f"{row['by_family'][g]['expert_steps']:>10}" for g in (TRAINING, *FAMILIES)
            )
            print(f"{method:<16}{cells}")
        print(f"\nstudy seed {study_seed}: collection")
        print(
            f"{'method':<16}{'conditions':>11}{'takeovers':>10}{'takeover step':>21}"
            f"{'expert succeeded':>18}"
        )
        for method, row in per_seed["collection"].items():
            # A rerun's takeover step is always 0; the step at which the monitor fired is the
            # one that says when the policy got into trouble.
            step = row["fired_step"] if "fired_step" in row else row["takeover_step"]
            quartiles = (
                "-" if step is None else f"{step['median']:g} [{step['q1']:g}, {step['q3']:g}]"
            )
            succeeded = f"{row['expert_successes_after_takeover']}/{row['attempts_with_takeover']}"
            print(
                f"{method:<16}{row['conditions_used']:>11}{row['attempts_with_takeover']:>10}"
                f"{quartiles:>21}{succeeded:>18}"
            )
        if "failure_restart" in per_seed["collection"]:
            print(
                "failure_restart: takeovers are reruns from step 0; step = where the monitor fired"
            )
        print(f"\nstudy seed {study_seed}: monitor fired / attempts when the thresholds were set")
        print(f"{'threshold':<16}" + "".join(f"{g:>10}" for g in (TRAINING, *FAMILIES)))
        for kind, row in per_seed["monitor"].items():
            cells = "".join(
                f"{row['by_family'][g]['fired']:>6}/{row['by_family'][g]['attempts']:<3}"
                for g in (TRAINING, *FAMILIES)
            )
            print(f"{kind:<16}{cells}")
        print(f"\nstudy seed {study_seed}: whole attempts by budget, successes / attempts")
        for budget, row in per_seed["whole_by_budget"].items():
            print(
                f"{budget:>6}: training {row[TRAINING]['successes']}/{row[TRAINING]['attempts']}"
                f", unfamiliar {row[UNFAMILIAR]['successes']}/{row[UNFAMILIAR]['attempts']}"
            )
    if len(report["per_seed"]) > 1:
        print("\nall seeds: successes / attempts")
        print(f"{'policy':<16}" + "".join(f"{g:>13}" for g in groups))
        for label in next(iter(report["per_seed"].values()))["success"]:
            rows = [per_seed["success"][label] for per_seed in report["per_seed"].values()]
            cells = "".join(
                f"{sum(r[g]['successes'] for r in rows):>9}/"
                f"{sum(r[g]['attempts'] for r in rows):<3}"
                for g in groups
            )
            print(f"{label:<16}{cells}")
        print("\nall seeds: expert steps per look family")
        print(f"{'method':<16}" + "".join(f"{g:>10}" for g in (TRAINING, *FAMILIES)))
        for method in next(iter(report["per_seed"].values()))["collection"]:
            rows = [per_seed["collection"][method] for per_seed in report["per_seed"].values()]
            cells = "".join(
                f"{sum(r['by_family'][g]['expert_steps'] for r in rows):>10}"
                for g in (TRAINING, *FAMILIES)
            )
            print(f"{method:<16}{cells}")
    print(
        "\ncomparisons (success rate difference, 95 percent interval; the interval with test"
        " attempts shared between seeds; then per seed)"
    )
    print_comparisons(report["comparisons"])
    if "added_comparisons" in report:
        print("\ncomparisons added after the first result, in the same format")
        print_comparisons(report["added_comparisons"])


def print_comparisons(comparisons: dict[str, dict]) -> None:
    """One line per comparison and group of looks."""
    for name, rows in comparisons.items():
        for group, row in rows.items():
            low, high = row["interval"]
            shared_low, shared_high = row["shared_attempts"]["interval"]
            per_seed = ", ".join(f"{value:+.3f}" for value in row["per_seed"].values())
            print(
                f"{name:<34}{group:<11}{row['estimate']:+.3f} [{low:+.3f}, {high:+.3f}]"
                f"  {row['verdict']:<22}  [{shared_low:+.3f}, {shared_high:+.3f}]"
                f"  {row['shared_attempts']['verdict']:<22}  {per_seed}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument(
        "--runs",
        type=Path,
        default=RUNS,
        help="folder to read run files from: runs (default) or records; a relative path is taken "
        "from the repository root",
    )
    args = parser.parse_args()
    runs = ROOT / args.runs  # an absolute path stays as it is
    seeds = args.study_seeds
    added = added_methods(runs, seeds, args.budget)
    names = policy_names(args.budget, added)

    report = {"study_seeds": seeds, "budget": args.budget, "per_seed": {}}
    # outcomes[label][group] -> (seeds, attempts) array, for the pooled numbers.
    outcomes = {label: {TRAINING: [], UNFAMILIAR: []} for label in names}
    test_seeds = None
    for study_seed in seeds:
        per_seed = {
            "success": {},
            "collection": collection_rows(
                runs, study_seed, args.budget, [*PLANNED_METHODS, *added]
            ),
            "monitor": monitor_rows(runs, study_seed),
        }
        for label, policy in names.items():
            tested = read_outcomes(policy_dir(study_seed, policy, runs))
            if test_seeds is None:
                test_seeds = tested.seeds
            if tested.seeds != test_seeds:
                raise ValueError(f"{policy} of seed {study_seed} ran another test list")
            per_seed["success"][label] = success_row(tested.families, tested.passed)
            training = np.array(tested.families) == TRAINING
            outcomes[label][TRAINING].append(tested.passed[training])
            outcomes[label][UNFAMILIAR].append(tested.passed[~training])
        per_seed["whole_by_budget"] = dose_rows(runs, study_seed)
        report["per_seed"][str(study_seed)] = per_seed

    stacked = {
        label: {group: np.stack(rows) for group, rows in groups.items()}
        for label, groups in outcomes.items()
    }
    rates = {}
    for label, groups in stacked.items():
        rates[label] = {}
        for group, values in groups.items():
            interval = success_rate(values)
            rates[label][group] = [interval.estimate, interval.low, interval.high]
    report["success_rate"] = rates
    report["comparisons"] = compare(stacked, COMPARISONS, seeds)
    added_pairs = [(a, b) for a, b in ADDED_COMPARISONS if a in added]
    if added_pairs:
        report["added_comparisons"] = compare(stacked, added_pairs, seeds)

    OUTPUTS.mkdir(exist_ok=True)
    stem = report_path(seeds, args.budget)
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1))
    seed_text = f"study seed {seeds[0]}" if len(seeds) == 1 else f"study seeds {seeds}"
    plot(
        rates,
        f"{seed_text}, budget {args.budget} expert steps; dashed: no new data",
        stem.with_suffix(".png"),
    )
    print_tables(report)


if __name__ == "__main__":
    main()
