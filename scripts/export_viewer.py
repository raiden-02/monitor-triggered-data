"""Export the attempt viewer's data: a few starting situations under every collection method.

Reads one study seed's collection runs at one budget (runs/<seed>/collect/<method>_<budget>.*),
the first policy's thresholds and every continued policy's training and test files, and writes
viewer/data/study.json plus one WebP sprite sheet per situation and method (mtd.viewer). The
monitor's score past each takeover is computed with the first policy (policies/first/policy.pt)
and its failure monitor (monitor_failure.pt) on the CPU, in one thread, so the output is the same
on any machine. Open the viewer through a local static server:

    uv run python scripts/export_viewer.py
    uv run python -m http.server --directory viewer 8765
"""

from __future__ import annotations

import argparse

from plot_result import _COLORS, _LOOK_NAMES, _NAMES

from mtd.looks import FAMILIES
from mtd.seeds import TRAINING
from mtd.study import ROOT, run_dir
from mtd.viewer import Labels, export, first_policy_scorer

OUT = ROOT / "viewer" / "data"
# Seeds 1 to 5 make up the reported study (docs/results.md).
STUDY_SEED_COUNT = 5


def display_name(name: str) -> str:
    """A figure label as one line starting with a capital: "Failure monitor, from the start"."""
    line = name.replace("\n", " ")
    return line[0].upper() + line[1:]


def labels() -> Labels:
    return Labels(
        names={key: display_name(name) for key, name in _NAMES.items()},
        colors=dict(_COLORS),
        looks={family: _LOOK_NAMES.get(family, family) for family in (TRAINING, *FAMILIES)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, default=1)
    parser.add_argument("--budget", type=int, default=8000)
    parser.add_argument(
        "--conditions",
        type=int,
        nargs="+",
        default=[0, 13, 2, 57, 4, 5],
        help="collection condition indices shown as situations, in button order",
    )
    parser.add_argument("--every", type=int, default=2, help="steps between shown frames")
    parser.add_argument("--quality", type=int, default=60, help="WebP quality, 0 to 100")
    args = parser.parse_args()

    study, difference = export(
        run_dir(args.study_seed),
        OUT,
        study_seed=args.study_seed,
        study_seed_count=STUDY_SEED_COUNT,
        budget=args.budget,
        conditions=args.conditions,
        every=args.every,
        quality=args.quality,
        labels=labels(),
        scorer=first_policy_scorer(args.study_seed),
    )
    sheets = len(study["situations"]) * len(study["methods"])
    size = sum(path.stat().st_size for path in OUT.iterdir())
    print(f"largest relative difference, recomputed against recorded score: {difference:.2e}")
    print(f"wrote study.json and {sheets} sprite sheets to viewer/data ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
