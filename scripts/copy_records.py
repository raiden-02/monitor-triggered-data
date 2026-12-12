"""Copy the small result files of some study seeds from runs/ to records/, at the same paths.

Copies every .json file below runs/<seed>/ except the logs folder: collection summaries,
training summaries, thresholds and test results, everything report_seed.py reads. A file that
names a folder of this computer is refused, and then nothing is copied, so that records/, which
is kept in the repository, never holds a local path.

    uv run python scripts/copy_records.py
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from mtd.study import PILOT_SEED, RECORDS, RUNS, run_dir

# A Windows user folder, written with single or JSON-escaped backslashes.
_USER_FOLDER = re.compile(r"\\+Users\\+", re.IGNORECASE)


def local_path_in(path: Path) -> bool:
    """Whether the file holds a user folder or this computer's home folder."""
    text = path.read_text(encoding="utf-8")
    home = str(Path.home())
    homes = (home, home.replace("\\", "\\\\"), Path.home().as_posix())
    return bool(_USER_FOLDER.search(text)) or any(h in text for h in homes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seeds", type=int, nargs="+", default=[PILOT_SEED, 1, 2, 3, 4, 5])
    args = parser.parse_args()

    files = [
        path
        for seed in args.study_seeds
        for path in sorted(run_dir(seed).rglob("*.json"))
        if "logs" not in path.relative_to(run_dir(seed)).parts
    ]
    refused = [path for path in files if local_path_in(path)]
    if refused:
        raise SystemExit("holds a local path, nothing copied:\n" + "\n".join(map(str, refused)))
    for path in files:
        target = RECORDS / path.relative_to(RUNS)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    size = sum(path.stat().st_size for path in files)
    print(f"copied {len(files)} files, {size / 1e6:.1f} MB, to {RECORDS.name}/")


if __name__ == "__main__":
    main()
