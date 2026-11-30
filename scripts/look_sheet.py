"""Draw a contact sheet of sample looks so a person can check what each family changes.

Rows: training, then one row per look family. Columns: four `collect` samples, then four
`test` samples. Each cell is the fixed camera and the hand camera side by side, enlarged 3x.

    uv run python scripts/look_sheet.py
writes outputs/look_sheet.png (PickPlaceCan) and outputs/look_sheet_lift.png (Lift).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw

from mtd.env import ArmEnv
from mtd.looks import FAMILIES, SPLITS, sample_look

SAMPLES_PER_SPLIT = 4
SCALE = 3
GAP = 6
LABEL_WIDTH = 90
HEADER_HEIGHT = 22
BACKGROUND = 255
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def _cell(images: np.ndarray) -> np.ndarray:
    """Both camera pictures side by side, enlarged with nearest-neighbour so pixels stay sharp."""
    side_by_side = np.concatenate(list(images), axis=1)
    return side_by_side.repeat(SCALE, axis=0).repeat(SCALE, axis=1)


def look_sheet(task: str, seed: int = 0, look_seed: int = 0) -> np.ndarray:
    """The sheet for one task as an RGB uint8 array. Every cell uses the same starting state."""
    rng = np.random.default_rng(look_seed)
    rows: list[tuple[str, list[np.ndarray]]] = []
    env = ArmEnv(task)
    try:
        training = _cell(env.reset(seed).images)
        rows.append(("training", [training]))
        for family in FAMILIES:
            cells = []
            for split in SPLITS:
                for _ in range(SAMPLES_PER_SPLIT):
                    look = sample_look(family, split, rng)
                    cells.append(_cell(env.reset(seed, look).images))
            rows.append((family, cells))
    finally:
        env.close()

    cell_h, cell_w = training.shape[:2]
    columns = 2 * SAMPLES_PER_SPLIT
    width = LABEL_WIDTH + columns * (cell_w + GAP) + GAP  # extra gap splits collect from test
    height = HEADER_HEIGHT + len(rows) * (cell_h + GAP)
    sheet = Image.new("RGB", (width, height), (BACKGROUND,) * 3)
    draw = ImageDraw.Draw(sheet)
    for index, split in enumerate(SPLITS):
        x = LABEL_WIDTH + index * (SAMPLES_PER_SPLIT * (cell_w + GAP) + GAP)
        draw.text((x, 5), split, fill=(0, 0, 0))
    for row, (label, cells) in enumerate(rows):
        y = HEADER_HEIGHT + row * (cell_h + GAP)
        draw.text((6, y + cell_h // 2 - 6), label, fill=(0, 0, 0))
        for column, cell in enumerate(cells):
            x = LABEL_WIDTH + column * (cell_w + GAP) + (GAP if column >= SAMPLES_PER_SPLIT else 0)
            sheet.paste(Image.fromarray(cell), (x, y))
    return np.asarray(sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="starting state for every cell")
    parser.add_argument("--look-seed", type=int, default=0, help="which looks are drawn")
    args = parser.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    for task, name in [("PickPlaceCan", "look_sheet.png"), ("Lift", "look_sheet_lift.png")]:
        path = OUTPUTS / name
        iio.imwrite(path, look_sheet(task, args.seed, args.look_seed))
        print(f"wrote {path.relative_to(OUTPUTS.parent)}")


if __name__ == "__main__":
    main()
