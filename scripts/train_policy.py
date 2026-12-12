"""Train a policy on the base data and save its loss curve.

The policy's settings are an entry under `policies` in configs/study.yaml. Writes
runs/<study_seed>/policies/<name>/ (policy.pt, loss.jsonl, train.json) and
outputs/loss_<name>_seed<study_seed>.png; does nothing if train.json exists. Waits while other
programs use more than half of the GPU.

    uv run python scripts/train_policy.py --study-seed 1 --policy first
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")  # files only, never a window
import matplotlib.pyplot as plt

from mtd.policy.train import TrainConfig, read_loss_log, train
from mtd.study import OUTPUTS, load_config, policy_dir, run_dir, wait_for_free_gpu


def plot_loss(records: list[dict], title: str, path) -> None:
    """Training loss against updates, log scale."""
    fig, ax = plt.subplots(figsize=(5, 3), dpi=120)
    ax.plot([r["update"] for r in records], [r["loss"] for r in records], lw=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("update")
    ax.set_ylabel("noise prediction loss")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study-seed", type=int, required=True)
    parser.add_argument("--policy", default="first", help="entry under `policies` in the config")
    args = parser.parse_args()
    settings = load_config()["policies"][args.policy]

    out = policy_dir(args.study_seed, args.policy)
    summary_path = out / "train.json"
    if summary_path.exists():
        print(f"{summary_path} exists; nothing to do")
        return

    wait_for_free_gpu()
    started = time.perf_counter()
    config = TrainConfig(lr=settings["lr"], seed=args.study_seed)
    checkpoint = train([run_dir(args.study_seed) / "base.hdf5"], out, settings["updates"], config)
    seconds = time.perf_counter() - started

    records = read_loss_log(out)
    OUTPUTS.mkdir(exist_ok=True)
    plot_loss(
        records,
        f"policy '{args.policy}', study seed {args.study_seed}",
        OUTPUTS / f"loss_{args.policy}_seed{args.study_seed}.png",
    )
    summary = {
        "settings": settings,
        "checkpoint": checkpoint.relative_to(out).as_posix(),
        "final_loss": records[-1]["loss"],
        "updates_per_second": round(settings["updates"] / seconds, 1),
        "seconds": round(seconds, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
