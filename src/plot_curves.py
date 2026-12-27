"""Plot training/validation loss curves from a run's results.csv (C9).

Owner: Phak — card S1-09. Contracts: docs/INTERFACES.md.

    python -m src.plot_curves results/runs/baseline/results.csv

Reads both C9 formats:
- U-Net runs: train_loss, val_loss (cross-entropy + Dice).
- YOLO26n-Sem runs: train/ce_loss + train/dice_loss, and the same for val. Ultralytics also logs
  aux_loss, an extra training term that is 0 when the model gives no auxiliary output, so it is
  left out to keep the two curves comparable.
Loss values of different models are not comparable with each other; use lane IoU for that.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

FORMATS = (  # columns whose sum is the loss; "{}" is train or val
    ("{}_loss",),
    ("{}/ce_loss", "{}/dice_loss"),
)
STYLE = {"train": ("Training loss", "#257de0"), "val": ("Validation loss", "#f47230")}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def read_losses(path: Path) -> dict[str, list[float]]:
    """Return {"epoch": [...], "train": [...], "val": [...]} from either results.csv format."""
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, skipinitialspace=True)
        rows = [{key.strip(): value for key, value in row.items() if key} for row in reader]
    if not rows:
        raise ValueError(f"No epochs in {path}")
    for columns in FORMATS:
        names = {split: [column.format(split) for column in columns] for split in STYLE}
        if all(name in rows[0] for split in STYLE for name in names[split]):
            losses = {split: [sum(float(row[name]) for name in names[split]) for row in rows] for split in STYLE}
            return {"epoch": [int(float(row["epoch"])) for row in rows], **losses}
    raise ValueError(f"No known loss columns in {path}: {', '.join(rows[0])}")


def plot_losses(losses: dict[str, list[float]], output: Path, title: str) -> None:
    """Draw both loss curves and mark the epoch with the lowest validation loss."""
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    marker = "o" if len(losses["epoch"]) == 1 else None  # a one-epoch line would be invisible
    for split, (label, colour) in STYLE.items():
        ax.plot(losses["epoch"], losses[split], color=colour, linewidth=2, marker=marker, label=label)
    finite = [(loss, epoch) for loss, epoch in zip(losses["val"], losses["epoch"]) if math.isfinite(loss)]
    if finite:
        loss, epoch = min(finite)
        ax.plot(epoch, loss, "o", color=STYLE["val"][1], markersize=8, markeredgecolor="white", markeredgewidth=2,
                label=f"Lowest validation loss: {loss:.3f} (epoch {epoch})")
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Loss", color=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, labelcolor=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="A run's results.csv")
    parser.add_argument("--output", type=Path, help="Image to write (default: loss_curves.png next to results.csv)")
    parser.add_argument("--title", help="Default: the run folder's name")
    args = parser.parse_args()
    output = args.output or args.results.with_name("loss_curves.png")
    plot_losses(read_losses(args.results), output, args.title or f"Loss per epoch: {args.results.resolve().parent.name}")
    print(output)


if __name__ == "__main__":
    main()
