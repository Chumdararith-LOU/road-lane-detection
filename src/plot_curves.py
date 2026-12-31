"""Plot loss and score curves from a run's results.csv (C9)."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="results/runs/<run_id>")
    args = parser.parse_args(argv)
    table = pd.read_csv(args.run / "results.csv").rename(columns=str.strip)
    loss = [c for c in table.columns if c.endswith("loss")]
    score = [c for c in table.columns if "iou" in c.lower() or "dice" in c.lower()]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, columns, title in zip(axes, (loss, score), ("Loss", "Score")):
        table.plot(x="epoch", y=columns, ax=axis, title=title)
    figure.tight_layout()
    figure.savefig(args.run / "curves.png", dpi=120)
    print(f"-> {args.run / 'curves.png'}")


if __name__ == "__main__":
    main()
