"""Plot completed insertion and measured runtime conditions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize_paper_matrix import read_results


def plot(root):
    rows = read_results(root)
    figure, panels = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    systems = ("chainalign", "chainalign-no-length", "bertalign", "sentalign", "vecalign")
    for position, panel in zip(("quarter", "middle"), panels, strict=True):
        for system in systems:
            points = [(ratio, rows.get(("exp04", f"{system}-{position}-{ratio:02}"), {}).get("strict_f1"))
                      for ratio in range(0, 61, 10)]
            valid = [(ratio, value) for ratio, value in points if value is not None]
            if valid:
                panel.plot(*zip(*valid), marker="o", label=system)
        panel.set(title=position, xlabel="Inserted source sentences (%)", ylim=(0, 1))
        if panel.lines:
            panel.legend()
    panels[0].set_ylabel("Strict F1")
    if any(panel.lines for panel in panels):
        figure.savefig(root / "exp04/insertion.svg", bbox_inches="tight")
    plt.close(figure)

    figure, panel = plt.subplots(figsize=(7, 5))
    for system in ("chainalign", "bertalign", "sentalign", "vecalign"):
        valid = []
        for size in (200, 1000, 5000, 10000, 14000):
            record = rows.get(("exp06", f"{system}-{size}"), {})
            median = record.get("median_seconds")
            if median is not None and median > 0:
                valid.append((size, median))
        if valid:
            panel.plot(*zip(*valid), marker="o", label=system)
    if panel.lines:
        panel.set(xlabel="Geometric mean of source and target sentence counts",
                  ylabel="Median alignment time (s)", yscale="log")
        panel.legend()
        figure.savefig(root / "exp06/runtime.svg", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)
