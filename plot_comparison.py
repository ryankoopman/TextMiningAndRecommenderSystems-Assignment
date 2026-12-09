"""Compare bootstrap runs (e.g. max_df 0.2 vs 0.01) in one figure: PQ, PC, F1* and F1 of a check
against the fraction of comparisons, mean over the bootstraps.

Usage:
    python plot_comparison.py --csv bootstrap_results.csv bootstrap_maxdf001.csv
                              --labels "max_df = 0.2" "max_df = 0.01" [--check learned]
                              [--out comparison_maxdf.png]
"""

import argparse
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

# Categorical slots 1-2 of the validated reference palette (fixed order) + distinct markers
STYLES = [{"color": "#2a78d6", "marker": "o"}, {"color": "#eb6834", "marker": "s"},
          {"color": "#1baf7a", "marker": "^"}, {"color": "#eda100", "marker": "D"}]
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e5e5e5"


def load(path, check):
    """Per (b, r): (mean, std) over the bootstraps of fraction, PQ, PC, F1* and F1 (of `check`)."""
    groups = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["check"] == check:
                groups[(int(row["b"]), int(row["r"]))].append(
                    [float(row[k]) for k in ("fraction", "PQ", "PC", "F1*", "F1")])
    return {br: (np.mean(v, axis=0), np.std(v, axis=0, ddof=1)) for br, v in groups.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--check", default="learned")
    parser.add_argument("--out", default="comparison_maxdf.png")
    parser.add_argument("--title", default="Effect of the IDF filter on the LSH trade-off (mean over bootstraps)")
    args = parser.parse_args()

    runs = [load(p, args.check) for p in args.csv]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, (k, title) in zip(axes.flat, [(1, "PQ"), (2, "PC"), (3, "F1*"),
                                          (4, f"F1 ({args.check} check)")]):
        for run, label, st in zip(runs, args.labels, STYLES):
            pts = sorted((ms for ms in run.values() if ms[0][0] > 0), key=lambda ms: ms[0][0])
            x = np.array([m[0] for m, _ in pts])
            y = np.array([m[k] for m, _ in pts])
            sd = np.array([s[k] for _, s in pts])
            # +-1 standard deviation over the bootstraps as a light band
            ax.fill_between(x, np.clip(y - sd, 0, None), y + sd, color=st["color"], alpha=0.15,
                            linewidth=0)
            ax.plot(x, y, color=st["color"], marker=st["marker"], markersize=5, linewidth=1.5,
                    label=label)
        ax.set_xscale("log")
        ax.set_xlabel("Fraction of comparisons (log scale)", color=TEXT_2)
        ax.set_title(title, color=TEXT, loc="left", fontsize=11)
        ax.grid(color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_2)
        ax.set_ylim(bottom=0)
    axes.flat[1].set_ylim(0, 1.02)
    axes.flat[3].legend(frameon=False, fontsize=9, loc="lower right")
    if args.title:                       # an empty --title= leaves the title out (e.g. for a paper)
        fig.suptitle(args.title, color=TEXT)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)

    print(f"{'b, r':<8}" + "".join(f"| {lab:<30}" for lab in args.labels))
    for br in sorted(runs[0], key=lambda x: -x[0]):
        cells = "".join(f"| {r[br][0][0]:7.2%} PC {r[br][0][2]:.3f} F1 {r[br][0][4]:.3f}  "
                        for r in runs)
        print(f"{br[0]:>3}, {br[1]:<3}{cells}")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
