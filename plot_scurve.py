"""Does our LSH behave as lecture 4 predicts? Measured vs theoretical S-curve.

For every pair of products (non-empty shingle sets) we compute the exact Jaccard similarity s and
whether banding makes the pair a candidate. Per similarity bin, the measured fraction of candidates
is compared with the theoretical probability 1 - (1 - s^r)^b (L4, slides 62-63).
No labels are used; the same-shop rule is off, so only the LSH step is measured.

Usage:
    python plot_scurve.py --data TVs-all-merged.json [--k 5] [--max-df 0.005] [--n-hashes 120]
"""

import argparse
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

from src.duplicate_check import jaccard
from src.minhash_lsh import lsh_candidate_pairs, minhash_signatures, threshold
from src.preprocessing import build_shingle_sets, load_products

CONFIGS = [(60, 2), (30, 4), (15, 8)]
# Categorical slots 1-3 of the validated reference palette, fixed order, distinct markers
STYLES = [{"color": "#2a78d6", "marker": "o"}, {"color": "#eb6834", "marker": "s"},
          {"color": "#1baf7a", "marker": "^"}]
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e5e5e5"
BIN = 0.05
MIN_PAIRS = 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-df", type=float, default=0.005)
    parser.add_argument("--n-hashes", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="scurve.png")
    args = parser.parse_args()

    products = load_products(args.data)
    sets = build_shingle_sets(products, args.k, max_df=args.max_df)
    M = minhash_signatures(sets, args.n_hashes, seed=args.seed)
    cols = [i for i, s in enumerate(sets) if s]          # empty sets get no buckets

    pairs = list(combinations(cols, 2))
    sims = np.array([jaccard(sets[i], sets[j]) for i, j in pairs])
    bins = np.minimum((sims / BIN).astype(int), int(1 / BIN) - 1)
    print(f"{len(pairs):,} pairs; {np.mean(sims == 0):.1%} have Jaccard 0")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    s_grid = np.linspace(0, 1, 200)
    for (b, r), st in zip(CONFIGS, STYLES):
        cands = lsh_candidate_pairs(M, b, r)
        is_cand = np.array([p in cands for p in pairs])
        xs, ys = [], []
        print(f"\nb={b}, r={r} (t_LSH ~ {threshold(b, r):.2f}); Jaccard-0 pairs that are candidates: "
              f"{is_cand[sims == 0].sum()}")
        print(f"  {'bin':<11} {'pairs':>9} {'measured':>9} {'theory':>7}")
        for k in range(int(1 / BIN)):
            mask = bins == k
            if mask.sum() < MIN_PAIRS:
                continue
            s_mid = (k + 0.5) * BIN
            measured = is_cand[mask].mean()
            # theory averaged over the actual similarities in the bin
            theory = np.mean(1 - (1 - sims[mask] ** r) ** b)
            xs.append(sims[mask].mean())
            ys.append(measured)
            print(f"  {k * BIN:.2f}-{(k + 1) * BIN:.2f} {mask.sum():9,d} {measured:9.3f} {theory:7.3f}")
        label = f"b={b}, r={r} (t ≈ {threshold(b, r):.2f})"
        ax.plot(s_grid, 1 - (1 - s_grid ** r) ** b, color=st["color"], linewidth=1.5)
        ax.plot(xs, ys, linestyle="none", color=st["color"], marker=st["marker"], markersize=6,
                label=label)

    ax.plot([], [], color=TEXT_2, linewidth=1.5, label="theory 1 - (1 - s^r)^b")
    ax.set_xlabel("Jaccard similarity of the shingle sets", color=TEXT_2)
    ax.set_ylabel("Probability of becoming a candidate", color=TEXT_2)
    ax.set_title("Measured (markers) vs theoretical S-curve (lines)", color=TEXT, loc="left",
                 fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
