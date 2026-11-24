"""LSH on the full data set for all band configurations, for several variants.

Usage:
    python run_lsh_sweep.py --data <path to TVs-all-merged.json> [--k 4] [--n-hashes 120] [--max-df 0.2]

Variants compared:
    1. baseline:      cleaned title, k-shingles
    2. df filter:     + tokens in more than max_df of the products removed before shingling
    3. df + shop:     + candidate pairs from the same web shop dropped

Prints PQ / PC / F1* per (b, r) and saves lsh_sweep.png.
No bootstrapping yet; that comes in the full evaluation.
"""

import argparse
import time

import matplotlib.pyplot as plt

from src.evaluation import scalability_metrics, true_duplicate_pairs
from src.minhash_lsh import (band_configs, drop_same_shop_pairs, lsh_candidate_pairs,
                             minhash_signatures, threshold)
from src.preprocessing import build_shingle_sets, load_products

COLORS = {"baseline": "#2a78d6", "df filter": "#eb6834", "df + shop": "#1baf7a"}


def sweep(products, true_pairs, sets, n_hashes, seed, same_shop_filter):
    M = minhash_signatures(sets, n_hashes, seed=seed)
    results = []
    for b, r in band_configs(n_hashes):
        cands = lsh_candidate_pairs(M, b, r)
        if same_shop_filter:
            cands = drop_same_shop_pairs(cands, products)
        m = scalability_metrics(cands, true_pairs, len(products))
        m.update(b=b, r=r, t=threshold(b, r))
        results.append(m)
    return results


def print_table(name, results):
    print(f"\n=== {name} ===")
    print(f"{'b':>4} {'r':>4} {'thresh':>7} {'comparisons':>12} {'fraction':>9} "
          f"{'found':>6} {'PQ':>7} {'PC':>6} {'F1*':>6}")
    for m in results:
        print(f"{m['b']:4d} {m['r']:4d} {m['t']:7.3f} {m['comparisons']:12,d} {m['fraction']:9.4f} "
              f"{m['found']:6d} {m['PQ']:7.4f} {m['PC']:6.3f} {m['F1*']:6.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to TVs-all-merged.json")
    parser.add_argument("--k", type=int, default=4, help="shingle length")
    parser.add_argument("--n-hashes", type=int, default=120,
                        help="signature length; 120 has many divisors, so many (b, r) options")
    parser.add_argument("--max-df", type=float, default=0.2,
                        help="drop title tokens that occur in more than this fraction of products")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    products = load_products(args.data)
    true_pairs = true_duplicate_pairs(products)
    print(f"{len(products)} products, {len(true_pairs)} true duplicate pairs")

    t0 = time.perf_counter()
    base_sets = build_shingle_sets(products, args.k)
    df_sets = build_shingle_sets(products, args.k, max_df=args.max_df)
    all_results = {
        "baseline": sweep(products, true_pairs, base_sets, args.n_hashes, args.seed, False),
        "df filter": sweep(products, true_pairs, df_sets, args.n_hashes, args.seed, False),
        "df + shop": sweep(products, true_pairs, df_sets, args.n_hashes, args.seed, True),
    }
    print(f"All sweeps done in {time.perf_counter() - t0:.1f}s")

    for name, results in all_results.items():
        print_table(name, results)

    # Two panels with their own measure each: PC and F1* against the fraction of comparisons
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key in zip(axes, ["PC", "F1*"]):
        for name, results in all_results.items():
            pts = sorted((m["fraction"], m[key]) for m in results if m["fraction"] > 0)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[name],
                    linewidth=2, marker="o", markersize=4, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("Fraction of comparisons (log scale)")
        ax.set_title(key)
        ax.grid(color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(frameon=False)
    fig.suptitle(f"LSH trade-off per variant (k = {args.k}, n = {args.n_hashes}, max_df = {args.max_df})")
    fig.tight_layout()
    fig.savefig("lsh_sweep.png", dpi=150)
    print("\nPlot saved to lsh_sweep.png")


if __name__ == "__main__":
    main()
