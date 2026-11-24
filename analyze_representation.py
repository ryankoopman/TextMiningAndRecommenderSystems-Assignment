"""Compare product representations by how well title similarity separates duplicates
from non-duplicates (AUC), and inspect near-identical non-duplicate titles.

Usage:
    python analyze_representation.py --data TVs-all-merged.json
"""

import argparse
import random
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import combinations

from src.evaluation import true_duplicate_pairs
from src.preprocessing import clean_title, load_products, shingles


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def auc(pos, neg):
    """Probability that a random duplicate pair scores higher than a random non-duplicate pair."""
    neg = sorted(neg)
    total = 0.0
    for s in pos:
        lo, hi = bisect_left(neg, s), bisect_right(neg, s)
        total += lo + 0.5 * (hi - lo)
    return total / (len(pos) * len(neg))


def document_frequency(cleaned_titles):
    """Fraction of products whose cleaned title contains each token."""
    df = Counter()
    for t in cleaned_titles:
        df.update(set(t.split()))
    n = len(cleaned_titles)
    return {tok: c / n for tok, c in df.items()}


def drop_frequent_tokens(title, df, max_df):
    """Keep only tokens that occur in at most a fraction max_df of all products (TF-IDF idea)."""
    return " ".join(tok for tok in title.split() if df.get(tok, 0) <= max_df)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    products = load_products(args.data)
    N = len(products)
    dup_pairs = sorted(true_duplicate_pairs(products))

    non_dup_pairs = []
    while len(non_dup_pairs) < 20000:
        i, j = random.sample(range(N), 2)
        if products[i]["modelID"] != products[j]["modelID"]:
            non_dup_pairs.append((i, j))

    cleaned = [clean_title(p["title"]) for p in products]
    df = document_frequency(cleaned)

    print("Most frequent tokens after cleaning (document frequency):")
    for tok, f in sorted(df.items(), key=lambda kv: -kv[1])[:15]:
        print(f"   {tok:15s} {f:.2f}")

    # Candidate representations: name -> list of sets (one per product)
    variants = {}
    for k in [3, 4, 5]:
        variants[f"cleaned, char {k}-shingles"] = [shingles(t, k) for t in cleaned]
    for max_df in [0.20, 0.10, 0.05, 0.02]:
        filtered = [drop_frequent_tokens(t, df, max_df) for t in cleaned]
        for k in [3, 4]:
            variants[f"df <= {max_df:.2f}, char {k}-shingles"] = [shingles(t, k) for t in filtered]
    variants["cleaned, word tokens"] = [set(t.split()) for t in cleaned]

    print(f"\n{'representation':34s} {'dup mean':>9} {'non-dup mean':>13} {'AUC':>6} {'empty sets':>11}")
    for name, sets in variants.items():
        d = [jaccard(sets[i], sets[j]) for i, j in dup_pairs]
        n = [jaccard(sets[i], sets[j]) for i, j in non_dup_pairs]
        empty = sum(1 for s in sets if not s)
        print(f"{name:34s} {sum(d)/len(d):9.3f} {sum(n)/len(n):13.3f} {auc(d, n):6.3f} {empty:11d}")

    # Non-duplicates with (nearly) identical cleaned titles
    print("\nNon-duplicate pairs with identical cleaned titles (first 20):")
    by_title = {}
    for i, t in enumerate(cleaned):
        by_title.setdefault(t, []).append(i)
    shown = 0
    for t, idx in by_title.items():
        for i, j in combinations(idx, 2):
            if products[i]["modelID"] != products[j]["modelID"] and shown < 20:
                print(f"   '{t}'")
                print(f"      {products[i]['shop']:13s} {products[i]['modelID']:15s} {products[i]['title']}")
                print(f"      {products[j]['shop']:13s} {products[j]['modelID']:15s} {products[j]['title']}")
                shown += 1


if __name__ == "__main__":
    main()
