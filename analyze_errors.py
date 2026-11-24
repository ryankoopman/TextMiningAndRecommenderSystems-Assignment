"""Error analysis of the Jaccard duplicate check (full data, in-sample).

Usage:
    python analyze_errors.py --data TVs-all-merged.json [--b 60] [--r 2] [--t 0.45]

Prints the false positives with the highest Jaccard and the true duplicates with the lowest
Jaccard, showing the titles as the method sees them (cleaned and document-frequency filtered).
Purpose: find out why the shingle-Jaccard check reaches only F1 ~0.20.
"""

import argparse
from collections import Counter

from src.duplicate_check import jaccard
from src.evaluation import true_duplicate_pairs
from src.minhash_lsh import drop_same_shop_pairs, lsh_candidate_pairs, minhash_signatures
from src.preprocessing import (build_shingle_sets, clean_title, document_frequency,
                               drop_frequent_tokens, load_products)


def show(pairs, products, texts, title, n):
    print(f"\n=== {title} (showing {min(n, len(pairs))} of {len(pairs)}) ===")
    for s, i, j in pairs[:n]:
        print(f"J={s:.2f}  {products[i]['shop']:<12} {products[i]['modelID']:<16} | {texts[i]}")
        print(f"        {products[j]['shop']:<12} {products[j]['modelID']:<16} | {texts[j]}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-hashes", type=int, default=120)
    parser.add_argument("--max-df", type=float, default=0.2)
    parser.add_argument("--b", type=int, default=60)
    parser.add_argument("--r", type=int, default=2)
    parser.add_argument("--t", type=float, default=0.45)
    parser.add_argument("--show", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    products = load_products(args.data)
    true_pairs = true_duplicate_pairs(products)

    # The filtered title text, as the method sees it (same steps as build_shingle_sets)
    cleaned = [clean_title(p["title"]) for p in products]
    df = document_frequency(cleaned)
    texts = [drop_frequent_tokens(t, df, args.max_df) for t in cleaned]

    sets = build_shingle_sets(products, args.k, max_df=args.max_df)
    M = minhash_signatures(sets, args.n_hashes, seed=args.seed)
    cands = drop_same_shop_pairs(lsh_candidate_pairs(M, args.b, args.r), products)

    sims = {(i, j): jaccard(sets[i], sets[j]) for i, j in cands}
    predicted = {pair for pair, s in sims.items() if s >= args.t}

    fp = sorted(((s, i, j) for (i, j), s in sims.items()
                 if s >= args.t and (i, j) not in true_pairs), reverse=True)
    rejected = sorted((s, i, j) for (i, j), s in sims.items()
                      if s < args.t and (i, j) in true_pairs)
    missed_by_lsh = true_pairs - cands

    print(f"b={args.b}, r={args.r}, t={args.t}: {len(cands):,} candidates, "
          f"{len(predicted):,} predicted duplicates")
    print(f"  true positives:                   {len(predicted & true_pairs)}")
    print(f"  false positives:                  {len(fp)}")
    print(f"    of which identical titles:      {sum(texts[i] == texts[j] for _, i, j in fp)}")
    print(f"  duplicates rejected by check:     {len(rejected)}")
    print(f"  duplicates never proposed by LSH: {len(missed_by_lsh)} "
          f"(of which same-shop: {sum(products[i]['shop'] == products[j]['shop'] for i, j in missed_by_lsh)})")

    show(fp, products, texts, "False positives, highest Jaccard first", args.show)
    show(rejected, products, texts, "Rejected true duplicates, lowest Jaccard first", args.show)

    print("=== Rejected true duplicates per shop pair ===")
    shop_pairs = Counter(tuple(sorted((products[i]["shop"], products[j]["shop"])))
                         for _, i, j in rejected)
    for (a, b), c in shop_pairs.most_common():
        print(f"  {a} - {b}: {c}")


if __name__ == "__main__":
    main()
