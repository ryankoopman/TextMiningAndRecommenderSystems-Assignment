"""Scalability metrics from the assignment: pair quality, pair completeness, F1*."""

from collections import defaultdict
from itertools import combinations
from math import comb


def true_duplicate_pairs(products):
    """All pairs (i, j), i < j, of products with the same modelID (gold standard)."""
    clusters = defaultdict(list)
    for i, p in enumerate(products):
        clusters[p["modelID"]].append(i)
    return {pair for idx in clusters.values() for pair in combinations(sorted(idx), 2)}


def scalability_metrics(candidates, true_pairs, n_products):
    """Pair quality, pair completeness, F1* and fraction of comparisons for a set of candidate pairs."""
    n_comparisons = len(candidates)
    found = len(candidates & true_pairs)

    pq = found / n_comparisons if n_comparisons else 0.0          # duplicates found / comparisons made
    pc = found / len(true_pairs) if true_pairs else 0.0           # duplicates found / total duplicates
    f1_star = 2 * pq * pc / (pq + pc) if (pq + pc) else 0.0
    fraction = n_comparisons / comb(n_products, 2)                # comparisons made / all possible

    return {"comparisons": n_comparisons, "found": found, "PQ": pq, "PC": pc,
            "F1*": f1_star, "fraction": fraction}


def duplicate_metrics(predicted, true_pairs):
    """Precision, recall and F1 of the final duplicate prediction (pairs, as in the assignment).

    TP = predicted and real duplicate, FP = predicted but not a duplicate,
    FN = real duplicate not predicted (also those LSH never proposed as a candidate).
    """
    tp = len(predicted & true_pairs)
    precision = tp / len(predicted) if predicted else 0.0       # TP / (TP + FP)
    recall = tp / len(true_pairs) if true_pairs else 0.0        # TP / (TP + FN)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"TP": tp, "precision": precision, "recall": recall, "F1": f1}
