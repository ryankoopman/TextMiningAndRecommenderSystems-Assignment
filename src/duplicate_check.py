"""Step 2 of the method: decide which LSH candidate pairs are real duplicates.

LSH only proposes candidate pairs. As the 'optional check' of lecture 4 (slide 26) we compute the
exact Jaccard similarity of the two shingle sets and call a pair a duplicate if it reaches a
threshold t. The threshold is tuned on the training data by maximising F1.
"""

import numpy as np

from src.evaluation import duplicate_metrics

DEFAULT_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)   # 0.05, 0.10, ..., 0.95


def jaccard(a, b):
    """Exact Jaccard similarity |A n B| / |A u B| of two sets (lecture 4); 0 if both are empty."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def predict_duplicates(candidates, sets, t):
    """Candidate pairs whose shingle sets have Jaccard similarity >= t."""
    return {(i, j) for i, j in candidates if jaccard(sets[i], sets[j]) >= t}


def tune_threshold(candidates, sets, true_pairs, grid=DEFAULT_GRID):
    """Threshold from the grid with the highest F1 on these (training) products.

    Uses true_pairs (modelID), so only call this on training data.
    Returns (best_t, list of (t, F1) for every t in the grid).
    """
    # Compute each similarity once, then re-use it for every threshold
    sims = {pair: jaccard(sets[pair[0]], sets[pair[1]]) for pair in candidates}

    curve = []
    for t in grid:
        predicted = {pair for pair, s in sims.items() if s >= t}
        curve.append((float(t), duplicate_metrics(predicted, true_pairs)["F1"]))

    best_t = max(curve, key=lambda x: x[1])[0]   # ties: the lowest such t (first in the grid)
    return best_t, curve
