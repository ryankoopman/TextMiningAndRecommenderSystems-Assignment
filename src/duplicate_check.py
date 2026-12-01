"""Step 2 of the method: decide which LSH candidate pairs are real duplicates.

LSH only proposes candidate pairs. As the 'optional check' of lecture 4 (slide 26) we compute an
exact similarity for each candidate pair and call it a duplicate if it reaches a threshold t.
The threshold is tuned on the training data by maximising F1.

Two similarities:
- Jaccard of the shingle sets (lecture 4)
- cosine of TF-IDF vectors of the title words (lectures 2 and 6): frequent words such as the brand
  get a low weight, rare words such as a model number a high weight
"""

import math
from collections import Counter

import numpy as np

from src.evaluation import duplicate_metrics

DEFAULT_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)   # 0.05, 0.10, ..., 0.95


def jaccard(a, b):
    """Exact Jaccard similarity |A n B| / |A u B| of two sets (lecture 4); 0 if both are empty."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def tfidf_vectors(texts):
    """One TF-IDF vector per text, as a dict word -> weight, scaled to length 1.

    TF  = count of the word in the text / count of the most frequent word in that text
    IDF = log2(N / number of texts that contain the word)
    The IDF uses no labels, so it may be computed on the test products themselves.
    """
    token_lists = [t.split() for t in texts]
    n = len(token_lists)
    doc_freq = Counter(w for tokens in token_lists for w in set(tokens))
    idf = {w: math.log2(n / c) for w, c in doc_freq.items()}

    vectors = []
    for tokens in token_lists:
        counts = Counter(tokens)
        if not counts:
            vectors.append({})
            continue
        max_count = max(counts.values())
        v = {w: (c / max_count) * idf[w] for w, c in counts.items()}
        length = math.sqrt(sum(x * x for x in v.values()))
        vectors.append({w: x / length for w, x in v.items()} if length else {})
    return vectors


def cosine(u, v):
    """Cosine similarity of two length-1 vectors: the dot product over their shared words."""
    if len(u) > len(v):
        u, v = v, u                                  # loop over the shorter vector
    return sum(x * v[w] for w, x in u.items() if w in v)


def predict_duplicates(candidates, sim, t):
    """Candidate pairs with similarity sim(i, j) >= t."""
    return {(i, j) for i, j in candidates if sim(i, j) >= t}


def tune_threshold(candidates, sim, true_pairs, grid=DEFAULT_GRID):
    """Threshold from the grid with the highest F1 on these (training) products.

    sim(i, j) is the similarity function, e.g. lambda i, j: jaccard(sets[i], sets[j]).
    Uses true_pairs (modelID), so only call this on training data.
    Returns (best_t, list of (t, F1) for every t in the grid).
    """
    # Compute each similarity once, then re-use it for every threshold
    sims = {(i, j): sim(i, j) for i, j in candidates}

    curve = []
    for t in grid:
        predicted = {pair for pair, s in sims.items() if s >= t}
        curve.append((float(t), duplicate_metrics(predicted, true_pairs)["F1"]))

    best_t = max(curve, key=lambda x: x[1])[0]   # ties: the lowest such t (first in the grid)
    return best_t, curve
