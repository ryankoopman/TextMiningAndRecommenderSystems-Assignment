"""Own implementation of minhashing and LSH with banding (no LSH library, as required).

Follows lecture 4:
- shingles are mapped to row numbers of a sparse Boolean matrix (slides 22, 24)
- random permutations are simulated by hash functions h(r) = (a*r + b) mod p (slides 36-37)
- the signature matrix is filled in ONE pass over the rows (slides 38-40)
- signatures are split into b bands of r rows; columns that agree on a whole band
  land in the same bucket and become candidate pairs (slides 44-49)
"""

import random
from collections import defaultdict
from itertools import combinations

import numpy as np


def next_prime(n):
    """Smallest prime >= n (a prime modulus spreads hash values evenly, lecture 2)."""
    def is_prime(m):
        if m < 2:
            return False
        if m % 2 == 0:
            return m == 2
        i = 3
        while i * i <= m:
            if m % i == 0:
                return False
            i += 2
        return True

    while not is_prime(n):
        n += 1
    return n


def build_row_index(shingle_sets):
    """Map each distinct shingle to a row number and store the matrix by row.

    Returns a dict row -> list of columns (products) that have a 1 in that row.
    Storing only the 1s is the sparse representation from slide 24; organising
    it by row is the 'sort by row' step from slide 40.
    """
    vocab = {}
    rows = defaultdict(list)
    for col, s in enumerate(shingle_sets):
        for sh in sorted(s):
            r = vocab.setdefault(sh, len(vocab))
            rows[r].append(col)
    return rows, len(vocab)


def minhash_signatures(shingle_sets, n_hashes, seed=0):
    """Signature matrix M (n_hashes x n_products) using the one-pass algorithm of slide 38."""
    rows, n_rows = build_row_index(shingle_sets)
    n_cols = len(shingle_sets)

    # Range of the hash functions larger than the number of rows (slide 37) and prime
    p = next_prime(max(2 * n_rows, 3))
    rng = random.Random(seed)
    a = np.array([rng.randrange(1, p) for _ in range(n_hashes)], dtype=np.int64)
    b = np.array([rng.randrange(0, p) for _ in range(n_hashes)], dtype=np.int64)

    M = np.full((n_hashes, n_cols), np.iinfo(np.int64).max, dtype=np.int64)  # "infinity"

    for r, cols in rows.items():
        h_r = (a * r + b) % p                 # compute h_i(r) only once per row (slide 40)
        cols = np.array(cols)
        # for every column with a 1 in row r: keep the running minimum per hash function
        M[:, cols] = np.minimum(M[:, cols], h_r[:, None])
    return M


def lsh_candidate_pairs(M, b, r):
    """Candidate pairs from banding: b bands of r rows each (b * r <= n_hashes)."""
    n_hashes, n_cols = M.shape
    if b * r > n_hashes:
        raise ValueError(f"b * r = {b * r} exceeds signature length {n_hashes}")

    # A product with an empty shingle set keeps 'infinity' in every row of its signature. All such
    # products would share every bucket and become meaningless candidates, so they are skipped:
    # an empty representation has nothing to compare.
    non_empty = [col for col in range(n_cols) if M[0, col] != np.iinfo(np.int64).max]

    candidates = set()
    for band in range(b):
        band_rows = M[band * r:(band + 1) * r, :]
        buckets = defaultdict(list)
        for col in non_empty:
            # The bucket key is the band itself: columns only share a bucket if they agree
            # on all r values of the band (the 'many buckets' assumption of slide 50).
            buckets[band_rows[:, col].tobytes()].append(col)
        for members in buckets.values():
            if len(members) > 1:
                candidates.update(combinations(members, 2))   # pairs are (i, j) with i < j
    return candidates


def drop_same_shop_pairs(candidates, products):
    """Remove candidate pairs from the same web shop (a shop rarely lists one TV twice)."""
    return {(i, j) for i, j in candidates if products[i]["shop"] != products[j]["shop"]}


def threshold(b, r):
    """Approximate similarity at which the S-curve is steepest: (1/b)^(1/r) (slides 62-63)."""
    return (1.0 / b) ** (1.0 / r)


def band_configs(n_hashes):
    """All (b, r) with b * r = n_hashes."""
    return [(n_hashes // r, r) for r in range(1, n_hashes + 1) if n_hashes % r == 0]
