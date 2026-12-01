"""Bootstrap evaluation helpers: the train/test split and the preparation of one product set.

Bootstrap (assignment): draw n products with replacement from the n products. The distinct drawn
products form the training set (about 63%); the products never drawn form the test set
(about 37%, since the chance of never being drawn is (1 - 1/n)^n ~ 1/e, lecture 2).
"""

import numpy as np

from src.classifier import product_info
from src.duplicate_check import tfidf_vectors
from src.evaluation import true_duplicate_pairs
from src.minhash_lsh import minhash_signatures
from src.preprocessing import build_shingle_sets, clean_title


def bootstrap_split(n, rng):
    """Indices (train, test) of one bootstrap. Repeated draws are removed from train,
    otherwise a product would form a 'duplicate pair' with its own copy."""
    draws = rng.integers(0, n, size=n)
    train = np.unique(draws)
    test = np.setdiff1d(np.arange(n), train)
    return train.tolist(), test.tolist()


def prepare(products, idx, k, max_df, n_hashes, seed):
    """Everything the method needs for the products in idx, computed from those products only.

    The df filter, the IDF weights and the minhash rows use only these products, so the test set
    is processed as if the training data did not exist. true_pairs (modelID) is only used to tune
    on train and to score on test, never to find duplicates.
    """
    sub = [products[i] for i in idx]
    sets = build_shingle_sets(sub, k, max_df=max_df)
    return {
        "products": sub,
        "sets": sets,
        "vecs": tfidf_vectors([clean_title(p["title"]) for p in sub]),
        "M": minhash_signatures(sets, n_hashes, seed=seed),
        "info": product_info(sub),          # model tokens, brand, screen size (classifier)
        "true_pairs": true_duplicate_pairs(sub),
    }
