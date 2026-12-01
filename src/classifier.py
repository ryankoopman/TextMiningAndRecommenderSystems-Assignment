"""Learned duplicate check (lecture 7): a linear model on pair features, trained with SGD + L2.

Lecture 7 (slides 8-10, 15): a hand-picked similarity measure is 'arbitrary'; better to estimate
weights from the training data by minimising the squared error. We do exactly that for a pair of
offers (i, j) with label y = 1 (same TV) or 0:

    score(i, j) = w0 + w . x(i, j)
    minimise   sum (y - score)^2 + lambda * ||w||^2                  (slides 12, 30)
    SGD step:  eps = y - score;  w <- w + mu * (eps * x - lambda * w);  w0 <- w0 + mu * eps
                                                                        (slide 38; w0 not regularised)
lambda is chosen by grid search on a validation part of the training pairs (slide 45).
A pair is predicted to be a duplicate if score >= t, with t tuned on train like the other checks.
"""

import re

import numpy as np

from src.duplicate_check import DEFAULT_GRID, cosine, jaccard
from src.preprocessing import clean_title

FEATURES = ["cosine", "jaccard", "model_shared", "model_conflict",
            "brand_same", "brand_diff", "size_same", "size_diff"]
LAMBDA_GRID = [0.0, 0.0001, 0.001, 0.01]
BRAND_KEYS = {"brand", "brand name"}
UNIT = re.compile(r"^\d+(\.\d+)?(inch|hz|p|k)$")      # 46inch, 120hz, 1080p, 4k: not model tokens
SIZE = re.compile(r"^(\d+(?:\.\d+)?)inch$")


# ---------- per-product information (computed once per product set) ----------

def model_tokens(tokens):
    """Title words that look like a model number: letters and digits, >= 5 characters, no unit."""
    return {t for t in tokens if len(t) >= 5 and any(c.isdigit() for c in t)
            and any(c.isalpha() for c in t) and not UNIT.match(t)}


def brand(product, tokens):
    """Brand from the key-value pairs (key names differ per shop), else the first title word."""
    for key, value in product["features"].items():
        if key.lower().strip(" :") in BRAND_KEYS and value.strip():
            return value.lower().split()[0]
    if tokens and tokens[0].isalpha():
        return tokens[0]
    return None


def screen_size(tokens):
    """First screen size in the cleaned title ('46inch' -> 46), rounded to whole inches."""
    for t in tokens:
        m = SIZE.match(t)
        if m:
            return round(float(m.group(1)))
    return None


def product_info(products):
    info = []
    for p in products:
        tokens = clean_title(p["title"]).split()
        info.append({"models": model_tokens(tokens), "brand": brand(p, tokens),
                     "size": screen_size(tokens)})
    return info


# ---------- pair features ----------

def _match(a, b):
    """(same, different) indicators; (0, 0) if either value is unknown."""
    if a is None or b is None:
        return 0.0, 0.0
    return (1.0, 0.0) if a == b else (0.0, 1.0)


def pair_features(data, i, j):
    """Feature vector x(i, j), in the order of FEATURES. Uses no modelID."""
    a, b = data["info"][i], data["info"][j]
    shared = a["models"] & b["models"]
    model_shared = 1.0 if shared else 0.0
    model_conflict = 1.0 if a["models"] and b["models"] and not shared else 0.0
    brand_same, brand_diff = _match(a["brand"], b["brand"])
    size_same, size_diff = _match(a["size"], b["size"])
    return np.array([cosine(data["vecs"][i], data["vecs"][j]),
                     jaccard(data["sets"][i], data["sets"][j]),
                     model_shared, model_conflict, brand_same, brand_diff, size_same, size_diff])


def training_data(data, candidates):
    """Feature matrix X and labels y (1 = same modelID) for the candidate pairs of a training set."""
    pairs = sorted(candidates)
    X = np.array([pair_features(data, i, j) for i, j in pairs]).reshape(-1, len(FEATURES))
    y = np.array([1.0 if p in data["true_pairs"] else 0.0 for p in pairs])
    return X, y


def shares_model_token(data, i, j):
    """Rule check (no learning, for comparison): 1 if the titles share a model token, else 0."""
    return 1.0 if data["info"][i]["models"] & data["info"][j]["models"] else 0.0


def balance(X, y):
    """Repeat the duplicate pairs so both classes have about equal total weight in one SGD pass.
    Only ~0.3% of the training pairs are duplicates; without this the squared error is dominated
    by the non-duplicates."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    reps = max(1, round(len(neg) / max(len(pos), 1)))
    idx = np.concatenate([neg] + [pos] * reps)
    return X[idx], y[idx]


# ---------- training (lecture 7) ----------

def train_sgd(X, y, lam, mu=0.01, epochs=20, seed=0):
    """Minimise sum (y - w0 - X w)^2 + lam ||w||^2 with stochastic gradient descent (slide 38)."""
    rng = np.random.default_rng(seed)
    w, w0 = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for n in rng.permutation(len(y)):        # one 'step' per training pair, random order
            err = y[n] - (w0 + X[n] @ w)         # epsilon: derivative of the error
            w += mu * (err * X[n] - lam * w)
            w0 += mu * err
    return w, w0


def best_f1(scores, y, grid=DEFAULT_GRID):
    """Highest F1 over the threshold grid, for scored pairs with labels y."""
    pos = y == 1
    best = 0.0
    for t in grid:
        pred = scores >= t
        tp = int((pred & pos).sum())
        if tp:
            precision, recall = tp / pred.sum(), tp / pos.sum()
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def select_lambda(X, y, grid=LAMBDA_GRID, seed=0):
    """Grid search for lambda on a 75/25 split of the training pairs (slide 45)."""
    idx = np.random.default_rng(seed).permutation(len(y))
    cut = int(0.75 * len(y))
    fit, val = idx[:cut], idx[cut:]
    results = []
    for lam in grid:
        w, w0 = train_sgd(X[fit], y[fit], lam, seed=seed)
        results.append((lam, best_f1(w0 + X[val] @ w, y[val])))
    return max(results, key=lambda r: r[1])[0], results


def scorer(data, w, w0):
    """Similarity function sim(i, j) = learned score, so the model plugs into tune_threshold."""
    cache = {}

    def sim(i, j):
        if (i, j) not in cache:
            cache[(i, j)] = float(w0 + pair_features(data, i, j) @ w)
        return cache[(i, j)]
    return sim
