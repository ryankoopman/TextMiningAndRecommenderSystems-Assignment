"""Loading the TV data set, cleaning titles and building k-shingle sets."""

import json
import re

# Shop names and other shop-specific noise that appear in titles (lecture 2: data cleaning)
SHOP_NOISE = [
    r"newegg\.com", r"best\s?buy", r"amazon\.com", r"thenerds\.net",
    r"\brefurbished\b", r"\(\d{4} model\)",
]

# Very frequent, uninformative title words (power law / TF-IDF motivation, lecture 2)
STOPWORDS = {"hdtv", "tv", "class", "diag.", "diag", "the", "with", "and", "of", "-", "/"}


def load_products(path):
    """Read TVs-all-merged.json and flatten it to a list of product dicts."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    products = []
    for model_id, offers in raw.items():
        for p in offers:
            products.append({
                "shop": p.get("shop"),
                "title": p.get("title", ""),
                "modelID": p.get("modelID", model_id),   # only used for evaluation
                "features": p.get("featuresMap", {}) or {},
            })
    return products


def _join_hyphens(match):
    """Remove hyphens from a word only if it contains a digit (a model number like lc-60le857u).

    Words without digits (led-lcd, wi-fi) stay split so they still match titles written
    with a space.
    """
    w = match.group()
    return w.replace("-", "") if any(ch.isdigit() for ch in w) else w


def clean_title(title):
    """Lower-case, remove shop noise, normalise units, join model numbers, drop stop words."""
    t = title.lower()
    for pat in SHOP_NOISE:
        t = re.sub(pat, " ", t)
    t = re.sub(r'(\d)\s?("|”|-inch|inches|inch)', r"\1inch", t)
    t = re.sub(r"(\d)\s?(-hz|hertz|hz)", r"\1hz", t)
    t = re.sub(r"[a-z0-9]+(?:-[a-z0-9]+)+", _join_hyphens, t)   # lc-60le857u -> lc60le857u
    t = re.sub(r"[^a-z0-9\.\s]", " ", t)
    tokens = [w for w in t.split() if w not in STOPWORDS]
    return " ".join(tokens)


def shingles(text, k):
    """Set of character k-shingles of a string (lecture 4, slide 13)."""
    return {text[i:i + k] for i in range(len(text) - k + 1)}


def document_frequency(cleaned_titles):
    """Fraction of products whose cleaned title contains each token (the IDF part of TF-IDF)."""
    counts = {}
    for t in cleaned_titles:
        for tok in set(t.split()):
            counts[tok] = counts.get(tok, 0) + 1
    n = len(cleaned_titles)
    return {tok: c / n for tok, c in counts.items()}


def drop_frequent_tokens(title, df, max_df):
    """Keep only tokens that occur in at most a fraction max_df of the products."""
    return " ".join(tok for tok in title.split() if df.get(tok, 0.0) <= max_df)


def build_shingle_sets(products, k, max_df=None):
    """One set of k-shingles per product, from the cleaned title.

    If max_df is given, tokens that appear in more than that fraction of the products
    are removed before shingling. The document frequencies are computed on the
    products passed in; this uses no labels (no modelID), so it is allowed on test data.
    """
    cleaned = [clean_title(p["title"]) for p in products]
    if max_df is not None:
        df = document_frequency(cleaned)
        cleaned = [drop_frequent_tokens(t, df, max_df) for t in cleaned]
    return [shingles(t, k) for t in cleaned]
