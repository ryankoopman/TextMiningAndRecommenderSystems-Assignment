"""Bootstrap evaluation of the full method (the assignment's evaluation procedure).

Usage:
    python run_bootstrap.py --data TVs-all-merged.json [--bootstraps 10] [--k 5] [--max-df 0.005]
                            [--n-hashes 120] [--seed 0] [--out bootstrap_results]

Per bootstrap s:
    1. split: train = distinct drawn products, test = products never drawn
    2. prepare train and test separately (df filter, IDF and minhash from their own products only)
    3. for every (b, r) with b * r = n_hashes:
         train: LSH candidates (+ same-shop rule) -> tune t per check (max F1)
         test:  LSH candidates -> PQ, PC, F1*, fraction; each check with its train t -> F1
Writes <out>.csv (all rows), prints mean +- std per (check, b, r), saves <out>.png.
"""

import argparse
import csv
import math
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from src.bootstrap import bootstrap_split, prepare
from src.classifier import (FEATURES, balance, scorer, select_lambda, shares_model_token,
                            train_sgd, training_data)
from src.duplicate_check import cosine, jaccard, predict_duplicates, tune_threshold
from src.evaluation import duplicate_metrics, scalability_metrics
from src.minhash_lsh import band_configs, drop_same_shop_pairs, lsh_candidate_pairs
from src.preprocessing import load_products

CHECKS = ["jaccard", "cosine", "rule", "learned", "balanced"]
PLOT_CHECKS = ["none", "jaccard", "cosine", "learned"]   # rule coincides with learned; ablations in the table
METRICS = ["fraction", "PQ", "PC", "F1*", "precision", "recall", "F1", "t"]

# Categorical slots 1-3 of the validated reference palette, in fixed order; markers differ too,
# so the lines stay distinguishable in a black-and-white print
STYLE = {
    "none":    {"color": "#2a78d6", "marker": "o", "label": "no check (F1 = F1*)"},
    "jaccard": {"color": "#eb6834", "marker": "s", "label": "Jaccard check"},
    "cosine":  {"color": "#1baf7a", "marker": "^", "label": "TF-IDF cosine check"},
    "learned": {"color": "#eda100", "marker": "D", "label": "learned check (SGD)"},
    "rule":     {"color": "#e87ba4", "marker": "v", "label": "rule: shared model token"},
    "balanced": {"color": "#008300", "marker": "P", "label": "learned, balanced classes"},
}
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e5e5e5"


def similarity(data, check, models=None):
    """Similarity function sim(i, j) of a check, on the products of one prepared set.
    models = {"learned": (w, w0), "balanced": (w, w0)}, trained on this bootstrap's training set."""
    if check == "rule":
        return lambda i, j: shares_model_token(data, i, j)
    if check in ("learned", "balanced"):
        return scorer(data, *models[check])
    if check == "jaccard":
        sets = data["sets"]
        return lambda i, j: jaccard(sets[i], sets[j])
    vecs = data["vecs"]
    return lambda i, j: cosine(vecs[i], vecs[j])


def candidates(data, b, r):
    """LSH candidate pairs of the final method: banding, then the same-shop rule."""
    return drop_same_shop_pairs(lsh_candidate_pairs(data["M"], b, r), data["products"])


def run_bootstrap(products, s, args):
    """Result rows (one per (b, r, check)) and the learned weights of bootstrap s."""
    rng = np.random.default_rng(args.seed + s)
    train_idx, test_idx = bootstrap_split(len(products), rng)
    train = prepare(products, train_idx, args.k, args.max_df, args.n_hashes, seed=args.seed + s)
    test = prepare(products, test_idx, args.k, args.max_df, args.n_hashes, seed=args.seed + s)

    # Learned check: trained once, on the training candidates of one lenient LSH setting
    X, y = training_data(train, candidates(train, args.train_b, args.train_r))
    lam, _ = select_lambda(X, y, seed=args.seed + s)
    w, w0 = train_sgd(X, y, lam, seed=args.seed + s)
    Xb, yb = balance(X, y)                                  # ablation: equal class weight
    wb, w0b = train_sgd(Xb, yb, lam, seed=args.seed + s)
    models = {"learned": (w, w0), "balanced": (wb, w0b)}
    weights = {"bootstrap": s, "lambda": lam, "train_pairs": len(y),
               "train_duplicates": int(y.sum()), "w0": w0, **dict(zip(FEATURES, w)),
               "bal_w0": w0b, **{"bal_" + f: v for f, v in zip(FEATURES, wb)}}

    rows = []
    for b, r in band_configs(args.n_hashes):
        train_cands = candidates(train, b, r)
        test_cands = candidates(test, b, r)
        sc = scalability_metrics(test_cands, test["true_pairs"], len(test_idx))
        base = {"bootstrap": s, "b": b, "r": r, "n_train": len(train_idx), "n_test": len(test_idx),
                "test_duplicates": len(test["true_pairs"]), "comparisons": sc["comparisons"],
                "fraction": sc["fraction"], "PQ": sc["PQ"], "PC": sc["PC"], "F1*": sc["F1*"]}

        # Without a check every candidate is a predicted duplicate: precision = PQ, recall = PC
        rows.append({**base, "check": "none", "t": math.nan,
                     "precision": sc["PQ"], "recall": sc["PC"], "F1": sc["F1*"]})

        for check in CHECKS:
            t, _ = tune_threshold(train_cands, similarity(train, check, models), train["true_pairs"])
            predicted = predict_duplicates(test_cands, similarity(test, check, models), t)
            m = duplicate_metrics(predicted, test["true_pairs"])
            rows.append({**base, "check": check, "t": t,
                         "precision": m["precision"], "recall": m["recall"], "F1": m["F1"]})
    return rows, weights


def aggregate(rows):
    """Mean and standard deviation over the bootstraps per (check, b, r)."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["check"], row["b"], row["r"])].append(row)
    out = []
    for (check, b, r), group in groups.items():
        agg = {"check": check, "b": b, "r": r}
        for key in METRICS:
            vals = np.array([g[key] for g in group], dtype=float)
            agg[key] = float(np.mean(vals))
            agg[key + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(agg)
    return out


def print_table(agg):
    for check in ["none"] + CHECKS:
        print(f"\n=== {STYLE[check]['label']} (mean +- std over bootstraps) ===")
        print(f"{'b':>4} {'r':>4} {'fraction':>9} {'PQ':>7} {'PC':>13} {'F1*':>7} "
              f"{'precision':>9} {'recall':>7} {'F1':>13} {'t':>5}")
        for a in sorted((a for a in agg if a["check"] == check), key=lambda a: -a["b"]):
            t = "" if math.isnan(a["t"]) else f"{a['t']:.2f}"
            print(f"{a['b']:4d} {a['r']:4d} {a['fraction']:9.4f} {a['PQ']:7.4f} "
                  f"{a['PC']:6.3f}+-{a['PC_sd']:.3f} {a['F1*']:7.4f} {a['precision']:9.3f} "
                  f"{a['recall']:7.3f} {a['F1']:6.3f}+-{a['F1_sd']:.3f} {t:>5}")


def plot(agg, path, title):
    """PQ, PC, F1* and F1 against the mean fraction of comparisons, +-1 std band."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    panels = [("PQ", ["none"]), ("PC", ["none"]), ("F1*", ["none"]), ("F1", PLOT_CHECKS)]
    for ax, (key, checks) in zip(axes.flat, panels):
        for check in checks:
            pts = sorted((a for a in agg if a["check"] == check and a["fraction"] > 0),
                         key=lambda a: a["fraction"])
            x = np.array([a["fraction"] for a in pts])
            y = np.array([a[key] for a in pts])
            sd = np.array([a[key + "_sd"] for a in pts])
            st = STYLE[check]
            ax.fill_between(x, np.clip(y - sd, 0, None), y + sd, color=st["color"], alpha=0.15,
                            linewidth=0)
            ax.plot(x, y, color=st["color"], marker=st["marker"], markersize=5, linewidth=1.5,
                    label=st["label"])
        ax.set_xscale("log")
        ax.set_xlabel("Fraction of comparisons (log scale)", color=TEXT_2)
        ax.set_title(key if key != "F1" else "F1 (final duplicate prediction)", color=TEXT,
                     loc="left", fontsize=11)
        ax.grid(color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_2)
        ax.set_ylim(bottom=0)
        if len(checks) > 1:
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes.flat[1].set_ylim(0, 1.02)
    fig.suptitle(title, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to TVs-all-merged.json")
    parser.add_argument("--bootstraps", type=int, default=10)
    parser.add_argument("--k", type=int, default=5, help="shingle length")
    parser.add_argument("--n-hashes", type=int, default=120)
    parser.add_argument("--max-df", type=float, default=0.005,
                        help="drop title words in more than this fraction of products (LSH only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-b", type=int, default=60, help="LSH bands for the training pairs")
    parser.add_argument("--train-r", type=int, default=2, help="LSH rows for the training pairs")
    parser.add_argument("--out", default="bootstrap_results", help="prefix of the .csv and .png")
    args = parser.parse_args()

    products = load_products(args.data)
    rows, all_weights = [], []
    for s in range(args.bootstraps):
        t0 = time.perf_counter()
        new, weights = run_bootstrap(products, s, args)
        rows.extend(new)
        all_weights.append(weights)
        print(f"bootstrap {s + 1}/{args.bootstraps}: train {new[0]['n_train']}, "
              f"test {new[0]['n_test']} ({new[0]['test_duplicates']} true pairs), "
              f"{time.perf_counter() - t0:.0f}s", flush=True)

    with open(f"{args.out}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(f"{args.out}_weights.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_weights[0].keys()))
        writer.writeheader()
        writer.writerows(all_weights)

    agg = aggregate(rows)
    print_table(agg)

    print("\n=== Learned weights (mean +- std over bootstraps) ===")
    lambdas = [wt["lambda"] for wt in all_weights]
    print(f"lambda chosen: {lambdas}")
    for prefix, title in [("", "learned"), ("bal_", "learned, balanced classes")]:
        print(f" {title}:")
        for key in ["w0"] + FEATURES:
            vals = np.array([wt[prefix + key] for wt in all_weights])
            print(f"  {key:<15} {vals.mean():+.3f} +- {vals.std(ddof=1) if len(vals) > 1 else 0:.3f}")
    plot(agg, f"{args.out}.png",
         f"Bootstrap results ({args.bootstraps} bootstraps; k = {args.k}, n = {args.n_hashes}, "
         f"max_df = {args.max_df})")
    print(f"\nSaved {args.out}.csv, {args.out}_weights.csv and {args.out}.png")


if __name__ == "__main__":
    main()
