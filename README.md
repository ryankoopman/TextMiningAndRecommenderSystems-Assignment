# Scalable product duplicate detection with LSH

Individual assignment for the course **Text Mining and Recommender Systems** (FEM21037, Erasmus
University Rotterdam). The task: find offers of the same TV across four web shops
(Amazon, Newegg, Best Buy, TheNerds; 1,624 offers, 399 duplicate pairs) **without comparing all
1.3 million pairs**, by using a self-implemented Locality-Sensitive Hashing (LSH) step to select
candidate pairs, followed by a duplicate check on those candidates only.

## Method in short

1. **Cleaning** of product titles: lower-case, remove shop names and "refurbished", normalise
   units (inch, Hz), keep hyphenated model numbers whole (`LC-60LE857U` -> `lc60le857u`).
2. **IDF filter** (document frequency, the IDF part of TF-IDF): words that occur in more than 0.5%
   of the titles (`max_df = 0.005`) are removed before shingling, so LSH focuses on rare,
   distinctive words. Products whose filtered title is empty get no LSH buckets.
3. **Character 5-shingles** of the filtered title (one set per product).
4. **Minhashing** with 120 hash functions `h(r) = (a*r + b) mod p`, computed in one pass over the
   rows of the sparse shingle matrix. Implemented from scratch (no LSH library).
5. **LSH banding**: the signature is split into `b` bands of `r` rows (`b * r = 120`); two products
   become a candidate pair if they agree on at least one whole band. All 16 `(b, r)` settings are
   evaluated, from very lenient (b=120, r=1) to very strict (b=1, r=120).
6. **Same-shop rule**: candidate pairs from the same shop are dropped (a shop rarely lists the same
   TV twice; this halves the comparisons and costs 12 of the 399 duplicate pairs).
7. **Duplicate check** on the candidates. Variants compared:
   - Jaccard similarity of the shingle sets,
   - TF-IDF cosine similarity of the title words,
   - a **learned check**: a linear model on 8 pair features, trained with stochastic gradient
     descent on the squared error with L2 regularisation. A pair is a duplicate if its score
     exceeds a threshold tuned on the training data.

The `modelID` field is used only to train and evaluate, never to find duplicates.

## Evaluation

**Bootstrapping** with 10 bootstraps: per bootstrap, 1,624 offers are drawn with replacement; the
distinct drawn offers (~63%) form the training set and the offers never drawn (~37%) the test set.
Training and test sets are processed separately (the IDF filter and the TF-IDF weights are computed
on each set's own offers). Thresholds and model weights are learned on the training set only.
Reported numbers are means (and standard deviations) over the 10 test sets.

Measures, against the **fraction of comparisons** (candidate pairs / all possible pairs):
pair quality (PQ), pair completeness (PC), F1* (harmonic mean of PQ and PC) and the F1 of the final
duplicate prediction.

## Main results

Out-of-sample means (+- std) over 10 bootstraps, final setting (k = 5, `max_df = 0.005`, n = 120):

| b, r | fraction of comparisons | PC | F1* | F1 (learned check) |
|---|---|---|---|---|
| 120, 1 | 0.99% | 0.627 | 0.040 | 0.691 +- 0.029 |
| 60, 2 | 0.25% | 0.601 | 0.139 | 0.677 +- 0.029 |
| 40, 3 | 0.08% | 0.517 | 0.298 | 0.613 +- 0.030 |
| 30, 4 | 0.04% | 0.421 | 0.389 | 0.532 +- 0.055 |
| 24, 5 | 0.02% | 0.359 | 0.415 | 0.482 +- 0.060 |

- An F1 of about 0.68 is reached with **0.25% of all comparisons**. With k = 4 and a mild IDF
  filter (`max_df = 0.2`) a similar F1 needs 9.3% of the comparisons; the highest F1 over all
  settings is about the same (0.69 vs 0.70), so the efficiency gain costs almost no effectiveness.
- k and `max_df` were chosen on the **training sets** only (grid k = 3..6, `max_df` = 0.02 / 0.01 /
  0.005, criterion: mean over budgets of the best F1 reachable within that fraction of
  comparisons). `max_df` was not taken lower: `max_df` times the number of offers must stay above
  the number of offers per product (up to 4) on the smallest sets (~600 offers).
- At b=60, r=2 the checks reach F1 0.448 (Jaccard), 0.597 (TF-IDF cosine) and 0.677 (learned).

### Sensitivity (one setting changed at a time, same 10 bootstraps)

- **IDF filter**: `max_df = 0.01` is clearly worse at small budgets (F1 0.58 vs 0.61 at ~0.08% of
  comparisons; best F1* 0.36 vs 0.42).
- **Shingle length**: k = 4 gives almost the same curve as k = 5; k = 6 is somewhat better on the
  test sets (F1 0.67 vs ~0.64 at ~0.14%) although it tied with k = 5 on the training sets. Longer
  shingles move the representation towards whole words, which reduces to blocking on model numbers
  (the representation of earlier work), so k is not increased further.
- **Signature length**: n = 60 is nearly as good as n = 120; n = 480 helps only in the strictest
  part of the curve (about +0.02 to +0.03 F1) at about three times the run time. With the sparse
  filtered representation a short signature suffices.
- All settings reach a best F1 of about 0.69 (+- 0.03).
- The learned model puts almost all its weight on one feature: whether the two titles share a
  model-number-like word.
- Nearly all remaining false positives are offers of the same TV whose `modelID` is written
  differently in the data (e.g. `LC70LE650U` vs `LC-70LE650U`); the labels are used as provided.

## Repository structure

```
src/
  preprocessing.py     loading the data, title cleaning, document-frequency filter, shingles
  minhash_lsh.py       row index, minhash signatures, LSH banding, same-shop rule, LSH threshold
  duplicate_check.py   Jaccard, TF-IDF vectors and cosine, threshold tuning on training data
  classifier.py        learned check: pair features, SGD training with L2, lambda selection
  evaluation.py        true duplicate pairs, PQ / PC / F1* / fraction, precision / recall / F1
  bootstrap.py         bootstrap split and per-set preparation
run_bootstrap.py       main experiment: bootstrap evaluation of all (b, r) and all checks
plot_comparison.py     overlay of several bootstrap runs in one figure
plot_scurve.py         measured vs theoretical LSH S-curve (check of the LSH implementation)
run_lsh_sweep.py       LSH variants on the full data (design motivation)
analyze_representation.py, analyze_errors.py   exploratory analyses used during development
```

## Setup

Python 3.12 was used.

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download the data set from https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip and put
`TVs-all-merged.json` in the project folder (it is not part of the repository).

## Usage

Main experiment with the final setting (10 bootstraps, under 1 minute):

```
python run_bootstrap.py --data TVs-all-merged.json --out bootstrap_final
```

This writes `bootstrap_final.csv` (one row per bootstrap, (b, r) and check),
`bootstrap_final_weights.csv` (learned weights per bootstrap) and `bootstrap_final.png`
(PQ, PC, F1* and F1 against the fraction of comparisons), and prints mean +- std tables.

Useful options: `--bootstraps`, `--k` (shingle length, default 5), `--max-df` (IDF filter,
default 0.005), `--n-hashes` (signature length, default 120), `--seed`, `--train-b` /
`--train-r` (LSH setting whose candidates train the learned check, default b=60, r=2).

Earlier settings for comparison, and the comparison figure:

```
python run_bootstrap.py --data TVs-all-merged.json --k 4 --max-df 0.2 --out bootstrap_results
python run_bootstrap.py --data TVs-all-merged.json --k 4 --max-df 0.01 --out bootstrap_maxdf001
python plot_comparison.py --csv bootstrap_results.csv bootstrap_maxdf001.csv bootstrap_final.csv --labels "k=4, max_df=0.2" "k=4, max_df=0.01" "k=5, max_df=0.005 (final)" --out comparison_final.png --title "Effect of the IDF filter and shingle length (mean over 10 bootstraps)"
```

Sensitivity runs (one setting changed at a time, same 10 bootstraps). Around the final model
(`fin_*`):

```
python run_bootstrap.py --data TVs-all-merged.json --k 4 --out fin_k4
python run_bootstrap.py --data TVs-all-merged.json --k 6 --out fin_k6
python run_bootstrap.py --data TVs-all-merged.json --max-df 0.01 --out fin_df001
python run_bootstrap.py --data TVs-all-merged.json --n-hashes 60 --out fin_n60
```

(likewise `--n-hashes 240` / `480`). The `sens_*` files are the same kind of runs around an
earlier setting (k = 4, `max_df = 0.01`), e.g.
`--k 4 --max-df 0.01 --n-hashes 60 --out sens_n60`; `sens_k3` / `sens_k5` change k, and
`sens_df0005` / `sens_df002` change `max_df`.

Measured vs theoretical S-curve of the LSH step (no labels used; about 1 minute):

```
python plot_scurve.py --data TVs-all-merged.json
```

LSH variants on the full data:

```
python run_lsh_sweep.py --data TVs-all-merged.json
```

Figures (`*.png`) are created by the scripts and are not stored in the repository.

## Reproducibility

All runs are deterministic for a given `--seed` (default 0): bootstrap `s` uses seed `seed + s`
for the split, the hash functions and the SGD order, and shingles are mapped to rows in sorted
order, so results do not depend on Python's randomised set ordering.
