# CAP 5771 Programming Project: Deliverable 2 (code)

Team: **Chris Lantigua** (RQ1, RQ2) and **Julian Fennema** (RQ3).

We study how discretization (RQ2), model-selection strategy (RQ1) and the choice of classifier
(RQ3) affect classification performance on the class-provided Adult dataset.

## Directory layout

```
Deliverable 2/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── adult.data.txt      # class-provided raw dataset (input, unchanged)
│   ├── data-v0/            # d0  original continuous attributes      train.csv, test.csv
│   ├── data-v1/            # d1  equal-width discretization, 3 bins
│   ├── data-v2/            # d1  equal-width, 5 bins
│   ├── data-v3/            # d1  equal-width, 8 bins
│   ├── data-v4/            # d2  equal-depth, 3 bins
│   ├── data-v5/            # d2  equal-depth, 5 bins
│   ├── data-v6/            # d2  equal-depth, 8 bins
│   ├── data-v7/            # d3  1-D k-means, 3 bins
│   ├── data-v8/            # d3  1-D k-means, 5 bins
│   └── data-v9/            # d3  1-D k-means, 8 bins
│
├── src/
│   ├── preprocessing.py    # loading, de-duplication, 85/15 test split, Unknown categories, dataset stats
│   ├── discretization.py   # our equal-width / equal-depth / 1-D k-means discretizers
│   ├── models.py           # sklearn pipelines, classifiers, baselines, hyperparameter grids
│   └── evaluation.py       # F1/metrics, holdout / repeated-holdout / 3-fold CV splits, results.csv
│
├── experiments/
│   ├── RQ1.py              # 72 hyperparameter combinations x 3 model-selection strategies
│   ├── RQ2.py              # 10 data versions x default DT / k-NN (+ dataset statistics)
│   └── RQ3.py              # final comparison of the 5 methods (+ builds results.csv)
│
└── results/
    ├── tables/             # every table in the report (CSV / JSON)
    ├── figures/            # every figure in the report (PNG)
    └── results.csv         # all reported scores in one long table
```

In each `data-v*` folder, `train.csv` and `test.csv` hold the transformed data. Discretized columns
contain the bin index 0..k-1, and the bins were learned on the training data only. These files are
saved for transparency; the experiments do **not** read them. They rebuild the same transformation
inside each sklearn pipeline, so in RQ1 the discretizer is re-fitted on the training part of every
holdout split and CV fold.

## How to run

Requires Python 3.10+ (tested with Python 3.11.3, scikit-learn 1.4.1). No other inputs are needed;
every script reads `data/adult.data.txt`. Run the commands from this folder, **in this order**,
because each step uses the previous step's output:

```bash
python -m pip install -r requirements.txt
python experiments/RQ2.py   # ~2 min.  Writes data/data-v*, results/tables/RQ2_* and dataset_*;
                            #          RQ2_selection.json = data version used by RQ1 and RQ3
python experiments/RQ1.py   # ~25-35 min. Writes results/tables/RQ1_*;
                            #          RQ1_selection.json = hyperparameters used by RQ3
python experiments/RQ3.py   # ~1 min.  Writes results/tables/RQ3_*, results/figures/RQ3_*, results/results.csv
```

Runtimes are for a 16-thread laptop CPU. k-NN with the Manhattan metric is the slowest part of RQ1.

## Methodology choices

* **Preprocessing** (same as Deliverable 1): 24 exact duplicates removed; stratified 15% test set
  (seed 42, 4,876 rows) kept apart. Missing workclass / occupation / native-country become an
  `Unknown` category; the few other missing cells are imputed with the training median/mode.
  `education` is dropped because it maps 1:1 to `education-num`.
* **No leakage:** imputation, discretization, standardization and one-hot encoding are all inside a
  sklearn `Pipeline`, so they are fitted only on the data each model is trained on.
* **Feature encoding:** discretized attributes are used as ordinal bin indices. Numeric and bin
  columns are standardized (needed for k-NN, harmless for trees). Categorical attributes are one-hot encoded.
* **Metric:** F1-score of the positive class `>50K`, used both for reporting and for selection.
* **RQ2 choice of data version** for RQ1/RQ3: the highest mean 3-fold CV F1 of the two classifiers
  on the training data, so the test set is never used to make a choice.
* **RQ1:** holdout = one stratified 80/20 split of the training data (seed 42); repeated holdout =
  seeds 42, 43, 44; 3-fold CV = stratified, shuffled (seed 42). Each strategy picks the combination
  with the best (mean) validation F1. Test F1 is the F1 of the same fitted models on the test set.
* **RQ3:** uses the configurations chosen by 3-fold CV, retrained on all training data.
  Random baseline = uniform random predictions (seed 42).
* All random seeds are fixed, so re-running reproduces the same selections and test results. Runtimes
  vary by machine. Random-forest validation F1 can differ by up to ~0.0005 between runs, because
  scikit-learn sums tree probabilities in parallel threads, so the order of the additions changes.
  This never changed a selected configuration in our runs.
