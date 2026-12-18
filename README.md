# Regularized Linear Regression Done Right: OLS, Ridge, Lasso, and Elastic Net on the Boston Housing Dataset

A clean, reproducible rebuild of the classic GeeksforGeeks Boston Housing regularization walkthrough. Instead of relying on the removed `load_boston()` API, unscaled penalties, arbitrary `alpha=1.0` defaults, and an unseeded single split, this repository implements leakage-free `scikit-learn` pipelines, aligned objective formulations, `5 × 5` repeated cross-validation ablations, 2D hyperparameter tuning, and hold-out error & right-censoring diagnostics.

**[Read the Full Technical Article (`article.md`)](article.md)** — 8 sections, 10 verified tables, and 11 300-DPI figures.

---

## Headline Hold-Out Benchmark (`n_train = 379`, `n_test = 127`)

| Model | Tier (Features) | CV RMSE (Mean ± SD) | Test RMSE | Test MAE | Test $R^2$ | Active Features |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **OLS Linear** | Tier A (12) | 5.109 ± 0.626 | 4.523 | 2.974 | 0.708 | 12 / 12 |
| **OLS Poly-2** | Tier C1 (90) | 4.068 ± 0.949 | 3.744 | 2.388 | 0.800 | 90 / 90 |
| **Tuned Ridge** (`alpha = 0.3935`) | Tier C1 (90) | 3.562 ± 0.538 | 3.517 | 2.210 | 0.823 | 90 / 90 |
| **Tuned Lasso** (`alpha = 0.0065`) | Tier C1 (90) | 3.552 ± 0.503 | 3.521 | **2.200** | 0.823 | 55 / 90 |
| **Tuned Elastic Net** (`alpha = 0.0039`, `l1 = 0.9`) | Tier C1 (90) | **3.537 ± 0.488** | **3.512** | 2.210 | **0.824** | 64 / 90 |

> **Censoring Sensitivity (`MEDV < 50.0`):** Re-fitting strictly on uncensored tracts (`n_train = 367`, `n_test = 123`) drops hold-out Test RMSE further to **2.528** (Elastic Net, $R^2 = 0.874$) and **2.508** (Ridge, $R^2 = 0.876$), confirming that nearly \$1,000 of Test RMSE stems from the artificial `MEDV = 50.0` reporting cap.

---

## Repository Structure

```text
.
├── article.md                # Full 8-section technical article with inline tables & figures
├── README.md                 # Project overview & headline results
├── requirements.txt          # Minimal tested runtime dependencies
├── data/
│   └── boston_housing.csv    # Cached OpenML Boston Housing dataset (506 x 14)
├── src/
│   ├── data.py               # Reproducible data loader & ethical column exclusion (drops B)
│   ├── eda.py                # Distributions, non-linearity, correlation & VIF diagnostics
│   ├── pipeline.py           # Train/test split, 5x5 RepeatedKFold & leakage-free Pipeline factory
│   ├── baselines.py          # Unscaled vs. scaled alpha=1.0 & 1/(2n) alignment diagnostics
│   ├── ablation.py           # 7-tier CV ablation (Yeo-Johnson, log1p target, Poly-2)
│   ├── tuning.py             # GridSearchCV hyperparameter tuning, paths & sparsity analysis
│   └── evaluate.py           # Single-shot hold-out evaluation, Q-Q & censoring sensitivity track
├── outputs/                  # Verified JSON metric summaries for every stage
└── figures/                  # 11 publication-grade 300-DPI diagnostic charts
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt
python -m src.eda
python -m src.pipeline
python -m src.baselines
python -m src.ablation
python -m src.tuning
python -m src.evaluate
```

---

## Ethical Note

`scikit-learn` removed `load_boston()` in v1.2 due to ethical concerns around the racial proxy `B = 1000(B_k - 0.63)^2` and 1970s socioeconomic framing. This study drops `B` before splitting (`drop_ethical_b=True`) and uses the dataset strictly for historical methodology comparison. For modern appraisal or production benchmarks, use `fetch_california_housing` or the [Ames Housing](https://github.com/Minhhoang2606/ridge-lasso-elasticnet-ames-housing) dataset instead.
