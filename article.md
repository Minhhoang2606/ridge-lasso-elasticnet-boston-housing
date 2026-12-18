# Regularized Linear Regression Done Right: OLS, Ridge, Lasso, and Elastic Net on the Boston Housing Dataset

**Premise:** This article rebuilds the classic GeeksforGeeks Boston Housing regularization tutorial from scratch to fix its critical methodological, mathematical, ethical, and code-quality flaws. We replace broken APIs, unscaled penalties, and arbitrary hyperparameters with leakage-free `scikit-learn` pipelines, aligned objective formulations, cross-validated hyperparameter tuning, multicollinearity diagnostics, and thorough error analysis.

---

## Table of Contents

1. [Introduction & Mathematical Foundations](#1-introduction--mathematical-foundations)
2. [Reproducible Data Loading & Exploratory Data Analysis (EDA)](#2-reproducible-data-loading--exploratory-data-analysis-eda)
3. [Experimental Design, Validation & Core Cleaning](#3-experimental-design-validation--core-cleaning)
4. [Baselines: Naïve Unscaled vs. Properly Scaled Models](#4-baselines-naïve-unscaled-vs-properly-scaled-models)
5. [Feature Engineering & Model-Specific Preprocessing (with Ablation)](#5-feature-engineering--model-specific-preprocessing-with-ablation)
6. [Model Selection, Hyperparameter Tuning & Regularization Paths](#6-model-selection-hyperparameter-tuning--regularization-paths)
7. [Final Hold-Out Evaluation & Error Analysis](#7-final-hold-out-evaluation--error-analysis)
8. [Limitations, Ethical Reflections & Practical Takeaways](#8-limitations-ethical-reflections--practical-takeaways)

---

## 1. Introduction & Mathematical Foundations

Regularized linear regression—specifically **Ridge** ($L_2$), **Lasso** ($L_1$), and **Elastic Net** ($L_1 + L_2$)—exists to solve two classic failure modes of Ordinary Least Squares (OLS): high coefficient variance when predictors are correlated (multicollinearity), and overfitting when model capacity outpaces sample size. Despite its ubiquity, introductory tutorials frequently teach regularization with flawed practices that break in real workflows. For example, the widely cited 2021 GeeksforGeeks walkthrough on the Boston Housing dataset relies on the now-removed `load_boston()` API, leaves predictors unscaled before applying magnitude-sensitive penalties, compares `Ridge(alpha=1)` directly against `Lasso(alpha=1)` and `ElasticNet(alpha=1)` despite mismatched loss scaling, uses a single unseeded train/test split, and omits cross-validation and multicollinearity diagnostics.

This article rebuilds that experiment from first principles into a clean, reproducible reference pipeline.

### Objective Functions and `scikit-learn` Parameter Mapping

Let $X \in \mathbb{R}^{n \times p}$ denote the predictor matrix (after standardization), $y \in \mathbb{R}^n$ the target vector, $\beta_0 \in \mathbb{R}$ the **unpenalized** intercept, and $\beta \in \mathbb{R}^p$ the slope coefficients. Each estimator minimizes a penalized residual sum of squares:

- **Ordinary Least Squares (OLS):**
  $$J_{\text{OLS}}(\beta_0, \beta) = \frac{1}{2n} \sum_{i=1}^{n} \left(y_i - \beta_0 - x_i^T \beta\right)^2$$

- **Ridge Regression ($L_2$ Penalty):**
  $$J_{\text{Ridge}}(\beta_0, \beta) = \sum_{i=1}^{n} \left(y_i - \beta_0 - x_i^T \beta\right)^2 + \alpha_{\text{ridge}} \sum_{j=1}^{p} \beta_j^2$$

- **Lasso Regression ($L_1$ Penalty):**
  $$J_{\text{Lasso}}(\beta_0, \beta) = \frac{1}{2n} \sum_{i=1}^{n} \left(y_i - \beta_0 - x_i^T \beta\right)^2 + \alpha_{\text{lasso}} \sum_{j=1}^{p} |\beta_j|$$

- **Elastic Net Regression ($L_1 + L_2$ Penalty):**
  $$J_{\text{EN}}(\beta_0, \beta) = \frac{1}{2n} \sum_{i=1}^{n} \left(y_i - \beta_0 - x_i^T \beta\right)^2 + \lambda \left[ \rho \sum_{j=1}^{p} |\beta_j| + \frac{1 - \rho}{2} \sum_{j=1}^{p} \beta_j^2 \right]$$

where $\lambda \ge 0$ governs overall regularization strength and $\rho \in [0, 1]$ controls the $L_1$/$L_2$ blend.

A critical implementation detail in `scikit-learn` is often overlooked: `Ridge` does **not** divide the squared-error term by $2n$, whereas `Lasso` and `ElasticNet` **do**. Consequently, passing `alpha=1.0` to all three classes applies roughly $2n_{\text{train}}$ times stronger relative shrinkage in `Lasso` and `ElasticNet` than in `Ridge`—turning `alpha=1.0` into mild regularization for Ridge but severe underfitting for Lasso and Elastic Net.

**Table 1.1: Objective Formulations, `scikit-learn` Parameter Mapping, and Penalty Behavior**

| Model | Penalty Term | Math-to-`scikit-learn` Mapping | Data-Loss Scaling | Coefficient Effect & Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **OLS** | None | `LinearRegression()` | Unscaled RSS (equivalent to $\frac{1}{2n}\text{RSS}$) | Unbiased under Gauss–Markov assumptions; unstable under high multicollinearity |
| **Ridge** | $\alpha \sum \beta_j^2$ ($L_2$) | $\lambda \rightarrow$ `alpha` | $\sum (y_i - \hat{y}_i)^2$ (no $\frac{1}{2n}$) | Shrinks coefficients smoothly toward zero without exact sparsity; stabilizes correlated predictors |
| **Lasso** | $\alpha \sum \mathrm{abs}(\beta_j)$ ($L_1$) | $\lambda \rightarrow$ `alpha` | $\frac{1}{2n} \sum (y_i - \hat{y}_i)^2$ | Drives weak coefficients strictly to zero via non-differentiable corners at 0; performs embedded feature selection |
| **Elastic Net** | $\lambda \rho \sum \mathrm{abs}(\beta_j) + \frac{\lambda(1-\rho)}{2} \sum \beta_j^2$ | $\lambda \rightarrow$ `alpha`, $\rho \rightarrow$ `l1_ratio` | $\frac{1}{2n} \sum (y_i - \hat{y}_i)^2$ | Combines $L_1$ sparsity with $L_2$ grouping so correlated predictors enter or shrink together |

---

## 2. Reproducible Data Loading & Exploratory Data Analysis (EDA)

### Reproducible Loading and Ethical Exclusion of `B`

`sklearn.datasets.load_boston()` was deprecated in `scikit-learn` 1.0 and removed in 1.2 due to ethical concerns surrounding the `B` feature, a non-invertible transformation of town Black population share ($1000(B_k - 0.63)^2$). To benchmark directly against the original tutorial while modernizing the workflow, [src/data.py](src/data.py) loads the archived 506-row dataset from OpenML (`fetch_openml(name="boston", version=1, as_frame=True)`), converts OpenML's `category`-typed `CHAS` and `RAD` columns to `float64`, caches a local CSV copy at `data/boston_housing.csv` for deterministic offline execution, and explicitly drops `B` before any modeling begins (`506` rows $\times$ `12` modeling predictors, `0` missing values, `0` duplicate rows).

```python
import pandas as pd
from sklearn.datasets import fetch_openml

# Fetch Boston Housing from OpenML, cast categorical columns to float64, and exclude `B`.
bunch = fetch_openml(name="boston", version=1, as_frame=True, parser="auto")
df = bunch.frame.apply(pd.to_numeric).astype("float64")
X = df.drop(columns=["MEDV", "B"])
y = df["MEDV"]
```

*Full data-loading, CSV caching, and integrity checks: [src/data.py](src/data.py).*

**Table 2.1: Verified Boston Housing Dataset Summary & Feature Metadata (`n = 506`)**

| Feature | Description | Modeling Status | Min | Median | Mean | Std | Max | Skew | Pearson $r$ | Spearman $\rho$ |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CRIM` | Per-capita crime rate | Included | 0.01 | 0.26 | 3.61 | 8.60 | 88.98 | 5.22 | -0.39 | -0.56 |
| `ZN` | Large-lot residential zoning (%) | Included | 0.00 | 0.00 | 11.36 | 23.32 | 100.00 | 2.23 | 0.36 | 0.44 |
| `INDUS` | Non-retail business acres (%) | Included | 0.46 | 9.69 | 11.14 | 6.86 | 27.74 | 0.30 | -0.48 | -0.58 |
| `CHAS` | Charles River adjacency (0/1) | Included | 0.00 | 0.00 | 0.07 | 0.25 | 1.00 | 3.41 | 0.18 | 0.14 |
| `NOX` | Nitric oxides concentration (pp10m) | Included | 0.39 | 0.54 | 0.55 | 0.12 | 0.87 | 0.73 | -0.43 | -0.56 |
| `RM` | Average rooms per dwelling | Included | 3.56 | 6.21 | 6.28 | 0.70 | 8.78 | 0.40 | 0.70 | 0.63 |
| `AGE` | Units built before 1940 (%) | Included | 2.90 | 77.50 | 68.57 | 28.15 | 100.00 | -0.60 | -0.38 | -0.55 |
| `DIS` | Distance to employment centers | Included | 1.13 | 3.21 | 3.80 | 2.11 | 12.13 | 1.01 | 0.25 | 0.45 |
| `RAD` | Radial highway accessibility index | Included | 1.00 | 5.00 | 9.55 | 8.71 | 24.00 | 1.00 | -0.38 | -0.35 |
| `TAX` | Property tax rate per \$10,000 | Included | 187.00 | 330.00 | 408.24 | 168.54 | 711.00 | 0.67 | -0.47 | -0.56 |
| `PTRATIO` | Pupil-teacher ratio | Included | 12.60 | 19.05 | 18.46 | 2.16 | 22.00 | -0.80 | -0.51 | -0.56 |
| `B` | Racial demographic proxy | **Excluded** | 0.32 | 391.44 | 356.67 | 91.29 | 396.90 | -2.89 | 0.33 | 0.19 |
| `LSTAT` | Lower-status population (%) | Included | 1.73 | 11.36 | 12.65 | 7.14 | 37.97 | 0.91 | -0.74 | -0.85 |
| `MEDV` | Median home value (\$1,000s) | **Target** | 5.00 | 21.20 | 22.53 | 9.20 | 50.00 | 1.11 | 1.00 | 1.00 |

### Distributions, Scale Disparities, and Target Censoring

![Figure 2.1: Feature and Target Distributions](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_2_1_distributions.png)

*Figure 2.1: Distributions of the 12 modeling predictors and right-censored target MEDV (n = 506), highlighting severe positive skew and the 16 observations capped at 50.0.*

Three structural properties stand out in **Table 2.1** and **Figure 2.1**:

1. **Three-Order-of-Magnitude Scale Gaps:** Predictor ranges span from `0.49` (`NOX`: `0.39` to `0.87`) and `1.00` (`CHAS`) up to `524.00` (`TAX`: `187.00` to `711.00`). Because $L_1$ and $L_2$ penalties shrink raw $\beta_j$ values without normalizing units, fitting Ridge, Lasso, or Elastic Net on unscaled predictors artificially inflates the effective penalty on `NOX` and `CHAS` while leaving `TAX` almost untouched.
2. **Severe Positive Skewness:** `CRIM` ($\text{skew} = 5.22$), `ZN` ($\text{skew} = 2.23$), `DIS` ($\text{skew} = 1.01$), and `LSTAT` ($\text{skew} = 0.91$) exhibit pronounced right tails, while `RAD` and `TAX` show strong bimodal spikes at their upper extremes (`RAD = 24`, `TAX = 666`).
3. **Target Right-Censoring (`MEDV = 50.0`):** The target `MEDV` is hard-capped at `50.0` (\$50,000) across **16 observations (3.16% of the dataset)**. Linear models cannot learn a flat ceiling naturally and will systematically mispredict censored high-value tracts—a pattern we revisit in Section 7's error analysis.

### Non-Linear Predictor–Target Relationships

![Figure 2.2: Modeling Features vs. Median Home Value (MEDV)](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_2_2_feature_vs_target.png)

*Figure 2.2: Scatter plots of all 12 modeling predictors against MEDV with Pearson r and Spearman ρ, illustrating nonlinear curvature in LSTAT, RM, CRIM, and DIS.*

Comparing Pearson $r$ against Spearman $\rho$ in **Figure 2.2** reveals clear curvature that a purely linear specification misses:
- `LSTAT` is the strongest single predictor, yet its monotonic rank correlation ($\rho = -0.85$) is noticeably stronger than its linear correlation ($r = -0.74$) because `MEDV` decays convexly as `LSTAT` rises.
- `CRIM` ($r = -0.39$ vs. $\rho = -0.56$), `DIS` ($r = 0.25$ vs. $\rho = 0.45$), and `NOX` ($r = -0.43$ vs. $\rho = -0.56$) show similar nonlinear compression at extreme values.
- `RM` ($r = 0.70$, $\rho = 0.63$) exhibits a steeper upward slope above `RM` $\approx 6.5$, truncated only by the `MEDV = 50.0` ceiling across all predictors.

### Multicollinearity Diagnostics (Correlation Matrix & VIF)

![Figure 2.3: Predictor and Target Correlation Matrix](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_2_3_correlation_heatmap.png)

*Figure 2.3: Pairwise Pearson correlation heatmap across predictors and MEDV, exposing the RAD–TAX (r = 0.91) and NOX–DIS–INDUS–AGE collinear clusters.*

```python
import numpy as np
from sklearn.linear_model import LinearRegression

def compute_vif(X):
    """Compute VIF = 1 / (1 - R^2) per predictor and cross-check via corr matrix inverse."""
    vif = {
        col: 1.0 / (1.0 - LinearRegression().fit(X.drop(columns=[col]), X[col]).score(X.drop(columns=[col]), X[col]))
        for col in X.columns
    }
    assert np.allclose(list(vif.values()), np.diag(np.linalg.inv(X.corr().to_numpy())), atol=1e-6)
    return vif
```

*Full EDA summary calculations and plotting code: [src/eda.py](src/eda.py).*

**Table 2.2: Multicollinearity Diagnostics via Variance Inflation Factor (12 Modeling Predictors)**

| Feature | VIF | Primary Correlated Partners (abs. $r \ge 0.70$) |
| :--- | ---: | :--- |
| `TAX` | 9.00 | `RAD` ($r = 0.91$), `INDUS` ($r = 0.72$) |
| `RAD` | 7.45 | `TAX` ($r = 0.91$) |
| `NOX` | 4.37 | `DIS` ($r = -0.77$), `INDUS` ($r = 0.76$), `AGE` ($r = 0.73$) |
| `INDUS` | 3.99 | `NOX` ($r = 0.76$), `TAX` ($r = 0.72$), `DIS` ($r = -0.71$) |
| `DIS` | 3.95 | `NOX` ($r = -0.77$), `AGE` ($r = -0.75$), `INDUS` ($r = -0.71$) |
| `AGE` | 3.09 | `DIS` ($r = -0.75$), `NOX` ($r = 0.73$) |
| `LSTAT` | 2.87 | — |
| `ZN` | 2.30 | — |
| `RM` | 1.91 | — |
| `PTRATIO` | 1.80 | — |
| `CRIM` | 1.77 | — |
| `CHAS` | 1.07 | — |

As shown in **Figure 2.3** and **Table 2.2**, the dataset contains two dense collinear clusters: an urban highway/tax pair (`RAD`–`TAX`, $r = 0.91$, pushing VIFs to `7.45` and `9.00`) and an industrialization/air-quality/distance/age cluster (`INDUS`, `NOX`, `DIS`, `AGE`, all pairwise $|r| \in [0.71, 0.77]$). Under these conditions, OLS coefficient estimates suffer inflated variance and sign sensitivity, providing a concrete empirical motivation for testing $L_2$ shrinkage and Elastic Net grouping—especially once polynomial interactions are introduced in Section 5.

---

## 3. Experimental Design, Validation & Core Cleaning

Reliable model comparison requires separating exploratory analysis, hyperparameter tuning, and final evaluation behind strict leakage boundaries. In [src/pipeline.py](src/pipeline.py), we codify a single shared experimental protocol that governs every baseline, ablation, and tuned model across Sections 4–7.

### Reproducible Train/Test Split and Balance Verification

We retain the 75/25 hold-out proportion used in the original tutorial (`test_size=0.25`) while fixing `random_state=42`, yielding **379 training rows** and **127 hold-out test rows** across the **12 modeling predictors** (`0` overlapping indices). Target distributions remain well-balanced across both partitions: training `MEDV` averages `22.91 ± 9.43` (median `21.70`, with `13` censored rows at `50.0` or `3.43%`), while test `MEDV` averages `21.41 ± 8.40` (median `20.30`, with `3` censored rows at `50.0` or `2.36%`). A two-sample Kolmogorov–Smirnov test confirms no statistically significant distributional shift between the partitions ($D = 0.1050$, $p = 0.2246$).

```python
from scipy import stats
from sklearn.model_selection import train_test_split

# Lock a reproducible 75/25 hold-out split and verify target distribution balance.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
ks_stat, ks_pvalue = stats.ks_2samp(y_train, y_test)
```

### Validation Scheme (`5 × 5` Repeated $k$-Fold Cross-Validation)

With only 506 total observations, any single train/test split exhibits noticeable sampling variance. To stabilize model selection without ever peeking at the 127-row hold-out set, all preprocessing ablations (Section 5) and hyperparameter searches (Section 6) run strictly on the 379 training rows using **`5 × 5` Repeated $k$-Fold CV** (`RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)`). Each of the 25 total folds fits on ~303 rows and evaluates on ~76 validation rows, allowing us to report both mean performance and across-fold standard deviation. The hold-out test set remains locked until Section 7.

### Leakage-Free `Pipeline` Architecture

Every stateful transformation—including `StandardScaler`, skewness transforms, polynomial expansions, and optional target log-transforms (`TransformedTargetRegressor` using `log1p`/`expm1`)—is assembled inside a `scikit-learn` `Pipeline` via `build_linear_pipeline()` in [src/pipeline.py](src/pipeline.py). During cross-validation, scalers and feature transformers estimate their parameters exclusively from each fold's training split and apply them unchanged to the corresponding validation split. Automated checks verify that the fitted `StandardScaler` mean matches `X_train` rather than the full 506-row dataset.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Run 5x5 repeated CV strictly on X_train with per-fold preprocessing.
cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}

def build_linear_pipeline(estimator, scale=True, extra_steps=None):
    """Chain optional feature transforms and StandardScaler strictly inside CV folds."""
    steps = list(extra_steps or [])
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)

pipe = build_linear_pipeline(Ridge(alpha=1.0))
cv_results = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)

# Verify StandardScaler learns statistics exclusively from X_train, never full X.
pipe.fit(X_train, y_train)
assert np.allclose(pipe.named_steps["scaler"].mean_, X_train.mean().to_numpy())
```

*Full pipeline factory (`TransformedTargetRegressor` support, coefficient unwrapping, and hold-out evaluation): [src/pipeline.py](src/pipeline.py).*

### Core Data-Cleaning Decisions & Censoring Sensitivity Track

1. **Ethical Feature Exclusion:** `B` is dropped prior to splitting (`drop_ethical_b=True`), leaving 12 clean numeric predictors (`float64`) with zero missing values or duplicates.
2. **Primary vs. Uncensored Sensitivity Track:** All 16 observations capped at `MEDV = 50.0` remain in the primary dataset so benchmarks reflect real-world predictive behavior on the original target. In Section 7, we complement this primary benchmark with a dedicated sensitivity track measuring errors separately on uncensored tracts and refitting with `MEDV < 50.0` (`exclude_censored=True`).

### Standardized Evaluation Metric Suite

Reporting test MSE alone hides overfitting and obscures practical error magnitude in dollars. Every experiment therefore logs four metrics across **Train**, **CV (mean ± SD)**, and **Hold-Out Test**:
- **RMSE (in \$1,000s):** Primary loss metric matching OLS/Ridge/Lasso/Elastic Net squared-error objectives and penalizing large misses.
- **MAE (in \$1,000s):** Median-scale error metric less distorted by extreme or censored `MEDV = 50.0` residuals.
- **$R^2$:** Variance explained relative to the mean baseline.
- **Active Feature Count:** Number of non-zero slope coefficients ($|\beta_j| > 10^{-8}$) to quantify sparsity alongside predictive accuracy.

**Table 3.1: Experimental Protocol, Cleaning Decisions, and Leakage Safeguards**

| Protocol Component | Configuration / Rule | Verified Scope & Rationale |
| :--- | :--- | :--- |
| **Dataset & Feature Set** | Boston Housing (`506 × 12` predictors, `B` excluded) | Numeric `float64`; `0` missing, `0` duplicates |
| **Hold-Out Split** | `train_test_split(test_size=0.25, random_state=42)` | `379` train / `127` test; KS $p = 0.2246$ (`MEDV=50`: `13` train, `3` test) |
| **Model Selection CV** | `RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)` | `25` folds (~`75.8` val rows/fold) strictly inside the `379` training rows |
| **Leakage Safeguard** | `Pipeline` (`extra_steps` → `StandardScaler` → `model`) | Scaler/transforms fit per CV training fold; verified against `X_train` mean |
| **Censoring Track** | Keep `MEDV = 50.0` in primary; `exclude_censored=True` track | Primary comparability + Section 7 ceiling-error sensitivity check |
| **Metric Suite** | RMSE, MAE, $R^2$, Active Features (non-zero $\beta_j$, threshold $10^{-8}$) | Logged for Train, CV (mean ± SD), and single-shot Hold-Out Test |

---

## 4. Baselines: Naïve Unscaled vs. Properly Scaled Models

Before engineering nonlinear features or tuning regularization strength, we benchmark the exact `alpha=1.0` specification from typical introductory tutorials—both without scaling and inside standardized `Pipeline` objects—strictly on `X_train` (`n = 379`) via `5 × 5` repeated CV. Keeping the 127-row hold-out set locked ensures every diagnostic below informs modeling choices without data leakage.

```python
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

# Evaluate unscaled vs. scaled baselines strictly on X_train via 5x5 repeated CV.
models = {
    "OLS": LinearRegression(),
    "Ridge (alpha=1.0)": Ridge(alpha=1.0),
    "Lasso (alpha=1.0)": Lasso(alpha=1.0, max_iter=10000),
    "Elastic Net (alpha=1.0, l1=0.5)": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000),
}
for name, est in models.items():
    for scale in (False, True):
        pipe = build_linear_pipeline(est, scale=scale)
        cv_metrics = evaluate_cv(pipe, X_train, y_train, cv=cv)
```

*Full baseline benchmark, $1/(2n_{\text{train}})$ diagnostic alignment, out-of-fold permutation importance, and figure generation: [src/baselines.py](src/baselines.py).*

**Table 4.1: Unscaled vs. Scaled Baseline Comparison (`5 × 5` Repeated CV on `X_train`, `n = 379`)**

| Model | Scaling | Train RMSE | CV RMSE (Mean ± SD) | CV MAE | CV $R^2$ | Active Features |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **OLS** | Unscaled | 4.80 | 5.11 ± 0.63 | 3.66 | 0.697 | 12 |
| **OLS** | Scaled | 4.80 | 5.11 ± 0.63 | 3.66 | 0.697 | 12 |
| **Ridge (`alpha=1.0`)** | Unscaled | 4.83 | 5.14 ± 0.65 | 3.66 | 0.694 | 12 |
| **Ridge (`alpha=1.0`)** | Scaled | 4.80 | 5.11 ± 0.63 | 3.66 | 0.697 | 12 |
| **Lasso (`alpha=1.0`)** | Unscaled | 5.29 | 5.53 ± 0.74 | 3.97 | 0.650 | 9 |
| **Lasso (`alpha=1.0`)** | Scaled | 5.35 | 5.50 ± 0.70 | 3.85 | 0.652 | 5 |
| **Elastic Net (`alpha=1.0`, `l1_ratio=0.5`)** | Unscaled | 5.31 | 5.50 ± 0.71 | 3.96 | 0.654 | 10 |
| **Elastic Net (`alpha=1.0`, `l1_ratio=0.5`)** | Scaled | 5.53 | 5.65 ± 0.77 | 3.95 | 0.634 | 8 |

**Table 4.1** immediately overturns two common assumptions from naive tutorials:
1. **OLS is scale-invariant, regularized models are not:** Unscaled and scaled OLS yield identical CV RMSE (`5.11 ± 0.63`) and identical CV $R^2$ (`0.697`). In contrast, `Ridge(alpha=1.0)` degrades slightly without scaling (`5.14` vs. `5.11` CV RMSE), while `Lasso` and `Elastic Net` alter both error and feature sparsity depending on unit scales (`5` vs. `9` active features for Lasso; `8` vs. `10` for Elastic Net).
2. **`alpha=1.0` hurts `Lasso` and `Elastic Net` relative to OLS:** Because `Lasso` and `ElasticNet` divide RSS by $2n$ while `Ridge` does not (Section 1), `alpha=1.0` over-penalizes both models—raising CV RMSE from `5.11` to `5.50` (`Lasso`, scaled) and `5.65` (`Elastic Net`, scaled) while dropping CV $R^2$ from `0.697` to `0.652` and `0.634`. When we align `alpha` to `Ridge(alpha=1.0)` via $\alpha_{\text{aligned}} = 1 / (2 \times 379) \approx 0.001319$ in a diagnostic check, both scaled `Lasso` and scaled `Elastic Net` immediately recover a CV RMSE of `5.11 ± 0.63` (CV $R^2 = 0.697$, all `12` features active), confirming the `alpha=1.0` gap is purely a scaling artifact rather than a model limitation.

### Why Raw Coefficient Bar Charts Mislead Feature Importance

![Figure 4.1: Raw OLS Coefficients vs. Standardized Coefficients and CV Permutation Importance](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_4_1_raw_vs_standardized_coefs.png)

*Figure 4.1: Comparison of raw OLS coefficients, standardized OLS coefficients (per +1 SD shift), and 5-fold out-of-fold CV permutation importance on X_train (n = 379).*

In linear regression, a raw coefficient $\beta_j$ answers: *"How much does `MEDV` change when predictor $x_j$ increases by **+1 raw unit**?"* Because raw units are arbitrary (analogous to measuring floor area in acres versus square feet, where the acre coefficient is 43,560× larger for the exact same information), a **+1 raw unit** shift means wildly different things across features:

| Feature | Raw OLS Coef ($\beta_j$) | Feature SD ($\sigma_j$) | Meaning of a "+1 Raw Unit" Shift | Standardized Effect per +1 SD ($\beta_j \times \sigma_j$) |
| :--- | ---: | ---: | :--- | ---: |
| `NOX` | `-17.28` | `0.12` | An extreme **+8.4 SD** jump (over 2× the full dataset range) | **`-2.06`** (-\$2,060) |
| `LSTAT` | `-0.54` | `7.14` | A small **+0.14 SD** nudge | **`-3.89`** (-\$3,890) |
| `TAX` | `-0.011` | `165.84` | A tiny **+0.006 SD** nudge | **`-1.76`** (-\$1,760) |

**Figure 4.1** connects this unit-scale mechanism across three complementary views:
- **Panel A (Raw Units — Misleading):** `NOX` (`-17.28`), `RM` (`+4.20`), and `CHAS` (`+3.04`) tower over `LSTAT` (`-0.54`), `TAX` (`-0.011`), and `AGE` (`-0.006`). Reading this chart literally makes `NOX` appear ~32× more important than `LSTAT` and ~1,600× more important than `TAX`—purely because `NOX` varies in tenths while `TAX` spans hundreds.
- **Panel B (Standardized Units — Fair Ruler):** Standardizing puts every predictor on a common "+1 SD" ruler ($\tilde{\beta}_j = \beta_j \cdot \sigma_j$), revealing `LSTAT` (`-3.89`) as the single largest standardized driver, followed by `RM` (`+3.02`), `DIS` (`-2.97`), `NOX` (`-2.06`), `PTRATIO` (`-2.03`), `RAD` (`+2.01`), and `TAX` (`-1.76`). Meanwhile, `INDUS` (`+0.23`) and `AGE` (`-0.17`) contribute minimal unique linear signal once collinear partners are controlled for.
- **Panel C (5-Fold Out-of-Fold CV Permutation Importance — Independent Check):** Shuffling each column on validation folds—without inspecting coefficients at all—corroborates the standardized hierarchy: permuting `LSTAT` worsens validation RMSE by `+2.43 ± 0.47` (\$1,000s), ahead of `RM` (`+1.55 ± 0.40`) and `DIS` (`+1.52 ± 0.64`) and nearly triple `NOX` (`+0.81 ± 0.33`), while `INDUS` (`-0.002`) and `AGE` (`-0.007`) add effectively nothing.

### Why Features Must Be Scaled—and Penalties Must Be Aligned or Tuned

![Figure 4.2: Scale Distortion Under Unscaled Ridge and Over-Regularization at alpha=1.0](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_4_2_scale_distortion_shrinkage.png)

*Figure 4.2: Scale distortion under unscaled Ridge(alpha=1.0) (Panel A) and over-regularization of Lasso/Elastic Net at alpha=1.0 due to 1/(2n) loss scaling (Panel B).*

Putting regularization into practice properly requires fixing **two distinct pitfalls** exposed in **Figure 4.2**—**scale the features**, and **align or tune the penalties**:

1. **Feature-Unit Mismatch (Panel A — Why Unscaled Features Distort Shrinkage):**
   Regularization penalties ($\alpha \sum \beta_j^2$ in Ridge; $\alpha \sum \mathrm{abs}(\beta_j)$ in Lasso) treat a 1-unit change in every $\beta_j$ identically, regardless of feature units. Without standardization, `NOX` (`SD = 0.12`) has a large raw OLS coefficient (`-17.28`, so $\beta_{\text{NOX}}^2 \approx \mathbf{298.76}$), whereas `TAX` (`SD = 165.84`) has a tiny raw coefficient (`-0.0106`, so $\beta_{\text{TAX}}^2 \approx \mathbf{0.000113}$)—a **>2.6-million-fold** difference in squared penalty pressure before the data even speaks. Consequently, unscaled `Ridge(alpha=1.0)` crushes `NOX` by **45.9%** (standardized-equivalent `-2.06` $\rightarrow$ `-1.11`). Because `NOX` correlates strongly with `AGE` ($r = 0.73$) and `INDUS` ($r = 0.76$), over-shrinking `NOX` destabilizes its collinear neighbors: `AGE`'s magnitude more than doubles (`-0.17` $\rightarrow$ `-0.35`, a `-107.7%` shift) and `INDUS` flips sign (`+0.23` $\rightarrow$ `-0.005`), even while `TAX` shifts modestly (`-1.76` $\rightarrow$ `-1.92`).
   - **How to fix it:** You never tune a separate manual penalty weight per feature. Instead, place `StandardScaler()` immediately before the estimator inside a leakage-free `Pipeline`. Standardizing every predictor to $\mu = 0, \sigma = 1$ puts all $\beta_j$ on the same "+1 SD" scale, so a single $\alpha$ shrinks every feature symmetrically (`NOX` shifts only `1.65%` and `LSTAT` only `0.36%` under scaled `Ridge(alpha=1.0)`).

2. **Objective-Formula Mismatch (Panel B — Why `alpha=1.0` Is Not Comparable Across Models):**
   Even *after* applying `StandardScaler()`, `alpha=1.0` imposes vastly different regularization strengths across `scikit-learn` estimators because `Ridge` minimizes unscaled $\text{RSS} + \alpha \sum \beta_j^2$, whereas `Lasso` and `ElasticNet` divide the data loss by $2n$ ($\frac{1}{2n}\text{RSS} + \alpha \sum \mathrm{abs}(\beta_j)$). With $n_{\text{train}} = 379$ ($2n_{\text{train}} = 758$), setting `alpha=1.0` in `Lasso` or `ElasticNet` penalizes coefficients **758× harder** relative to the data error than `Ridge(alpha=1.0)`—causing `Lasso(alpha=1.0)` to zero out 7 of 12 predictors (including strong drivers `DIS` and `NOX`) and `ElasticNet(alpha=1.0, l1_ratio=0.5)` to heavily compress `LSTAT` (`-3.89` $\rightarrow$ `-2.51`) and `NOX` (`-2.06` $\rightarrow$ `-0.28`).
   - **How to fix it:** Either (a) **align** $\alpha$ by dividing by $2n_{\text{train}}$ for a 1-to-1 diagnostic comparison (`alpha_aligned = 1.0 / (2 * len(X_train))`, which restores scaled `Lasso` and `Elastic Net` to `5.11 ± 0.63` CV RMSE with all `12` features active), or (b) in real workflows, **tune** each model's `alpha` independently on its own log-spaced grid via `RidgeCV`, `LassoCV`, and `ElasticNetCV` (Section 6).

```python
import numpy as np
from sklearn.linear_model import Lasso, LassoCV, Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1) Fix feature-unit distortion: always standardize inside a Pipeline.
ridge_scaled = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])

# 2a) Fix objective-formula mismatch for 1-to-1 comparison (alpha / (2 * n_train)).
alpha_aligned = 1.0 / (2 * len(X_train))
lasso_aligned = Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=alpha_aligned))])

# 2b) Fix in real modeling: tune each estimator independently on its own CV grid.
ridge_tuned = Pipeline([("scaler", StandardScaler()), ("model", RidgeCV(alphas=np.logspace(-3, 3, 50)))])
lasso_tuned = Pipeline([("scaler", StandardScaler()), ("model", LassoCV(cv=5, max_iter=10000))])
```

---

## 5. Feature Engineering & Model-Specific Preprocessing (with Ablation)

Section 4 established that on the raw 12 linear predictors, properly regularized models merely match OLS (`5.11` CV RMSE, $R^2 = 0.697$). Yet Section 2's exploratory analysis revealed two untapped signals: heavy right skewness across predictors (`CRIM`, `ZN`, `DIS`, `LSTAT`) and curved predictor–target relationships where Spearman $\rho$ outpaced Pearson $r$. To test whether nonlinear preprocessing unlocks better accuracy—and to see where regularization genuinely outperforms OLS—we run a controlled **7-tier cross-validation ablation** strictly on `X_train` (`n = 379`, `5 × 5` repeated CV):

- **Tier A (Linear Baseline, 12 features):** `StandardScaler` → estimator.
- **Tier B1 (Yeo-Johnson $X$, 12 features):** `PowerTransformer(method="yeo-johnson")` on the 11 continuous features (`CHAS` passed through unchanged) → `StandardScaler`.
- **Tier B2 (Log Target, 12 features):** `TransformedTargetRegressor` modeling $\log(1 + \text{MEDV})$ and inverting via $\exp(\hat{y}) - 1$.
- **Tier B3 (Yeo-Johnson $X$ + Log Target, 12 features):** Combines Tier B1 and Tier B2.
- **Tier C1 (Degree-2 Polynomial on Raw $X$, 90 features):** `PolynomialFeatures(degree=2, include_bias=False)` → `StandardScaler`, creating quadratic and pairwise interaction terms in a collinear regime ($p = 90$ on ~`303` training rows per fold).
- **Tier C2 (Yeo-Johnson $X$ + Degree-2 Polynomial, 90 features):** Skewness transform followed by degree-2 expansion and scaling.
- **Tier C3 (Yeo-Johnson $X$ + Degree-2 Polynomial + Log Target, 90 features):** Combines Tier C2 with $\log(1 + \text{MEDV})$.

To ensure every model family is fairly evaluated across both 12-feature and 90-feature spaces without leaking validation data, `Ridge`, `Lasso`, and `Elastic Net` tune their regularization strength strictly inside each outer training fold via `RidgeCV`, `LassoCV`, and `ElasticNetCV` (nested CV).

```python
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer

# Transform continuous predictors inside CV folds while leaving binary CHAS untouched.
yeo_johnson = ColumnTransformer(
    transformers=[
        ("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=False), CONTINUOUS_COLS),
        ("binary", "passthrough", ["CHAS"]),
    ],
    verbose_feature_names_out=False,
)

# Example Tier C1 vs. Tier C2 pipelines evaluated via 5x5 repeated CV on X_train.
ridge_poly = build_linear_pipeline(
    RidgeCV(alphas=np.logspace(-3, 4, 60)),
    extra_steps=[("poly", PolynomialFeatures(degree=2, include_bias=False))],
)
ridge_yj_poly = build_linear_pipeline(
    RidgeCV(alphas=np.logspace(-3, 4, 60)),
    extra_steps=[("skew", yeo_johnson), ("poly", PolynomialFeatures(degree=2, include_bias=False))],
)
```

*Full nested-CV ablation runner, JSON export, and plotting code: [src/ablation.py](src/ablation.py).*

**Table 5.1: Feature Engineering & Preprocessing Ablation (`5 × 5` Repeated CV on `X_train`, `n = 379`)**

| Tier | Model | Features (Total / Active) | Train RMSE | CV RMSE (Mean ± SD) | CV MAE | CV $R^2$ | Overfit Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A: Linear** | OLS | 12 / 12 | 4.80 | 5.11 ± 0.63 | 3.66 | 0.697 | +0.31 |
| **A: Linear** | Ridge | 12 / 12 | 4.81 | 5.11 ± 0.65 | 3.63 | 0.697 | +0.30 |
| **A: Linear** | Lasso | 12 / 12 | 4.80 | 5.12 ± 0.64 | 3.66 | 0.696 | +0.31 |
| **A: Linear** | Elastic Net | 12 / 12 | 4.81 | 5.12 ± 0.67 | 3.64 | 0.696 | +0.30 |
| **B1: YJ(X)** | OLS | 12 / 12 | 4.45 | 4.73 ± 0.48 | 3.54 | 0.740 | +0.28 |
| **B1: YJ(X)** | Ridge | 12 / 12 | 4.46 | 4.74 ± 0.50 | 3.52 | 0.739 | +0.28 |
| **B1: YJ(X)** | Lasso | 12 / 12 | 4.46 | 4.73 ± 0.48 | 3.52 | 0.740 | +0.27 |
| **B1: YJ(X)** | Elastic Net | 12 / 12 | 4.46 | 4.73 ± 0.50 | 3.52 | 0.740 | +0.27 |
| **B2: Log(y)** | OLS | 12 / 12 | 4.42 | 4.65 ± 0.65 | 3.21 | 0.749 | +0.24 |
| **B2: Log(y)** | Ridge | 12 / 12 | 4.47 | 4.69 ± 0.69 | 3.19 | 0.745 | +0.22 |
| **B2: Log(y)** | Lasso | 12 / 12 | 4.44 | 4.68 ± 0.68 | 3.22 | 0.746 | +0.23 |
| **B2: Log(y)** | Elastic Net | 12 / 12 | 4.46 | 4.68 ± 0.69 | 3.21 | 0.746 | +0.23 |
| **B3: YJ(X)+Log(y)** | OLS | 12 / 12 | 4.38 | 4.61 ± 0.64 | 3.36 | 0.752 | +0.24 |
| **B3: YJ(X)+Log(y)** | Ridge | 12 / 12 | 4.39 | 4.62 ± 0.67 | 3.33 | 0.752 | +0.23 |
| **B3: YJ(X)+Log(y)** | Lasso | 12 / 11 | 4.41 | 4.62 ± 0.67 | 3.34 | 0.751 | +0.21 |
| **B3: YJ(X)+Log(y)** | Elastic Net | 12 / 10 | 4.41 | 4.62 ± 0.68 | 3.33 | 0.751 | +0.21 |
| **C1: Poly2** | OLS | 90 / 90 | 2.23 | 4.07 ± 0.95 | 2.81 | 0.795 | +1.84 |
| **C1: Poly2** | **Ridge** | **90 / 90** | **2.49** | **3.64 ± 0.54** | **2.58** | **0.842** | **+1.14** |
| **C1: Poly2** | Lasso | 90 / 53 | 2.71 | 3.72 ± 0.67 | 2.61 | 0.831 | +1.01 |
| **C1: Poly2** | Elastic Net | 90 / 53 | 2.83 | 3.73 ± 0.60 | 2.64 | 0.832 | +0.90 |
| **C2: YJ(X)+Poly2** | OLS | 90 / 90 | 2.23 | 3.90 ± 0.61 | 2.71 | 0.821 | +1.67 |
| **C2: YJ(X)+Poly2** | Ridge | 90 / 90 | 2.47 | 3.83 ± 0.55 | 2.63 | 0.824 | +1.37 |
| **C2: YJ(X)+Poly2** | Lasso | 90 / 49 | 2.96 | 3.80 ± 0.70 | 2.58 | 0.825 | +0.84 |
| **C2: YJ(X)+Poly2** | Elastic Net | 90 / 55 | 3.00 | 3.81 ± 0.70 | 2.59 | 0.824 | +0.81 |
| **C3: YJ+Poly2+Log(y)** | OLS | 90 / 90 | 2.30 | 3.92 ± 0.63 | 2.68 | 0.819 | +1.63 |
| **C3: YJ+Poly2+Log(y)** | Ridge | 90 / 90 | 2.51 | 3.93 ± 0.60 | 2.62 | 0.814 | +1.42 |
| **C3: YJ+Poly2+Log(y)** | Lasso | 90 / 46 | 3.04 | 3.81 ± 0.82 | 2.56 | 0.821 | +0.77 |
| **C3: YJ+Poly2+Log(y)** | Elastic Net | 90 / 46 | 3.06 | 3.82 ± 0.81 | 2.58 | 0.821 | +0.76 |

![Figure 5.1: Feature Engineering and Preprocessing Ablation Comparison](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_5_1_ablation_comparison.png)

*Figure 5.1: 5 × 5 repeated CV RMSE across all 7 preprocessing tiers (Panel A) and Train-vs-CV overfitting gaps between 12-feature linear and 90-feature degree-2 polynomial regimes (Panel B).*

### Key Empirical Findings & Preprocessing Selection

**Table 5.1** and **Figure 5.1** reveal four clear lessons about where feature engineering and regularization each matter:

1. **Skewness and Log-Target Transforms Improve Linear Models (`Tiers B1–B3`):** Mitigating predictor skewness (`Tier B1`) lowers CV RMSE from `5.11` to `4.73` while stabilizing fold variance (`SD` drops from `0.63` to `0.48`). Transforming the target (`Tier B2`) lowers CV MAE from `3.66` to `3.21`, and combining both (`Tier B3`) reaches `4.61` CV RMSE ($R^2 = 0.752$)—an ~`0.50` RMSE (\$500) improvement over raw linear features. Even so, in this low-dimensional 12-feature setting, variance remains tiny (`+0.21 to +0.28` gap) and regularization adds virtually no gain over OLS.
2. **Polynomial Expansion Creates the Exact Regime Where Regularization Beats OLS (`Tier C1`):** Expanding to 90 degree-2 terms exposes OLS to severe overfitting: OLS drives Train RMSE down to `2.23`, yet its CV RMSE lags at `4.07 ± 0.95` (overfitting gap **`+1.84`**). By shrinking collinear polynomial weights, **`Ridge` (`Tier C1`) achieves the best overall CV RMSE (`3.64 ± 0.54`, CV MAE = `2.58`, CV $R^2 = 0.842$)**—improving over linear OLS (`5.11`) by **`1.47` RMSE (\$1,470)**, beating polynomial OLS (`4.07`) by **`0.43` RMSE (\$430)**, and cutting across-fold SD nearly in half (`0.95` $\rightarrow$ `0.54`).
3. **Sparsity vs. Accuracy Tradeoff in Polynomial Space:** Under `Tier C1`, `Lasso` (`3.72 ± 0.67`, $R^2 = 0.831$) and `Elastic Net` (`3.73 ± 0.60`, $R^2 = 0.832$) deliver nearly identical accuracy to Ridge while zeroing out **37 of 90** polynomial terms (`53` active features) and narrowing the Train–CV gap further (`+1.01` and `+0.90`).
4. **Why `Tier C1` Advances Over `Tier C2`/`C3`:** Applying Yeo-Johnson *before* degree-2 polynomials (`C2`) pre-compresses nonlinear curvature that quadratic terms already represent cleanly—helping unregularized OLS slightly (`4.07` $\rightarrow$ `3.90`) but hurting regularized `Ridge` (`3.64` $\rightarrow$ `3.83`), `Lasso` (`3.72` $\rightarrow$ `3.80`), and `Elastic Net` (`3.73` $\rightarrow$ `3.81`). Adding $\log(1 + \text{MEDV})$ (`C3`) further increases CV fold variance (`SD = 0.81–0.82` for Lasso/Elastic Net) because `expm1` back-transformation magnifies upper-tail errors. We therefore lock **Tier C1 (`PolynomialFeatures(degree=2, include_bias=False)` → `StandardScaler`)** as our feature representation for hyperparameter tuning and regularization-path diagnostics in Section 6.

---

## 6. Model Selection, Hyperparameter Tuning & Regularization Paths

With **Tier C1 (`PolynomialFeatures(degree=2, include_bias=False)` → `StandardScaler`, 90 features)** selected in Section 5, we now replace arbitrary defaults with systematic **hyperparameter tuning via `GridSearchCV`** over log-spaced penalty grids (`5 × 5` repeated CV strictly on `X_train`, `n = 379`). Tuning inside the full `Pipeline` ensures that polynomial expansion and standardization remain isolated per CV fold while searching `alpha` (`Ridge`: $10^{-2}$ to $10^{4}$; `Lasso`: $10^{-2.8}$ to $10^{1.2}$) and the 2D `(alpha, l1_ratio)` surface (`Elastic Net`: `l1_ratio` $\in \{0.1, 0.3, 0.5, 0.7, 0.9\}$).

```python
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import PolynomialFeatures

# Tune Ridge, Lasso, and Elastic Net inside Tier C1 pipelines via 5x5 repeated CV.
poly_steps = [("poly", PolynomialFeatures(degree=2, include_bias=False))]
grids = {
    "Ridge": (Ridge(), {"model__alpha": np.logspace(-2, 4, 80)}),
    "Lasso": (Lasso(max_iter=100000, tol=1e-3, random_state=42), {"model__alpha": np.logspace(-2.8, 1.2, 60)}),
    "Elastic Net": (
        ElasticNet(max_iter=100000, tol=1e-3, random_state=42),
        {"model__alpha": np.logspace(-2.8, 1.2, 42), "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
    ),
}
for name, (est, param_grid) in grids.items():
    pipe = build_linear_pipeline(est, scale=True, extra_steps=poly_steps)
    gs = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring=SCORING, refit="rmse", n_jobs=-1)
    gs.fit(X_train, y_train)
```

*Full grid-search runner, `warm_start` path computation, JSON export, and figure generation: [src/tuning.py](src/tuning.py).*

**Table 6.1: Tuned Hyperparameters & Cross-Validation Performance (`Tier C1`, `5 × 5` Repeated CV on `X_train`, `n = 379`)**

| Model | Tuned Hyperparameters | Train RMSE | CV RMSE (Mean ± SD) | CV MAE | CV $R^2$ | Active Features |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **OLS (Tier C1)** | None (unregularized) | 2.23 | 4.068 ± 0.949 | 2.813 | 0.795 | 90 / 90 |
| **Ridge** | `alpha = 0.3935` | 2.49 | 3.562 ± 0.538 | 2.547 | 0.848 | 90 / 90 |
| **Lasso** | `alpha = 0.0065` | 2.54 | 3.552 ± 0.503 | 2.531 | 0.848 | 55 / 90 |
| **Elastic Net** | `alpha = 0.0039`, `l1_ratio = 0.9` | 2.50 | **3.537 ± 0.488** | **2.522** | **0.851** | 64 / 90 |

Tuning over the full `5 × 5` repeated CV surface improves every regularized family over Section 5's coarse inner-CV defaults and widens the lead over unregularized OLS (`4.068 ± 0.949`):
- **Elastic Net (`alpha = 0.0039`, `l1_ratio = 0.9`)** achieves the strongest overall CV performance (**`3.537 ± 0.488` RMSE**, **`2.522` MAE**, **`0.851` $R^2$**) while pruning **26 of 90** polynomial terms (`64` active) and cutting across-fold SD nearly in half relative to OLS (`0.949` $\rightarrow$ `0.488`).
- **Lasso (`alpha = 0.0065`)** achieves nearly identical accuracy (**`3.552 ± 0.503` RMSE**, $R^2 = 0.848$) with an even leaner **55-feature** subset (`35` terms zeroed out).
- **Ridge (`alpha = 0.3935`)** delivers **`3.562 ± 0.538` RMSE** ($R^2 = 0.848$) while retaining all `90` predictors with smoothly shrunk weights.

### Regularization Paths: Smooth Shrinkage vs. Exact Sparsity

![Figure 6.1: Coefficient Regularization Paths in Degree-2 Polynomial Space](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_6_1_regularization_paths.png)

*Figure 6.1: Standardized coefficient regularization paths across log10(alpha) in 90-feature Tier C1 space, contrasting smooth L2 decay (Ridge), sequential L1 sparsity (Lasso), and sparse grouping (Elastic Net).*

**Figure 6.1** contrasts how the three penalties govern coefficient trajectories as $\log_{10}(\alpha)$ increases across all `90` standardized polynomial terms:
- **Panel A (Ridge — Smooth Shrinkage):** All `90` curves decay smoothly and asymptotically toward zero without ever crossing into exact sparsity. At $\alpha^* = 0.3935$, large opposing interaction weights (such as `RM * TAX` and `TAX * PTRATIO`) are reigned in together rather than dropped.
- **Panel B (Lasso — Sequential Sparsity):** The $L_1$ corner condition forces weaker and redundant polynomial terms strictly to `0` one by one as $\alpha$ rises. At $\alpha^* = 0.0065$, `35` collinear terms are eliminated outright while strong nonlinear drivers such as `RM^2` persist deep into the high-penalty regime.
- **Panel C (Elastic Net — Sparse Grouping):** Combining $90\%$ $L_1$ with $10\%$ $L_2$ (`l1_ratio = 0.9`, $\alpha^* = 0.0039$) preserves exact sparsity (`64/90` active) while dampening extreme coefficient swings at the left edge—notice how `TAX * PTRATIO` and `RM * TAX` peak smoothly around `±10` instead of spiking to `±15–17` under unmixed penalties.

### Bias–Variance Tradeoff Across $\log_{10}(\alpha)$

![Figure 6.2: Cross-Validation Error vs. Regularization Strength](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_6_2_cv_error_vs_alpha.png)

*Figure 6.2: 5 × 5 repeated CV RMSE tuning curves (±1 SE) across log10(alpha) for Ridge, Lasso (with active feature counts), and Elastic Net l1_ratio slices.*

**Figure 6.2** maps out the classic U-shaped bias–variance curve across all three tuned models:
- **Left of $\alpha^*$ (Under-Regularized / High Variance):** Letting $\alpha \rightarrow 0$ reproduces OLS's overfitting—CV RMSE climbs back toward `4.0+` while the `± 1 SE` band widens noticeably.
- **At $\alpha^*$ (Optimal Balance):** Each model reaches a clean minimum around `3.54–3.56` RMSE (`Ridge` at `alpha = 0.39`, `Lasso` at `alpha = 0.0065` with ~`55` active terms shown on the top axis, and `Elastic Net` along the winning `l1_ratio = 0.9` slice at `alpha = 0.0039`).
- **Right of $\alpha^*$ (Over-Regularized / High Bias):** Increasing $\alpha$ beyond the minimum strips away genuine signal—pushing CV RMSE rapidly past `5.0–6.5` as active features collapse toward `0` (mirroring the `alpha=1.0` over-shrinkage error analyzed in Section 4).

### Surviving Features & Sparsity Structure

![Figure 6.3: Tuned Model Coefficients and Sparsity Breakdown](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_6_3_tuned_coefs_and_sparsity.png)

*Figure 6.3: Top 15 standardized polynomial coefficients (Panel A) and surviving active feature counts by term category across tuned Ridge, Lasso, and Elastic Net (Panel B).*

Examining the surviving standardized terms in **Figure 6.3** explains *why* degree-2 polynomials paired with regularization capture housing prices far better than linear models:
- **Panel A (Top 15 Polynomial Terms):** Both `RM^2` (`+7.82` Ridge, `+8.39` Lasso, `+7.91` Elastic Net) and `LSTAT^2` (`+5.44`, `+5.89`, `+5.67`) rank among the strongest drivers—directly capturing the convex curvature observed in Section 2's scatter plots (`Figure 2.2`). Key cross-feature interactions (`RM * TAX`, `TAX * PTRATIO`, `RM * RAD`, `CHAS * RM`, `RM * PTRATIO`) model how dwelling size and tax/school quality compound each other.
- **Panel B (Surviving Terms by Category):** Where `Ridge` keeps all `90` features (`12` main effects, `12` quadratics, `66` interactions), `Lasso` drops `7` of `12` main effects (`5` retained), `2` quadratics (`10` retained), and `26` interactions (`40` retained)—letting nonlinear terms absorb signal once carried by raw linear columns. `Elastic Net` retains `8` main effects, `10` quadratics, and `46` interactions (`64/90` total), striking a middle ground that yields the lowest CV error and tightest fold stability.

---

## 7. Final Hold-Out Evaluation & Error Analysis

With feature engineering (`Tier C1`) and every hyperparameter locked strictly inside `X_train` (`n = 379`), we now unlock the 127-row hold-out test set **once** to measure true out-of-sample generalization across all five candidate pipelines.

```python
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import PolynomialFeatures

# Refit the CV-selected Elastic Net pipeline once on full X_train and evaluate on X_test.
final_pipe = build_linear_pipeline(
    ElasticNet(alpha=0.003893, l1_ratio=0.9, max_iter=100000, tol=1e-3, random_state=42),
    scale=True,
    extra_steps=[("poly", PolynomialFeatures(degree=2, include_bias=False))],
)
final_pipe.fit(X_train, y_train)
holdout_metrics = evaluate_holdout(final_pipe, X_train, y_train, X_test, y_test)
```

*Full single-shot hold-out benchmark, diagnostic plots, worst-residual audit, and `MEDV < 50.0` sensitivity track: [src/evaluate.py](src/evaluate.py).*

**Table 7.1: Final Train, CV (`5 × 5` Repeated), and Hold-Out Test Benchmark (`n_train = 379`, `n_test = 127`)**

| Model | Tier (Features) | Train RMSE | CV RMSE (Mean ± SD) | Test RMSE | Test MAE | Test $R^2$ | Active Features |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **OLS Linear** | Tier A (12) | 4.836 | 5.109 ± 0.626 | 4.523 | 2.974 | 0.708 | 12 / 12 |
| **OLS Poly-2** | Tier C1 (90) | 2.349 | 4.068 ± 0.949 | 3.744 | 2.388 | 0.800 | 90 / 90 |
| **Tuned Ridge** (`alpha = 0.3935`) | Tier C1 (90) | 2.558 | 3.562 ± 0.538 | 3.517 | 2.210 | 0.823 | 90 / 90 |
| **Tuned Lasso** (`alpha = 0.0065`) | Tier C1 (90) | 2.621 | 3.552 ± 0.503 | 3.521 | **2.200** | 0.823 | 55 / 90 |
| **Tuned Elastic Net** (`alpha = 0.0039`, `l1 = 0.9`) | Tier C1 (90) | 2.586 | **3.537 ± 0.488** | **3.512** | 2.210 | **0.824** | 64 / 90 |

**Table 7.1** confirms that cross-validation selection translated cleanly to unseen data:
- **End-to-End Improvement Over Naive Linear Baseline:** Moving from `OLS Linear (Tier A)` (`Test RMSE = 4.523`, `Test MAE = 2.974`, $R^2 = 0.708$) to **Tuned Elastic Net (`Tier C1`)** cuts hold-out Test RMSE by **`1.011` (\$1,011)** down to **`3.512`**, lowers Test MAE by **`0.764` (\$764)** down to **`2.210`**, and lifts Test $R^2$ by **`+0.116`** (`0.708` $\rightarrow$ `0.824`).
- **Regularization Beats Unregularized Polynomial OLS:** `OLS Poly-2` improves on linear OLS (`3.744` vs. `4.523`), yet all three regularized models outperform `OLS Poly-2` on Test RMSE (`3.512–3.521` vs. `3.744`), Test MAE (`2.200–2.210` vs. `2.388`), and Test $R^2$ (`0.823–0.824` vs. `0.800`).
- **Consistent Ranking Across CV and Test:** Elastic Net (`3.512`) and Ridge (`3.517`) sit within `0.005` RMSE, while **Tuned Lasso (`3.521`)** posts the lowest Test MAE (`2.200`) using only **55 of 90** polynomial terms.

### Residual Diagnostics on the Hold-Out Test Set

![Figure 7.1: Hold-Out Test Residual Diagnostics for Tuned Elastic Net vs. OLS Linear](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_7_1_residual_diagnostics.png)

*Figure 7.1: Hold-out test diagnostics (n = 127) for Tuned Elastic Net (Tier C1) vs. OLS Linear: Predicted vs. Actual, Residuals vs. Fitted, residual distributions, and Normal Q-Q plot.*

**Figure 7.1** inspects the 127 hold-out predictions of the CV-selected **Tuned Elastic Net (`Tier C1`)** model against the linear OLS baseline:
- **Panel A (Predicted vs. Actual):** Elastic Net (`green`) clusters noticeably tighter around the ideal $y = x$ diagonal than linear OLS (`grey`), especially across the mid-range (`MEDV` `12–35`). Two of the three censored test tracts (`MEDV = 50.0`) sit near the upper-right ceiling (`yhat = 48.7` and `45.9`), while the third (`Row #371`) falls far below the diagonal (`yhat = 26.8`).
- **Panel B (Residuals vs. Fitted):** Most uncensored residuals lie symmetrically inside the `± 2 SD` band (`± 7.04`), showing that degree-2 polynomial terms successfully absorb the U-shaped curvature seen in linear models. The main exception is the isolated positive spike at `+23.15` (`Row #371`).
- **Panel C (Residual Distribution):** Relative to linear OLS (`SD = 4.54`), Elastic Net narrows the hold-out residual spread (`SD = 3.52`) and sharpens the central peak around `0`.
- **Panel D (Normal Q-Q Plot):** Central quantiles track the normal reference line closely ($R = 0.891$), with right-tail departure driven almost entirely by two extreme positive underpredictions (`+23.15` and `+13.23`).

### Worst-Error Audit & Right-Censoring Sensitivity Track (`MEDV = 50.0`)

![Figure 7.2: Top 10 Largest Hold-Out Errors and Right-Censoring Sensitivity Analysis](https://raw.githubusercontent.com/Minhhoang2606/ridge-lasso-elasticnet-boston-housing/main/figures/fig_7_2_error_censoring_analysis.png)

*Figure 7.2: Top 10 largest absolute hold-out errors for Tuned Elastic Net flagging MEDV = 50.0 tracts (Panel A) and right-censoring sensitivity across all 5 final pipelines (Panel B).*

**Figure 7.2** dissects the largest hold-out misses and quantifies how the `MEDV = 50.0` ceiling distorts aggregate test metrics:

1. **Single-Row Censoring Anomaly (`Row #371`, residual `+23.15`):** On **Panel A**, `Row #371` (`y_true = 50.0`, `yhat = 26.8`, `CRIM = 9.23`, `RM = 6.22`, `LSTAT = 9.53`, `RAD = 24`, `TAX = 666`) alone accounts for `34.2%` of Elastic Net's entire test sum of squared errors (`23.15^2 = 536.0` out of `127 × 3.512^2 = 1566.8`). Across the `3` censored test rows combined, Elastic Net records a subset RMSE of `13.593` (`MAE = 9.494`).
2. **Polynomial Boundary Extrapolation (`Row #365`, residual `-9.64`) & Local Outliers (`Row #409`, `+13.23`):** `Row #365` has `RM = 3.561`—the lowest room count in the entire 506-row dataset—so the strong positive `RM^2` term extrapolates upward (`yhat = 37.1` vs. `y_true = 27.5`), illustrating how quadratic polynomials can overshoot at sparse domain boundaries. Meanwhile, `Row #409` (`y_true = 27.5`, `yhat = 14.3`) reflects high crime (`CRIM = 14.44`) and `LSTAT = 19.78` in a tract whose true price defies standard neighborhood predictors.
3. **Right-Censoring Sensitivity Track (Panel B):** Removing the `3` capped test rows (`n = 124` uncensored test tracts) drops **Tuned Elastic Net**'s Test RMSE from **`3.512` down to `2.857`** (Test MAE `2.034`, $R^2 = 0.841$). Better still, when we re-fit the exact tuned pipeline strictly on uncensored rows (`exclude_censored=True`: `n_train = 367`, `n_test = 123`), **Tuned Ridge** reaches `2.508` Test RMSE ($R^2 = 0.876$) and **Tuned Elastic Net** reaches **`2.528` Test RMSE** (`Test MAE = 1.838`, $R^2 = 0.874$)—confirming that nearly a full \$1,000 of apparent Test RMSE (`3.51` vs. `2.53`) stems from the artificial `MEDV = 50.0` recording cap rather than model failure.

---

## 8. Limitations, Ethical Reflections & Practical Takeaways

### Modeling Limitations on Housing Data

Even with leakage-free degree-2 polynomial pipelines and CV-tuned regularization, three structural limits bound what linear-in-parameters models can achieve on this dataset:

1. **Right-Censoring Ceiling (`MEDV = 50.0`):** Squared-error regression cannot naturally flatten at an artificial reporting cap. As Section 7 showed, a single capped outlier (`Row #371`, residual `+23.15`) drove `34.2%` of Elastic Net's entire test sum of squared errors, and refitting on uncensored tracts (`MEDV < 50.0`) lowered Test RMSE from `3.512` down to `2.528` ($R^2 = 0.874$). For real valuation pipelines with top-coded targets, pair diagnostics with censored regression (e.g., Tobit) or stratify high-value properties separately.
2. **Quadratic Boundary Extrapolation:** Degree-2 expansion cut hold-out Test RMSE by `1.011` (\$1,011) below linear OLS (`4.523` $\rightarrow$ `3.512`), yet global quadratic curves can overshoot at sparse feature extremes—seen in `Row #365` (`RM = 3.561`, predicted `37.1` vs. actual `27.5`). When extrapolation safety matters, consider bounded splines (`SplineTransformer`) or tree ensembles (`HistGradientBoostingRegressor`).
3. **Small Sample Size ($n = 506$, $n_{\text{test}} = 127$):** Across `5 × 5` repeated CV folds, RMSE standard deviation sits around `0.49–0.54`. As a result, tiny hold-out differences among **Tuned Elastic Net** (`3.512`), **Tuned Ridge** (`3.517`), and **Tuned Lasso** (`3.521`) lie well within sampling variance—making feature sparsity (`55–64` vs. `90` active terms) and fold stability the decisive practical differentiators.

### Ethical Reflections & Modern Replacement Benchmarks

`scikit-learn` removed `load_boston()` in v1.2 because the 1978 Harrison–Rubinfeld dataset embeds ethical flaws—most visibly `B = 1000(B_k - 0.63)^2`, which encodes an unsubstantiated assumption about racial self-segregation, alongside 1970s socioeconomic framing (`LSTAT`). Even after dropping `B` (`drop_ethical_b=True`), this dataset should be treated strictly as a historical benchmark for demonstrating statistical methodology—never as a template for modern real-estate appraisal, lending, or municipal tax policy.

For new regression tutorials and production benchmarks, use modern ethical housing datasets instead:

```python
from sklearn.datasets import fetch_california_housing

# Modern scikit-learn replacement: 20,640 California census block groups, 8 features.
X_cal, y_cal = fetch_california_housing(return_X_y=True, as_frame=True)
```

Two strong drop-in replacements are **California Housing** (`fetch_california_housing`, `20,640` rows, `8` clean numeric census attributes) and the **Ames Housing** dataset (`2,930` rows, `79` rich structural and neighborhood features ideal for mixed categorical/numeric regularization pipelines).

### Practical Decision Matrix: OLS vs. Ridge vs. Lasso vs. Elastic Net

**Table 8.1: Practical Model Selection Guide for Tabular Linear Regression**

| Model | Penalty & Geometry | When to Choose | Key Strengths | Required Setup & Watch-Outs |
| :--- | :--- | :--- | :--- | :--- |
| **OLS** | None (unpenalized RSS) | Low-dimensional ($n \gg p$), low-VIF features where unbiased inference is the goal | Scale-invariant predictions; closed-form standard errors and $p$-values | Variance explodes under multicollinearity (`Table 2.2`) or polynomial expansion (`4.07` vs. `3.54` CV RMSE) |
| **Ridge** | $L_2$: $\alpha \sum \beta_j^2$ (smooth hypersphere) | Dense collinear features where most predictors carry small, distributed signal | Stabilizes correlated clusters (`RAD`–`TAX`, `Poly-2`); lowest tuning complexity (`RidgeCV`) | Must standardize features first; keeps all coefficients non-zero (`90/90` active) |
| **Lasso** | $L_1$: $\alpha \sum \mathrm{abs}(\beta_j)$ (diamond corners) | High-dimensional sparse signals needing compact, interpretable models | Zeros out redundant terms (`55/90` active, lowest Test MAE `2.200`) | Must standardize; picks arbitrarily within tightly correlated pairs; tune $\alpha$ via CV (never copy `Ridge` $\alpha$) |
| **Elastic Net** | $L_1 + L_2$: $\lambda\rho\sum\mathrm{abs}(\beta_j) + \frac{\lambda(1-\rho)}{2}\sum\beta_j^2$ | Correlated nonlinear or polynomial spaces wanting sparsity *plus* stability | Combines $L_1$ pruning with $L_2$ grouping (`64/90` active, lowest CV/Test RMSE `3.537` / `3.512`) | Must standardize; requires tuning both `alpha` and `l1_ratio` on a 2D CV grid |

### Engineering Checklist & Reproducing This Study

Every flaw identified in typical introductory regularization tutorials has a direct, verified fix in this repository:

1. **Replaced removed API:** Cached OpenML fetch with deterministic schema validation (`drop_ethical_b=True`) in [src/data.py](src/data.py).
2. **Audited distributions & multicollinearity:** Quantified skewness, non-linear rank gaps, and VIF clusters in [src/eda.py](src/eda.py).
3. **Locked leakage boundaries:** Centralized `random_state=42` splitting, KS balance checks, and `5 × 5` repeated CV in [src/pipeline.py](src/pipeline.py).
4. **Scaled features & aligned/tuned penalties:** Demonstrated unit-scale distortion and $1/(2n)$ objective differences in [src/baselines.py](src/baselines.py).
5. **Validated feature engineering via ablation:** Tested skewness, log-target, and degree-2 polynomial tiers strictly inside CV in [src/ablation.py](src/ablation.py).
6. **Tuned penalties & inspected paths:** Searched log-spaced grids via `GridSearchCV` and plotted coefficient paths in [src/tuning.py](src/tuning.py).
7. **Evaluated hold-out once with error audit:** Verified generalization and `MEDV = 50.0` censoring sensitivity in [src/evaluate.py](src/evaluate.py).

To reproduce all JSON summaries (`outputs/`) and 300-DPI figures (`figures/`) from a clean Python environment using [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
python -m src.eda
python -m src.pipeline
python -m src.baselines
python -m src.ablation
python -m src.tuning
python -m src.evaluate
```
