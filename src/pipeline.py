"""Experimental design, leakage-free pipeline construction, and evaluation utilities.

Centralizes the train/test split, 5x5 repeated k-fold cross-validation scheme,
scikit-learn Pipeline assembly, coefficient inspection, and standardized scoring
across Train, CV, and Hold-Out Test tracks.
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, RepeatedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import PROJECT_ROOT, load_boston_modeling

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_N_SPLITS = 5
CV_N_REPEATS = 5
SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def get_train_test_split(
    drop_ethical_b: bool = True,
    exclude_censored: bool = False,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load Boston Housing data and return a reproducible train/test split.

    Parameters
    ----------
    drop_ethical_b : bool
        Whether to exclude the `B` racial demographic feature before splitting.
    exclude_censored : bool
        If True, removes right-censored rows (`MEDV >= 50.0`) for sensitivity checks.
    test_size : float
        Fraction of samples reserved for the hold-out test set.
    random_state : int
        Random seed governing the split.
    """
    X, y = load_boston_modeling(drop_ethical_b=drop_ethical_b)
    if exclude_censored:
        mask = y < 50.0
        X = X.loc[mask].copy()
        y = y.loc[mask].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_cv_splitter(
    n_splits: int = CV_N_SPLITS,
    n_repeats: int = CV_N_REPEATS,
    random_state: int = RANDOM_STATE,
) -> RepeatedKFold:
    """Return the deterministic RepeatedKFold cross-validator for training data."""
    return RepeatedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )


def build_linear_pipeline(
    estimator,
    scale: bool = True,
    extra_steps: list[tuple] | None = None,
    log_target: bool = False,
):
    """Assemble a leakage-free Pipeline with optional transforms and scaling.

    Parameters
    ----------
    estimator : BaseEstimator
        Scikit-learn linear or regularized regression estimator.
    scale : bool
        If True, inserts a StandardScaler step immediately before the estimator.
    extra_steps : list[tuple] | None
        Optional preprocessing steps placed prior to scaling (e.g., PowerTransformer,
        PolynomialFeatures).
    log_target : bool
        If True, wraps the pipeline in a TransformedTargetRegressor using log1p/expm1.
    """
    steps: list[tuple] = []
    if extra_steps:
        steps.extend(extra_steps)
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    pipe = Pipeline(steps)

    if log_target:
        return TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
    return pipe


def extract_coefficients(fitted_estimator) -> np.ndarray:
    """Unwrap GridSearchCV, TransformedTargetRegressor, and Pipeline to return coef_."""
    est = fitted_estimator
    if isinstance(est, GridSearchCV):
        est = est.best_estimator_
    if isinstance(est, TransformedTargetRegressor):
        est = est.regressor_
    if isinstance(est, Pipeline):
        est = est.named_steps.get("model", est[-1])
    return np.asarray(est.coef_, dtype=float).ravel()


def count_nonzero_coefs(fitted_estimator, tol: float = 1e-8) -> int:
    """Count slope coefficients with absolute magnitude exceeding `tol`."""
    coefs = extract_coefficients(fitted_estimator)
    return int(np.sum(np.abs(coefs) > tol))


def evaluate_cv(
    estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: RepeatedKFold | None = None,
) -> dict[str, float]:
    """Run repeated k-fold cross-validation strictly on training data and summarize metrics."""
    splitter = cv if cv is not None else get_cv_splitter()
    cv_res = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=splitter,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
    )
    return {
        "train_rmse_mean": float(-np.mean(cv_res["train_rmse"])),
        "train_rmse_std": float(np.std(cv_res["train_rmse"], ddof=1)),
        "cv_rmse_mean": float(-np.mean(cv_res["test_rmse"])),
        "cv_rmse_std": float(np.std(cv_res["test_rmse"], ddof=1)),
        "train_mae_mean": float(-np.mean(cv_res["train_mae"])),
        "train_mae_std": float(np.std(cv_res["train_mae"], ddof=1)),
        "cv_mae_mean": float(-np.mean(cv_res["test_mae"])),
        "cv_mae_std": float(np.std(cv_res["test_mae"], ddof=1)),
        "train_r2_mean": float(np.mean(cv_res["train_r2"])),
        "train_r2_std": float(np.std(cv_res["train_r2"], ddof=1)),
        "cv_r2_mean": float(np.mean(cv_res["test_r2"])),
        "cv_r2_std": float(np.std(cv_res["test_r2"], ddof=1)),
    }


def evaluate_holdout(
    fitted_estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | int]:
    """Compute Train and Hold-Out Test RMSE, MAE, R2, and active feature count."""
    y_train_pred = fitted_estimator.predict(X_train)
    y_test_pred = fitted_estimator.predict(X_test)
    return {
        "train_rmse": float(root_mean_squared_error(y_train, y_train_pred)),
        "train_mae": float(mean_absolute_error(y_train, y_train_pred)),
        "train_r2": float(r2_score(y_train, y_train_pred)),
        "test_rmse": float(root_mean_squared_error(y_test, y_test_pred)),
        "test_mae": float(mean_absolute_error(y_test, y_test_pred)),
        "test_r2": float(r2_score(y_test, y_test_pred)),
        "n_nonzero_features": count_nonzero_coefs(fitted_estimator),
    }


def _target_stats(y: pd.Series) -> dict[str, float | int]:
    """Summarize target distribution and right-censoring counts for a split."""
    n_cap = int((y == 50.0).sum())
    return {
        "n": int(len(y)),
        "mean": float(y.mean()),
        "std": float(y.std(ddof=1)),
        "median": float(y.median()),
        "min": float(y.min()),
        "max": float(y.max()),
        "medv_50_count": n_cap,
        "medv_50_pct": float(100.0 * n_cap / len(y)),
    }


def verify_protocol() -> dict:
    """Verify split integrity, zero-leakage scaling, and CV/metric helpers."""
    X_full, _ = load_boston_modeling(drop_ethical_b=True)
    X_train, X_test, y_train, y_test = get_train_test_split(
        drop_ethical_b=True, exclude_censored=False
    )

    assert len(X_train) + len(X_test) == 506
    assert X_train.shape[1] == 12
    assert "B" not in X_train.columns
    assert set(X_train.index).isdisjoint(set(X_test.index))

    # Verify StandardScaler inside Pipeline learns statistics strictly from X_train.
    smoke_pipe = build_linear_pipeline(Ridge(alpha=1.0), scale=True)
    smoke_pipe.fit(X_train, y_train)
    scaler_mean = smoke_pipe.named_steps["scaler"].mean_
    assert np.allclose(scaler_mean, X_train.mean().to_numpy(), atol=1e-10)
    assert not np.allclose(scaler_mean, X_full.mean().to_numpy(), atol=1e-4)

    cv_smoke = evaluate_cv(build_linear_pipeline(Ridge(alpha=1.0)), X_train, y_train)
    n_active = count_nonzero_coefs(smoke_pipe)
    assert n_active == 12 and cv_smoke["cv_rmse_mean"] > 0

    ks_stat, ks_pvalue = stats.ks_2samp(y_train, y_test)
    summary = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "n_total": int(len(X_full)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "feature_names": list(X_train.columns),
        "cv_scheme": f"{CV_N_SPLITS}x{CV_N_REPEATS} RepeatedKFold ({CV_N_SPLITS * CV_N_REPEATS} folds)",
        "cv_total_folds": CV_N_SPLITS * CV_N_REPEATS,
        "approx_val_fold_size": round(len(X_train) / CV_N_SPLITS, 1),
        "train_target": _target_stats(y_train),
        "test_target": _target_stats(y_test),
        "ks_2samp_stat": float(ks_stat),
        "ks_2samp_pvalue": float(ks_pvalue),
        "smoke_check_ridge_cv_rmse": cv_smoke["cv_rmse_mean"],
        "smoke_check_ridge_nonzero_coefs": n_active,
    }

    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    out_path = outputs_dir / "protocol_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = verify_protocol()
    print(f"Protocol verified. Summary saved to outputs/protocol_summary.json")
    print(
        f"Train n={result['n_train']}, Test n={result['n_test']}, "
        f"KS p={result['ks_2samp_pvalue']:.4f}"
    )
