"""Section 4 baselines: Naive unscaled vs. properly scaled models on X_train.

Evaluates OLS, Ridge, Lasso, and Elastic Net (alpha=1.0) with and without
StandardScaler inside 5x5 repeated CV, runs scale-aligned 1/(2n) diagnostics,
computes out-of-fold CV permutation importance, and exports figures and JSON.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold

from src.data import PROJECT_ROOT
from src.pipeline import (
    RANDOM_STATE,
    build_linear_pipeline,
    count_nonzero_coefs,
    evaluate_cv,
    extract_coefficients,
    get_cv_splitter,
    get_train_test_split,
)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"


def make_baseline_specs(n_train: int) -> list[dict]:
    """Define unscaled, scaled, and objective-aligned diagnostic model specs."""
    specs = []
    base_models = [
        ("OLS", lambda: LinearRegression()),
        ("Ridge (alpha=1.0)", lambda: Ridge(alpha=1.0)),
        ("Lasso (alpha=1.0)", lambda: Lasso(alpha=1.0, max_iter=10000)),
        ("Elastic Net (alpha=1.0, l1=0.5)", lambda: ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000)),
    ]
    for name, factory in base_models:
        for scale in (False, True):
            specs.append(
                {
                    "key": f"{name} | {'Scaled' if scale else 'Unscaled'}",
                    "model_name": name,
                    "scale": scale,
                    "track": "baseline",
                    "estimator": factory(),
                }
            )

    # Diagnostic check: match Lasso/ElasticNet penalty scale to Ridge(alpha=1.0) via 1/(2*n_train).
    alpha_aligned = 1.0 / (2.0 * n_train)
    specs.extend(
        [
            {
                "key": f"Lasso (alpha=1/(2n)={alpha_aligned:.6f}) | Scaled",
                "model_name": "Lasso (alpha=1/(2n))",
                "scale": True,
                "track": "aligned_diagnostic",
                "estimator": Lasso(alpha=alpha_aligned, max_iter=10000),
            },
            {
                "key": f"Elastic Net (alpha=1/(2n)={alpha_aligned:.6f}, l1=0.5) | Scaled",
                "model_name": "Elastic Net (alpha=1/(2n), l1=0.5)",
                "scale": True,
                "track": "aligned_diagnostic",
                "estimator": ElasticNet(alpha=alpha_aligned, l1_ratio=0.5, max_iter=10000),
            },
        ]
    )
    return specs


def compute_oof_permutation_importance(
    X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, dict[str, float]]:
    """Compute leakage-free 5-fold out-of-fold RMSE permutation importance for OLS."""
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_importances = []

    for tr_idx, val_idx in kf.split(X_train):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
        pipe = build_linear_pipeline(LinearRegression(), scale=True)
        pipe.fit(X_tr, y_tr)
        perm = permutation_importance(
            pipe,
            X_val,
            y_val,
            scoring="neg_root_mean_squared_error",
            n_repeats=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        fold_importances.append(perm.importances_mean)

    imp_matrix = np.vstack(fold_importances)
    means = imp_matrix.mean(axis=0)
    stds = imp_matrix.std(axis=0, ddof=1)
    return {
        col: {"mean_rmse_increase": float(means[i]), "std_rmse_increase": float(stds[i])}
        for i, col in enumerate(X_train.columns)
    }


def plot_raw_vs_standardized_coefs(
    feature_names: list[str],
    raw_ols: np.ndarray,
    std_ols: np.ndarray,
    perm_imp: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Plot raw OLS, standardized OLS, and CV permutation importance side-by-side."""
    order = np.argsort(np.abs(std_ols))
    ordered_features = [feature_names[i] for i in order]
    raw_vals = raw_ols[order]
    std_vals = std_ols[order]
    perm_means = np.array([perm_imp[f]["mean_rmse_increase"] for f in ordered_features])
    perm_stds = np.array([perm_imp[f]["std_rmse_increase"] for f in ordered_features])

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.8), sharey=True)
    y_pos = np.arange(len(ordered_features))

    def _bar_colors(vals: np.ndarray) -> list[str]:
        return ["#2c5f8a" if v >= 0 else "#c0392b" for v in vals]

    # Panel A: Raw OLS coefficients.
    axes[0].barh(y_pos, raw_vals, color=_bar_colors(raw_vals), alpha=0.88)
    axes[0].axvline(0, color="#333333", linewidth=1.0)
    axes[0].set_title("A. Raw OLS Coefficients\n(Unscaled Units)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Raw Coefficient Estimate", fontsize=9.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ordered_features, fontsize=9.5, fontweight="bold")
    for idx, val in enumerate(raw_vals):
        ha = "left" if val >= 0 else "right"
        offset = 0.35 if val >= 0 else -0.35
        axes[0].text(val + offset, idx, f"{val:.2f}", va="center", ha=ha, fontsize=8.2)
    axes[0].set_xlim(min(raw_vals) - 4.2, max(raw_vals) + 2.5)

    # Panel B: Standardized OLS coefficients.
    axes[1].barh(y_pos, std_vals, color=_bar_colors(std_vals), alpha=0.88)
    axes[1].axvline(0, color="#333333", linewidth=1.0)
    axes[1].set_title("B. Standardized OLS Coefficients\n(Per 1-SD Predictor Change)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Standardized Coefficient", fontsize=9.5)
    for idx, val in enumerate(std_vals):
        ha = "left" if val >= 0 else "right"
        offset = 0.12 if val >= 0 else -0.12
        axes[1].text(val + offset, idx, f"{val:.2f}", va="center", ha=ha, fontsize=8.2)
    axes[1].set_xlim(min(std_vals) - 1.2, max(std_vals) + 1.2)

    # Panel C: Out-of-fold CV permutation importance.
    axes[2].barh(
        y_pos,
        perm_means,
        xerr=perm_stds,
        color="#2e7d32",
        alpha=0.85,
        ecolor="#1b4332",
        capsize=3,
    )
    axes[2].axvline(0, color="#333333", linewidth=1.0)
    axes[2].set_title("C. CV Permutation Importance\n(5-Fold OOF RMSE Increase)", fontsize=11.5, fontweight="bold")
    axes[2].set_xlabel("Mean RMSE Increase ($1,000s)", fontsize=9.5)
    for idx, (m_val, s_val) in enumerate(zip(perm_means, perm_stds)):
        axes[2].text(m_val + s_val + 0.12, idx, f"{m_val:.2f}", va="center", ha="left", fontsize=8.2)
    axes[2].set_xlim(0, max(perm_means + perm_stds) + 1.2)

    fig.suptitle(
        "Why Raw Coefficient Bars Mislead Feature Importance (Fit Strictly on X_train, n = 379)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scale_distortion_and_shrinkage(
    feature_names: list[str],
    feature_stds: pd.Series,
    ridge_distortion: dict[str, dict[str, float]],
    std_coefs_by_model: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot unscaled Ridge distortion by feature SD and alpha=1.0 shrinkage across models."""
    ordered_by_sd = list(feature_stds.sort_values().index)
    unscaled_shift = [ridge_distortion[f]["unscaled_pct_change_signed"] for f in ordered_by_sd]
    scaled_shift = [ridge_distortion[f]["scaled_pct_change_signed"] for f in ordered_by_sd]
    y_labels_sd = [f"{f} (SD={feature_stds[f]:.2f})" for f in ordered_by_sd]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))
    y_pos = np.arange(len(ordered_by_sd))
    bar_h = 0.38

    # Panel A: Signed % shift relative to OLS magnitude under Ridge(alpha=1.0).
    axes[0].barh(y_pos + bar_h / 2, unscaled_shift, height=bar_h, color="#c0392b", alpha=0.88, label="Unscaled Ridge (alpha=1.0)")
    axes[0].barh(y_pos - bar_h / 2, scaled_shift, height=bar_h, color="#2c5f8a", alpha=0.88, label="Scaled Ridge (alpha=1.0)")
    axes[0].axvline(0, color="#333333", linewidth=1.0)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(y_labels_sd, fontsize=9)
    axes[0].set_xlabel("Coefficient Shift Relative to |OLS| (%)", fontsize=9.5)
    axes[0].set_title(
        "A. Scale Distortion in Ridge(alpha=1.0)\n(Ordered by Predictor Standard Deviation)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].legend(loc="lower left", fontsize=8.8)

    # Panel B: Standardized coefficients at alpha=1.0 for scaled pipelines.
    ols_abs_order = np.argsort(np.abs(std_coefs_by_model["OLS"]))
    ordered_by_ols = [feature_names[i] for i in ols_abs_order]
    y_pos_b = np.arange(len(ordered_by_ols))
    model_palette = [
        ("OLS", "#34495e"),
        ("Ridge (alpha=1.0)", "#2c5f8a"),
        ("Lasso (alpha=1.0)", "#d35400"),
        ("Elastic Net (alpha=1.0, l1=0.5)", "#8e44ad"),
    ]
    offsets = np.linspace(-0.30, 0.30, len(model_palette))
    for offset, (m_label, color) in zip(offsets, model_palette):
        vals = std_coefs_by_model[m_label][ols_abs_order]
        axes[1].barh(y_pos_b + offset, vals, height=0.18, color=color, alpha=0.9, label=m_label)

    axes[1].axvline(0, color="#333333", linewidth=1.0)
    axes[1].set_yticks(y_pos_b)
    axes[1].set_yticklabels(ordered_by_ols, fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Standardized Coefficient Estimate", fontsize=9.5)
    axes[1].set_title(
        "B. Scaled Pipelines at alpha=1.0\n(Lasso & Elastic Net Over-Shrunk by 1/(2n) Scaling)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        "How Unscaled Penalties Distort Shrinkage and Why alpha=1.0 Is Non-Comparable",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run all Section 4 baseline comparisons and save verified metrics and plots."""
    sns.set_theme(style="whitegrid", context="notebook")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = get_train_test_split(drop_ethical_b=True, exclude_censored=False)
    assert X_train.shape == (379, 12), f"Expected (379, 12), got {X_train.shape}"

    feature_names = list(X_train.columns)
    feature_stds = X_train.std(ddof=0)
    cv = get_cv_splitter()
    specs = make_baseline_specs(n_train=len(X_train))

    results = []
    std_coefs_by_scaled_model: dict[str, np.ndarray] = {}
    raw_coefs_by_unscaled_model: dict[str, np.ndarray] = {}
    std_equiv_by_key: dict[str, np.ndarray] = {}

    for spec in specs:
        pipe = build_linear_pipeline(spec["estimator"], scale=spec["scale"])
        cv_metrics = evaluate_cv(pipe, X_train, y_train, cv=cv)
        pipe.fit(X_train, y_train)
        fitted_coefs = extract_coefficients(pipe)
        n_nonzero = count_nonzero_coefs(pipe)

        if spec["scale"]:
            std_equiv = fitted_coefs.copy()
            if spec["track"] == "baseline":
                std_coefs_by_scaled_model[spec["model_name"]] = std_equiv
        else:
            std_equiv = fitted_coefs * feature_stds.to_numpy()
            if spec["track"] == "baseline":
                raw_coefs_by_unscaled_model[spec["model_name"]] = fitted_coefs.copy()

        std_equiv_by_key[spec["key"]] = std_equiv
        results.append(
            {
                "key": spec["key"],
                "model_name": spec["model_name"],
                "scale": spec["scale"],
                "track": spec["track"],
                **cv_metrics,
                "n_nonzero_features": n_nonzero,
                "fitted_coefs": {f: float(v) for f, v in zip(feature_names, fitted_coefs)},
                "std_equiv_coefs": {f: float(v) for f, v in zip(feature_names, std_equiv)},
            }
        )

    # Verify OLS invariance to linear feature scaling.
    ols_unscaled = next(r for r in results if r["key"] == "OLS | Unscaled")
    ols_scaled = next(r for r in results if r["key"] == "OLS | Scaled")
    assert np.isclose(ols_unscaled["cv_rmse_mean"], ols_scaled["cv_rmse_mean"], atol=1e-10)
    assert np.allclose(
        std_equiv_by_key["OLS | Unscaled"], std_equiv_by_key["OLS | Scaled"], atol=1e-10
    )

    # Quantify Ridge(alpha=1.0) scale distortion relative to OLS standardized coefficients.
    ols_std_vec = std_equiv_by_key["OLS | Scaled"]
    ridge_unscaled_vec = std_equiv_by_key["Ridge (alpha=1.0) | Unscaled"]
    ridge_scaled_vec = std_equiv_by_key["Ridge (alpha=1.0) | Scaled"]

    ridge_distortion = {}
    for idx, feat in enumerate(feature_names):
        o_val = float(ols_std_vec[idx])
        u_val = float(ridge_unscaled_vec[idx])
        s_val = float(ridge_scaled_vec[idx])
        ridge_distortion[feat] = {
            "feature_std": float(feature_stds[feat]),
            "ols_std_coef": o_val,
            "ridge_unscaled_std_equiv": u_val,
            "ridge_scaled_std_coef": s_val,
            "unscaled_pct_shrinkage_abs": float(100.0 * (1.0 - abs(u_val) / abs(o_val))),
            "scaled_pct_shrinkage_abs": float(100.0 * (1.0 - abs(s_val) / abs(o_val))),
            "unscaled_pct_change_signed": float(100.0 * (u_val - o_val) / abs(o_val)),
            "scaled_pct_change_signed": float(100.0 * (s_val - o_val) / abs(o_val)),
        }

    perm_imp = compute_oof_permutation_importance(X_train, y_train)

    summary = {
        "n_train": int(len(X_train)),
        "alpha_aligned": float(1.0 / (2.0 * len(X_train))),
        "feature_stds_ddof0": {f: float(feature_stds[f]) for f in feature_names},
        "models": results,
        "ridge_scale_distortion": ridge_distortion,
        "ols_oof_permutation_importance": perm_imp,
    }

    summary_path = OUTPUTS_DIR / "baselines_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_raw_vs_standardized_coefs(
        feature_names=feature_names,
        raw_ols=raw_coefs_by_unscaled_model["OLS"],
        std_ols=std_coefs_by_scaled_model["OLS"],
        perm_imp=perm_imp,
        out_path=FIGURES_DIR / "fig_4_1_raw_vs_standardized_coefs.png",
    )
    plot_scale_distortion_and_shrinkage(
        feature_names=feature_names,
        feature_stds=feature_stds,
        ridge_distortion=ridge_distortion,
        std_coefs_by_model=std_coefs_by_scaled_model,
        out_path=FIGURES_DIR / "fig_4_2_scale_distortion_shrinkage.png",
    )
    print(f"Baselines complete. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
