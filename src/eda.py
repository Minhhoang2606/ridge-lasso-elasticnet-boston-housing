"""Exploratory data analysis and multicollinearity diagnostics for Boston Housing.

Computes summary statistics, target right-censoring counts, predictor-to-target
linear/rank correlations, and Variance Inflation Factors (VIF), then exports
verified metrics to `outputs/eda_summary.json` and figures to `figures/`.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression

from src.data import (
    ETHICALLY_EXCLUDED_COLS,
    FEATURE_DESCRIPTIONS,
    PROJECT_ROOT,
    TARGET_COL,
    load_boston_modeling,
    load_boston_raw,
)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"


def compute_vif(X: pd.DataFrame) -> dict[str, float]:
    """Compute Variance Inflation Factor for each feature via 1 / (1 - R^2)
    and cross-check against the inverse correlation matrix diagonal.
    """
    vif_reg: dict[str, float] = {}
    for col in X.columns:
        others = [c for c in X.columns if c != col]
        reg = LinearRegression().fit(X[others], X[col])
        r2 = reg.score(X[others], X[col])
        vif_reg[col] = float(1.0 / (1.0 - r2))

    corr_inv_diag = np.diag(np.linalg.inv(X.corr().to_numpy()))
    reg_vals = np.array([vif_reg[c] for c in X.columns])
    assert np.allclose(reg_vals, corr_inv_diag, atol=1e-6), "VIF cross-check mismatch"
    return vif_reg


def build_eda_summary(df_raw: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict:
    """Compute verified dataset, distribution, censoring, and collinearity stats."""
    features_summary = {}
    for col in df_raw.columns:
        s = df_raw[col]
        pearson_r, _ = stats.pearsonr(s, y)
        spearman_rho, _ = stats.spearmanr(s, y)
        features_summary[col] = {
            "description": FEATURE_DESCRIPTIONS[col],
            "included_in_modeling": col not in ETHICALLY_EXCLUDED_COLS and col != TARGET_COL,
            "min": float(s.min()),
            "median": float(s.median()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "max": float(s.max()),
            "range": float(s.max() - s.min()),
            "skewness": float(stats.skew(s, bias=False)),
            "pearson_r_with_medv": float(pearson_r),
            "spearman_rho_with_medv": float(spearman_rho),
        }

    medv_50_count = int((y == 50.0).sum())
    censoring = {
        "medv_50_count": medv_50_count,
        "medv_50_pct": float(100.0 * medv_50_count / len(y)),
        "medv_min": float(y.min()),
        "medv_max": float(y.max()),
    }

    vif_scores = compute_vif(X)

    # Identify all distinct modeling predictor pairs with strong collinearity (|r| >= 0.70).
    corr_mat = X.corr()
    collinear_pairs = []
    cols = list(X.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr_mat.iloc[i, j])
            if abs(r_val) >= 0.70:
                collinear_pairs.append(
                    {"feature_a": cols[i], "feature_b": cols[j], "pearson_r": r_val}
                )
    collinear_pairs.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

    return {
        "raw_shape": list(df_raw.shape),
        "modeling_shape": [int(X.shape[0]), int(X.shape[1])],
        "missing_count": int(df_raw.isna().sum().sum()),
        "duplicate_count": int(df_raw.duplicated().sum()),
        "excluded_features": ETHICALLY_EXCLUDED_COLS,
        "censoring": censoring,
        "features": features_summary,
        "vif": dict(sorted(vif_scores.items(), key=lambda kv: kv[1], reverse=True)),
        "collinear_pairs_ge_0_70": collinear_pairs,
    }


def plot_distributions(X: pd.DataFrame, y: pd.Series, summary: dict, out_path: Path) -> None:
    """Plot histograms with KDE overlays for the 12 modeling features and MEDV."""
    plot_cols = list(X.columns) + [TARGET_COL]
    df_plot = X.copy()
    df_plot[TARGET_COL] = y

    fig, axes = plt.subplots(3, 5, figsize=(18, 10.5))
    axes_flat = axes.ravel()

    for idx, col in enumerate(plot_cols):
        ax = axes_flat[idx]
        s = df_plot[col]
        is_target = col == TARGET_COL
        color = "#c0392b" if is_target else "#2c5f8a"

        if col == "CHAS":
            counts = s.value_counts().sort_index()
            ax.bar(counts.index.astype(int).astype(str), counts.values, color=color, alpha=0.85, width=0.5)
            ax.set_xlabel("CHAS (0 = No, 1 = Bounds River)", fontsize=9)
        else:
            sns.histplot(s, kde=True, bins=24, color=color, alpha=0.75, ax=ax, line_kws={"linewidth": 1.6})
            ax.set_xlabel(col, fontsize=9)

        skew_val = summary["features"][col]["skewness"]
        ax.set_title(f"{col}" + (" (Target)" if is_target else ""), fontsize=11, fontweight="bold")
        ax.text(
            0.97,
            0.93,
            f"skew = {skew_val:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )

        if is_target:
            n_cap = summary["censoring"]["medv_50_count"]
            pct_cap = summary["censoring"]["medv_50_pct"]
            ax.axvline(50.0, color="#7f1d1d", linestyle="--", linewidth=1.6)
            ax.text(
                48.8,
                ax.get_ylim()[1] * 0.72,
                f"Capped at 50\n(n={n_cap}, {pct_cap:.2f}%)",
                ha="right",
                va="top",
                fontsize=8.2,
                color="#7f1d1d",
                fontweight="bold",
            )

        ax.set_ylabel("Count" if idx % 5 == 0 else "", fontsize=9)
        ax.tick_params(labelsize=8.5)

    for unused_ax in axes_flat[len(plot_cols) :]:
        unused_ax.set_visible(False)

    fig.suptitle(
        "Boston Housing Distributions (12 Modeling Predictors + MEDV Target)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_vs_target(X: pd.DataFrame, y: pd.Series, summary: dict, out_path: Path) -> None:
    """Plot scatter relationships between each modeling feature and MEDV."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 11.5))
    axes_flat = axes.ravel()

    for idx, col in enumerate(X.columns):
        ax = axes_flat[idx]
        x_vals = X[col]
        is_binary = col == "CHAS"

        ax.scatter(x_vals, y, s=16, alpha=0.52, color="#2c5f8a", edgecolors="none")
        if is_binary:
            means = y.groupby(x_vals).mean()
            ax.plot(means.index, means.values, color="#d35400", linewidth=2.0, marker="D", markersize=6)
            ax.set_xticks([0, 1])
        else:
            sns.regplot(
                x=x_vals,
                y=y,
                scatter=False,
                lowess=True,
                ax=ax,
                line_kws={"color": "#d35400", "linewidth": 2.0},
            )

        ax.axhline(50.0, color="#7f1d1d", linestyle="--", linewidth=1.0, alpha=0.65)
        r_val = summary["features"][col]["pearson_r_with_medv"]
        rho_val = summary["features"][col]["spearman_rho_with_medv"]
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("MEDV ($1,000s)" if idx % 4 == 0 else "", fontsize=9)
        ax.text(
            0.97,
            0.95,
            f"r = {r_val:.2f}\n\u03c1 = {rho_val:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )
        ax.tick_params(labelsize=8.5)

    fig.suptitle(
        "Modeling Predictors vs. MEDV (with LOWESS Trend and MEDV=50 Ceiling)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(X: pd.DataFrame, y: pd.Series, out_path: Path) -> None:
    """Plot lower-triangle annotated Pearson correlation matrix for X and MEDV."""
    df_corr = X.copy()
    df_corr[TARGET_COL] = y
    corr = df_corr.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Matrix (12 Modeling Predictors + MEDV)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    plt.xticks(rotation=35, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run the EDA workflow, save JSON summary, and render all Section 2 figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_boston_raw()
    X, y = load_boston_modeling(drop_ethical_b=True)
    summary = build_eda_summary(df_raw, X, y)

    summary_path = OUTPUTS_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_distributions(X, y, summary, FIGURES_DIR / "fig_2_1_distributions.png")
    plot_feature_vs_target(X, y, summary, FIGURES_DIR / "fig_2_2_feature_vs_target.png")
    plot_correlation_heatmap(X, y, FIGURES_DIR / "fig_2_3_correlation_heatmap.png")
    print(f"EDA complete. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
