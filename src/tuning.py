"""Section 6 hyperparameter tuning, regularization paths, and sparsity analysis.

Tunes Ridge, Lasso, and Elastic Net on the winning Tier C1 representation
(degree-2 PolynomialFeatures -> StandardScaler) strictly inside X_train via
5x5 repeated CV, and exports tuned CV summaries plus three diagnostic figures.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.data import PROJECT_ROOT
from src.pipeline import (
    RANDOM_STATE,
    SCORING,
    build_linear_pipeline,
    count_nonzero_coefs,
    evaluate_cv,
    extract_coefficients,
    get_cv_splitter,
    get_train_test_split,
)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"

RIDGE_ALPHAS = np.logspace(-2, 4, 80)
LASSO_ALPHAS = np.logspace(-2.8, 1.2, 60)
ENET_ALPHAS = np.logspace(-2.8, 1.2, 42)
ENET_L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]


def make_poly_steps() -> list[tuple]:
    """Return Tier C1 feature-engineering steps selected in Section 5."""
    return [("poly", PolynomialFeatures(degree=2, include_bias=False))]


def get_poly_feature_names(X_train: pd.DataFrame) -> list[str]:
    """Return human-readable polynomial feature names from Tier C1 expansion."""
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly.fit(X_train)
    return [name.replace(" ", " * ") for name in poly.get_feature_names_out(X_train.columns)]


def _extract_grid_summary(
    grid: GridSearchCV, model_name: str, feature_names: list[str]
) -> tuple[dict, pd.DataFrame]:
    """Extract best CV metrics, active counts, and full grid curve DataFrame."""
    cv_df = pd.DataFrame(grid.cv_results_)
    best_idx = int(grid.best_index_)
    best_row = cv_df.iloc[best_idx]
    best_pipe = grid.best_estimator_
    coefs = extract_coefficients(best_pipe)

    summary_row = {
        "model_name": model_name,
        "best_params": {k.replace("model__", ""): float(v) for k, v in grid.best_params_.items()},
        "train_rmse_mean": float(-best_row["mean_train_rmse"]),
        "train_rmse_std": float(best_row["std_train_rmse"]),
        "cv_rmse_mean": float(-best_row["mean_test_rmse"]),
        "cv_rmse_std": float(best_row["std_test_rmse"]),
        "cv_mae_mean": float(-best_row["mean_test_mae"]),
        "cv_mae_std": float(best_row["std_test_mae"]),
        "cv_r2_mean": float(best_row["mean_test_r2"]),
        "cv_r2_std": float(best_row["std_test_r2"]),
        "n_total_features": int(len(coefs)),
        "n_nonzero_features": int(np.sum(np.abs(coefs) > 1e-8)),
        "coefs": {name: float(val) for name, val in zip(feature_names, coefs)},
    }
    return summary_row, cv_df


def compute_regularization_paths(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_l1_ratio: float,
) -> dict[str, dict]:
    """Compute standardized coefficient paths over log-spaced alpha grids on X_train."""
    prep = Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)), ("scaler", StandardScaler())])
    X_scaled = prep.fit_transform(X_train)
    y_centered = y_train.to_numpy() - float(np.mean(y_train))

    paths = {}
    specs = {
        "Ridge": (Ridge(), RIDGE_ALPHAS),
        "Lasso": (Lasso(max_iter=100000, tol=1e-3, warm_start=True, random_state=RANDOM_STATE), LASSO_ALPHAS),
        "Elastic Net": (
            ElasticNet(
                l1_ratio=best_l1_ratio,
                max_iter=100000,
                tol=1e-3,
                warm_start=True,
                random_state=RANDOM_STATE,
            ),
            ENET_ALPHAS,
        ),
    }
    for name, (base_est, alphas) in specs.items():
        # Sweep from strongest to weakest penalty so warm_start converges smoothly.
        alphas_desc = np.sort(alphas)[::-1]
        est = clone(base_est)
        coef_matrix = []
        active_counts = []
        for alpha in alphas_desc:
            est.set_params(alpha=float(alpha))
            est.fit(X_scaled, y_centered)
            coef_matrix.append(est.coef_.copy())
            active_counts.append(int(np.sum(np.abs(est.coef_) > 1e-8)))
        paths[name] = {
            "alphas": alphas_desc[::-1],
            "coefs": np.vstack(coef_matrix)[::-1],
            "active_counts": np.array(active_counts)[::-1],
        }
    return paths


def plot_regularization_paths(
    paths: dict[str, dict],
    feature_names: list[str],
    best_alphas: dict[str, float],
    best_l1_ratio: float,
    out_path: Path,
) -> None:
    """Plot coefficient trajectories vs. log10(alpha) for Ridge, Lasso, and Elastic Net."""
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.0), sharey=True)
    panels = [
        ("Ridge", "A. Ridge (L2) Regularization Path\nSmooth Shrinkage Toward Zero"),
        ("Lasso", "B. Lasso (L1) Regularization Path\nExact Sparsity & Sequential Selection"),
        (
            "Elastic Net",
            f"C. Elastic Net (L1 + L2, l1_ratio={best_l1_ratio:.2f}) Path\nSparse Grouping of Correlated Terms",
        ),
    ]

    # Highlight the 6 strongest Lasso coefficients at optimal alpha for clean legend/labels.
    lasso_opt_idx = int(np.argmin(np.abs(paths["Lasso"]["alphas"] - best_alphas["Lasso"])))
    top_idx = np.argsort(np.abs(paths["Lasso"]["coefs"][lasso_opt_idx]))[-6:][::-1]
    highlight_colors = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
    highlight_map = {int(idx): highlight_colors[i] for i, idx in enumerate(top_idx)}

    for ax, (name, title) in zip(axes, panels):
        alphas = paths[name]["alphas"]
        coefs = paths[name]["coefs"]
        log_a = np.log10(alphas)

        for j in range(coefs.shape[1]):
            if j in highlight_map:
                ax.plot(
                    log_a,
                    coefs[:, j],
                    color=highlight_map[j],
                    linewidth=2.0,
                    alpha=0.95,
                    label=feature_names[j],
                    zorder=4,
                )
            else:
                ax.plot(log_a, coefs[:, j], color="#b0b8c1", linewidth=0.75, alpha=0.45, zorder=2)

        opt_log_a = np.log10(best_alphas[name])
        ax.axhline(0, color="#333333", linewidth=0.9, linestyle="-")
        ax.axvline(opt_log_a, color="#111111", linewidth=1.6, linestyle="--", zorder=5)

        opt_idx = int(np.argmin(np.abs(alphas - best_alphas[name])))
        n_act = int(paths[name]["active_counts"][opt_idx])
        ax.text(
            opt_log_a + 0.08,
            ax.get_ylim()[1] * 0.82 if name != "Ridge" else 13.5,
            f"alpha*={best_alphas[name]:.4f}\nactive={n_act}/90",
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fffbe6", "edgecolor": "#666666"},
            zorder=6,
        )
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.set_xlabel("log10(alpha)", fontsize=10)

    axes[0].set_ylabel("Standardized Polynomial Coefficient", fontsize=10)
    axes[0].set_ylim(-18, 18)
    # Refresh callout y-position using locked y-limits.
    for ax in axes:
        for txt in ax.texts:
            txt.set_position((txt.get_position()[0], 13.0))

    axes[1].legend(
        loc="lower right",
        fontsize=7.8,
        title="Top Polynomial Terms",
        title_fontsize=8.2,
        framealpha=0.92,
    )
    fig.suptitle(
        "Coefficient Regularization Paths in Degree-2 Polynomial Space (90 Standardized Features)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cv_error_curves(
    grid_dfs: dict[str, pd.DataFrame],
    paths: dict[str, dict],
    best_alphas: dict[str, float],
    best_l1_ratio: float,
    out_path: Path,
) -> None:
    """Plot 5x5 CV RMSE vs. log10(alpha) illustrating bias-variance tradeoffs."""
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8), sharey=True)

    # Panel A: Ridge CV curve.
    ridge_df = grid_dfs["Ridge"].sort_values("param_model__alpha")
    r_log_a = np.log10(ridge_df["param_model__alpha"].astype(float))
    r_mean = -ridge_df["mean_test_rmse"].to_numpy()
    r_se = ridge_df["std_test_rmse"].to_numpy() / np.sqrt(25.0)
    axes[0].plot(r_log_a, r_mean, color="#2c5f8a", linewidth=2.3, label="Mean CV RMSE")
    axes[0].fill_between(r_log_a, r_mean - r_se, r_mean + r_se, color="#2c5f8a", alpha=0.18, label="+/- 1 SE")
    axes[0].axvline(np.log10(best_alphas["Ridge"]), color="#111111", linestyle="--", linewidth=1.5)
    axes[0].scatter([np.log10(best_alphas["Ridge"])], [r_mean.min()], color="#c0392b", s=65, zorder=5)
    axes[0].annotate(
        f"alpha*={best_alphas['Ridge']:.2f}\nCV RMSE={r_mean.min():.3f}",
        xy=(np.log10(best_alphas["Ridge"]), r_mean.min()),
        xytext=(np.log10(best_alphas["Ridge"]) + 0.5, r_mean.min() + 0.65),
        fontsize=8.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eef5fb", "edgecolor": "#2c5f8a"},
    )
    axes[0].set_title("A. Ridge Tuning Curve\n(Bias-Variance Tradeoff)", fontsize=11.2, fontweight="bold")
    axes[0].set_xlabel("log10(alpha)", fontsize=10)
    axes[0].set_ylabel("5x5 Repeated CV RMSE ($1,000s)", fontsize=10)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel B: Lasso CV curve + active feature count on top axis.
    lasso_df = grid_dfs["Lasso"].sort_values("param_model__alpha")
    l_log_a = np.log10(lasso_df["param_model__alpha"].astype(float))
    l_mean = -lasso_df["mean_test_rmse"].to_numpy()
    l_se = lasso_df["std_test_rmse"].to_numpy() / np.sqrt(25.0)
    axes[1].plot(l_log_a, l_mean, color="#d97724", linewidth=2.3, label="Mean CV RMSE")
    axes[1].fill_between(l_log_a, l_mean - l_se, l_mean + l_se, color="#d97724", alpha=0.18, label="+/- 1 SE")
    axes[1].axvline(np.log10(best_alphas["Lasso"]), color="#111111", linestyle="--", linewidth=1.5)
    axes[1].scatter([np.log10(best_alphas["Lasso"])], [l_mean.min()], color="#c0392b", s=65, zorder=5)
    axes[1].annotate(
        f"alpha*={best_alphas['Lasso']:.4f}\nCV RMSE={l_mean.min():.3f}",
        xy=(np.log10(best_alphas["Lasso"]), l_mean.min()),
        xytext=(np.log10(best_alphas["Lasso"]) + 0.38, l_mean.min() + 0.75),
        fontsize=8.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff4ea", "edgecolor": "#d97724"},
    )
    axes[1].set_title("B. Lasso Tuning Curve\n(Active Features vs. Penalty Strength)", fontsize=11.2, fontweight="bold")
    axes[1].set_xlabel("log10(alpha)", fontsize=10)
    axes[1].legend(loc="upper left", fontsize=8.5)

    # Secondary top axis displaying sparsity count along the Lasso grid.
    ax_top = axes[1].twiny()
    ax_top.grid(False)
    ax_top.set_xlim(axes[1].get_xlim())
    tick_positions = np.linspace(l_log_a.min(), l_log_a.max(), 6)
    tick_labels = [
        str(int(paths["Lasso"]["active_counts"][np.argmin(np.abs(np.log10(paths["Lasso"]["alphas"]) - tp))]))
        for tp in tick_positions
    ]
    ax_top.set_xticks(tick_positions)
    ax_top.set_xticklabels(tick_labels, fontsize=8.2)
    ax_top.set_xlabel("Active Polynomial Features (of 90)", fontsize=8.8)

    # Panel C: Elastic Net CV curves across l1_ratio values.
    enet_df = grid_dfs["Elastic Net"].copy()
    enet_df["alpha"] = enet_df["param_model__alpha"].astype(float)
    enet_df["l1_ratio"] = enet_df["param_model__l1_ratio"].astype(float)
    enet_colors = {0.1: "#7fb3d5", 0.3: "#52be80", 0.5: "#2e8b57", 0.7: "#f39c12", 0.9: "#c0392b"}

    for ratio in ENET_L1_RATIOS:
        sub = enet_df[np.isclose(enet_df["l1_ratio"], ratio)].sort_values("alpha")
        is_best = np.isclose(ratio, best_l1_ratio)
        axes[2].plot(
            np.log10(sub["alpha"]),
            -sub["mean_test_rmse"],
            color=enet_colors[ratio],
            linewidth=2.6 if is_best else 1.4,
            alpha=1.0 if is_best else 0.75,
            label=f"l1_ratio={ratio:.1f}" + (" *" if is_best else ""),
        )

    best_e_rmse = -enet_df["mean_test_rmse"].max()
    axes[2].axvline(np.log10(best_alphas["Elastic Net"]), color="#111111", linestyle="--", linewidth=1.5)
    axes[2].scatter([np.log10(best_alphas["Elastic Net"])], [best_e_rmse], color="#111111", s=65, zorder=5)
    axes[2].annotate(
        f"alpha*={best_alphas['Elastic Net']:.4f}, l1={best_l1_ratio:.1f}\nCV RMSE={best_e_rmse:.3f}",
        xy=(np.log10(best_alphas["Elastic Net"]), best_e_rmse),
        xytext=(np.log10(best_alphas["Elastic Net"]) + 0.32, best_e_rmse + 0.80),
        fontsize=8.3,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#333333"},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eef9f1", "edgecolor": "#2e8b57"},
    )
    axes[2].set_title("C. Elastic Net 2D Grid Slices\n(Penalty Strength & L1/L2 Mix)", fontsize=11.2, fontweight="bold")
    axes[2].set_xlabel("log10(alpha)", fontsize=10)
    axes[2].legend(loc="upper left", fontsize=8.0)

    axes[0].set_ylim(3.3, 6.8)
    fig.suptitle(
        "Cross-Validation Error vs. Regularization Strength (5x5 Repeated CV on X_train)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tuned_coefs_and_sparsity(
    tuned_rows: list[dict],
    feature_names: list[str],
    out_path: Path,
) -> None:
    """Compare top standardized polynomial coefficients and feature-type sparsity."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    palette = {"Ridge": "#2c5f8a", "Lasso": "#d97724", "Elastic Net": "#2e8b57"}
    reg_models = ["Ridge", "Lasso", "Elastic Net"]
    coef_map = {
        r["model_name"]: np.array([r["coefs"][f] for f in feature_names])
        for r in tuned_rows
        if r["model_name"] in reg_models
    }

    # Rank features by mean absolute standardized weight across the three tuned models.
    mean_abs = np.mean([np.abs(coef_map[m]) for m in reg_models], axis=0)
    top_idx = np.argsort(mean_abs)[-15:]
    top_names = [feature_names[i] for i in top_idx]
    y_pos = np.arange(len(top_names))

    offsets = [-0.25, 0.0, 0.25]
    for m_name, offset in zip(reg_models, offsets):
        vals = coef_map[m_name][top_idx]
        axes[0].barh(y_pos + offset, vals, height=0.23, color=palette[m_name], alpha=0.9, label=m_name)

    axes[0].axvline(0, color="#333333", linewidth=1.0)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_names, fontsize=9.0, fontweight="bold")
    axes[0].set_xlabel("Standardized Polynomial Coefficient", fontsize=10)
    axes[0].set_title(
        "A. Top 15 Standardized Polynomial Terms\n(Ridge Shrinkage vs. Lasso & Elastic Net Sparsity)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].legend(loc="lower right", fontsize=9.0)

    # Panel B: Active feature counts broken down by polynomial term category.
    categories = ["Main Effects\n(12)", "Quadratic Terms\n(12)", "Interactions\n(66)"]
    cat_masks = {
        categories[0]: np.array([("^" not in f and " * " not in f) for f in feature_names]),
        categories[1]: np.array(["^2" in f for f in feature_names]),
        categories[2]: np.array([" * " in f for f in feature_names]),
    }
    x = np.arange(len(categories))
    bar_w = 0.24
    for m_idx, m_name in enumerate(reg_models):
        cvec = coef_map[m_name]
        counts = [int(np.sum(np.abs(cvec[cat_masks[cat]]) > 1e-8)) for cat in categories]
        bars = axes[1].bar(
            x + (m_idx - 1) * bar_w,
            counts,
            width=bar_w,
            color=palette[m_name],
            alpha=0.9,
            label=f"{m_name} ({int(np.sum(np.abs(cvec) > 1e-8))}/90)",
        )
        for bar, cnt in zip(bars, counts):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                cnt + 1.0,
                str(cnt),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("Active Non-Zero Features", fontsize=10)
    axes[1].set_ylim(0, 76)
    axes[1].set_title(
        "B. Surviving Terms by Feature Group\n(How L1 & Elastic Net Prune 90 Polynomial Features)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].legend(loc="upper left", fontsize=8.8)

    fig.suptitle(
        "Tuned Model Coefficients & Sparsity Breakdown (Tier C1 Polynomial Space)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run Section 6 hyperparameter tuning on X_train and export summary + 3 figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = get_train_test_split(drop_ethical_b=True, exclude_censored=False)
    assert X_train.shape == (379, 12), f"Expected (379, 12), got {X_train.shape}"

    cv = get_cv_splitter()
    poly_steps = make_poly_steps()
    feature_names = get_poly_feature_names(X_train)
    assert len(feature_names) == 90

    # Reference unregularized OLS in Tier C1 space.
    ols_pipe = build_linear_pipeline(LinearRegression(), scale=True, extra_steps=poly_steps)
    ols_cv = evaluate_cv(ols_pipe, X_train, y_train, cv=cv)
    ols_pipe.fit(X_train, y_train)
    ols_coefs = extract_coefficients(ols_pipe)
    ols_row = {
        "model_name": "OLS (Tier C1)",
        "best_params": {},
        **ols_cv,
        "n_total_features": 90,
        "n_nonzero_features": count_nonzero_coefs(ols_pipe),
        "coefs": {name: float(val) for name, val in zip(feature_names, ols_coefs)},
    }

    search_specs = {
        "Ridge": (Ridge(), {"model__alpha": RIDGE_ALPHAS}),
        "Lasso": (
            Lasso(max_iter=100000, tol=1e-3, random_state=RANDOM_STATE),
            {"model__alpha": LASSO_ALPHAS},
        ),
        "Elastic Net": (
            ElasticNet(max_iter=100000, tol=1e-3, random_state=RANDOM_STATE),
            {"model__alpha": ENET_ALPHAS, "model__l1_ratio": ENET_L1_RATIOS},
        ),
    }

    tuned_rows = [ols_row]
    grid_dfs: dict[str, pd.DataFrame] = {}
    best_alphas: dict[str, float] = {}
    best_l1_ratio = 0.5

    for name, (estimator, param_grid) in search_specs.items():
        pipe = build_linear_pipeline(estimator, scale=True, extra_steps=poly_steps)
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring=SCORING,
            refit="rmse",
            return_train_score=True,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        row, cv_df = _extract_grid_summary(grid, name, feature_names)
        tuned_rows.append(row)
        grid_dfs[name] = cv_df
        best_alphas[name] = float(row["best_params"]["alpha"])
        if name == "Elastic Net":
            best_l1_ratio = float(row["best_params"]["l1_ratio"])

    paths = compute_regularization_paths(X_train, y_train, best_l1_ratio=best_l1_ratio)

    # Identify top 10 surviving terms by Elastic Net and dropped terms for article commentary.
    enet_coefs = next(r["coefs"] for r in tuned_rows if r["model_name"] == "Elastic Net")
    lasso_coefs = next(r["coefs"] for r in tuned_rows if r["model_name"] == "Lasso")
    ridge_coefs = next(r["coefs"] for r in tuned_rows if r["model_name"] == "Ridge")

    top_terms = sorted(
        feature_names,
        key=lambda f: abs(enet_coefs[f]),
        reverse=True,
    )[:15]
    top_terms_table = [
        {
            "feature": f,
            "ridge_coef": ridge_coefs[f],
            "lasso_coef": lasso_coefs[f],
            "elastic_net_coef": enet_coefs[f],
        }
        for f in top_terms
    ]

    summary = {
        "n_train": int(len(X_train)),
        "feature_tier": "Tier C1 (Degree-2 PolynomialFeatures + StandardScaler)",
        "n_features": 90,
        "cv_scheme": "5x5 RepeatedKFold (25 folds)",
        "models": tuned_rows,
        "top_15_terms": top_terms_table,
    }

    out_json = OUTPUTS_DIR / "tuning_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_regularization_paths(
        paths=paths,
        feature_names=feature_names,
        best_alphas=best_alphas,
        best_l1_ratio=best_l1_ratio,
        out_path=FIGURES_DIR / "fig_6_1_regularization_paths.png",
    )
    plot_cv_error_curves(
        grid_dfs=grid_dfs,
        paths=paths,
        best_alphas=best_alphas,
        best_l1_ratio=best_l1_ratio,
        out_path=FIGURES_DIR / "fig_6_2_cv_error_vs_alpha.png",
    )
    plot_tuned_coefs_and_sparsity(
        tuned_rows=tuned_rows,
        feature_names=feature_names,
        out_path=FIGURES_DIR / "fig_6_3_tuned_coefs_and_sparsity.png",
    )

    for row in tuned_rows:
        print(
            f"{row['model_name']:14s} | params={row['best_params']} | "
            f"CV RMSE={row['cv_rmse_mean']:.3f} +/- {row['cv_rmse_std']:.3f} | "
            f"MAE={row['cv_mae_mean']:.3f} | R2={row['cv_r2_mean']:.3f} | "
            f"active={row['n_nonzero_features']}/90"
        )


if __name__ == "__main__":
    main()
