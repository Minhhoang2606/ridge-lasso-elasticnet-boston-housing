"""Section 7 single-shot hold-out evaluation, residual diagnostics, and censoring analysis.

Loads tuned hyperparameters selected strictly on X_train in Section 6, evaluates
all candidate models once on the locked 127-row hold-out test set, inspects
residual diagnostics and worst test misses, and runs the MEDV < 50.0 sensitivity track.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

from src.data import PROJECT_ROOT
from src.pipeline import (
    RANDOM_STATE,
    build_linear_pipeline,
    evaluate_cv,
    evaluate_holdout,
    get_cv_splitter,
    get_train_test_split,
)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"


def load_tuned_params() -> dict[str, dict]:
    """Read optimal Tier C1 hyperparameters discovered strictly on X_train in Section 6."""
    tuning_path = OUTPUTS_DIR / "tuning_summary.json"
    tuning_data = json.loads(tuning_path.read_text(encoding="utf-8"))
    return {m["model_name"]: m for m in tuning_data["models"]}


def make_final_model_specs(tuned_by_name: dict[str, dict]) -> list[dict]:
    """Define the five final pipelines evaluated once on the hold-out test set."""
    ridge_alpha = tuned_by_name["Ridge"]["best_params"]["alpha"]
    lasso_alpha = tuned_by_name["Lasso"]["best_params"]["alpha"]
    enet_alpha = tuned_by_name["Elastic Net"]["best_params"]["alpha"]
    enet_l1 = tuned_by_name["Elastic Net"]["best_params"]["l1_ratio"]

    poly_steps = lambda: [("poly", PolynomialFeatures(degree=2, include_bias=False))]

    return [
        {
            "model_name": "OLS Linear (Tier A)",
            "tier": "Tier A (12)",
            "cv_source": None,
            "extra_steps": [],
            "estimator": lambda: LinearRegression(),
        },
        {
            "model_name": "OLS Poly-2 (Tier C1)",
            "tier": "Tier C1 (90)",
            "cv_source": "OLS (Tier C1)",
            "extra_steps": poly_steps(),
            "estimator": lambda: LinearRegression(),
        },
        {
            "model_name": f"Ridge (alpha={ridge_alpha:.4f})",
            "tier": "Tier C1 (90)",
            "cv_source": "Ridge",
            "extra_steps": poly_steps(),
            "estimator": lambda: Ridge(alpha=ridge_alpha),
        },
        {
            "model_name": f"Lasso (alpha={lasso_alpha:.4f})",
            "tier": "Tier C1 (90)",
            "cv_source": "Lasso",
            "extra_steps": poly_steps(),
            "estimator": lambda: Lasso(
                alpha=lasso_alpha, max_iter=100000, tol=1e-3, random_state=RANDOM_STATE
            ),
        },
        {
            "model_name": f"Elastic Net (alpha={enet_alpha:.4f}, l1={enet_l1:.1f})",
            "tier": "Tier C1 (90)",
            "cv_source": "Elastic Net",
            "extra_steps": poly_steps(),
            "estimator": lambda: ElasticNet(
                alpha=enet_alpha,
                l1_ratio=enet_l1,
                max_iter=100000,
                tol=1e-3,
                random_state=RANDOM_STATE,
            ),
        },
    ]


def plot_residual_diagnostics(
    y_test: pd.Series,
    preds_by_model: dict[str, np.ndarray],
    best_model_label: str,
    ols_linear_label: str,
    out_path: Path,
) -> None:
    """Plot Predicted vs. Actual, Residuals vs. Fitted, Residual Histogram, and Q-Q."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.5))
    y_true = y_test.to_numpy()
    y_pred_best = preds_by_model[best_model_label]
    y_pred_ols = preds_by_model[ols_linear_label]
    res_best = y_true - y_pred_best
    res_ols = y_true - y_pred_ols
    censored_mask = y_true == 50.0

    # Panel A: Predicted vs. Actual on X_test (n=127).
    ax = axes[0, 0]
    ax.scatter(
        y_true[~censored_mask],
        y_pred_ols[~censored_mask],
        color="#95a5a6",
        alpha=0.45,
        s=32,
        label="OLS Linear (Tier A)",
    )
    ax.scatter(
        y_true[~censored_mask],
        y_pred_best[~censored_mask],
        color="#2e8b57",
        alpha=0.82,
        s=44,
        edgecolor="white",
        linewidth=0.5,
        label=f"{best_model_label} (uncensored)",
    )
    ax.scatter(
        y_true[censored_mask],
        y_pred_best[censored_mask],
        color="#c0392b",
        marker="D",
        s=65,
        edgecolor="black",
        linewidth=0.8,
        zorder=5,
        label="Censored MEDV = 50.0 (n=3)",
    )
    lims = [3, 53]
    ax.plot(lims, lims, "k--", linewidth=1.3, label="Ideal y = x")
    ax.axhline(50.0, color="#c0392b", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Test MEDV ($1,000s)", fontsize=10)
    ax.set_ylabel("Predicted MEDV ($1,000s)", fontsize=10)
    ax.set_title("A. Hold-Out Predicted vs. Actual (n = 127)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3)

    # Panel B: Residuals vs. Fitted Values for the best CV-selected model.
    ax = axes[0, 1]
    ax.scatter(
        y_pred_best[~censored_mask],
        res_best[~censored_mask],
        color="#2e8b57",
        alpha=0.8,
        s=42,
        edgecolor="white",
        linewidth=0.5,
        label="Uncensored tracts",
    )
    ax.scatter(
        y_pred_best[censored_mask],
        res_best[censored_mask],
        color="#c0392b",
        marker="D",
        s=65,
        edgecolor="black",
        linewidth=0.8,
        zorder=5,
        label="Censored MEDV = 50.0",
    )
    ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.3)
    sd_res = float(np.std(res_best, ddof=1))
    ax.axhline(2 * sd_res, color="#888888", linestyle=":", linewidth=1.0, label="+/- 2 SD band")
    ax.axhline(-2 * sd_res, color="#888888", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Fitted Test MEDV ($1,000s)", fontsize=10)
    ax.set_ylabel("Residual (Actual - Predicted, $1,000s)", fontsize=10)
    ax.set_title(f"B. Residuals vs. Fitted ({best_model_label})", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Residual Distribution comparing Linear OLS vs. Tuned Elastic Net.
    ax = axes[1, 0]
    bins = np.linspace(-13, 18, 22)
    sns.histplot(
        res_ols,
        bins=bins,
        kde=True,
        color="#7f8c8d",
        alpha=0.35,
        label=f"OLS Linear (SD={np.std(res_ols, ddof=1):.2f})",
        ax=ax,
    )
    sns.histplot(
        res_best,
        bins=bins,
        kde=True,
        color="#2e8b57",
        alpha=0.48,
        label=f"Elastic Net Poly-2 (SD={sd_res:.2f})",
        ax=ax,
    )
    ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Test Residual ($1,000s)", fontsize=10)
    ax.set_ylabel("Test Observation Count", fontsize=10)
    ax.set_title("C. Hold-Out Residual Distribution Comparison", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel D: Normal Q-Q Plot of hold-out residuals for the tuned Elastic Net.
    ax = axes[1, 1]
    (osm, osr), (slope, intercept, r_val) = stats.probplot(res_best, dist="norm")
    ax.scatter(osm, osr, color="#2c5f8a", alpha=0.8, s=36, label="Test residuals")
    x_line = np.array([osm.min(), osm.max()])
    ax.plot(x_line, slope * x_line + intercept, color="#c0392b", linewidth=1.6, label=f"Normal line (R={r_val:.3f})")
    ax.set_xlabel("Theoretical Normal Quantiles", fontsize=10)
    ax.set_ylabel("Ordered Test Residuals ($1,000s)", fontsize=10)
    ax.set_title("D. Normal Q-Q Plot of Hold-Out Residuals", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Hold-Out Test Diagnostics: Tuned Elastic Net (Tier C1) vs. OLS Linear Baseline",
        fontsize=14.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_error_and_censoring_analysis(
    worst_errors_df: pd.DataFrame,
    track_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot top-10 worst test errors and censoring sensitivity comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Top 10 absolute residuals on X_test, flagging MEDV = 50.0 tracts.
    df_top = worst_errors_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_top))
    colors = ["#c0392b" if c else "#2c5f8a" for c in df_top["is_censored"]]
    axes[0].barh(y_pos, df_top["abs_error"], color=colors, alpha=0.88)
    for idx, row in df_top.iterrows():
        tag = " [MEDV=50]" if row["is_censored"] else ""
        axes[0].text(
            row["abs_error"] + 0.15,
            idx,
            f"y={row['y_true']:.1f}, yhat={row['y_pred']:.1f} ({row['residual']:+.1f}){tag}",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if row["is_censored"] else "normal",
        )
    legend_handles = [
        Patch(facecolor="#c0392b", alpha=0.88, label="Censored (MEDV = 50.0)"),
        Patch(facecolor="#2c5f8a", alpha=0.88, label="Uncensored (MEDV < 50.0)"),
    ]
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"Row #{int(idx)}" for idx in df_top["test_index"]], fontsize=9.0, fontweight="bold")
    axes[0].set_xlabel("Absolute Hold-Out Error |y - yhat| ($1,000s)", fontsize=10)
    axes[0].set_xlim(0, df_top["abs_error"].max() + 10.5)
    axes[0].set_title(
        "A. Top 10 Largest Hold-Out Errors (Tuned Elastic Net)\n(Censored & High-Value Tracts Drive Upper-Tail Misses)",
        fontsize=11.2,
        fontweight="bold",
    )
    axes[0].legend(handles=legend_handles, loc="lower right", fontsize=8.8)

    # Panel B: Test RMSE across All Test vs. Uncensored Test vs. Uncensored Re-Fit.
    models_order = track_df["short_name"].drop_duplicates().tolist()
    tracks = [
        ("all_test_rmse", "All Test Rows (n=127)", "#7f8c8d"),
        ("uncensored_subset_rmse", "Uncensored Eval Only (n=124)", "#2c5f8a"),
        ("uncensored_refit_rmse", "Uncensored Re-Fit (MEDV < 50)", "#2e8b57"),
    ]
    x = np.arange(len(models_order))
    bar_w = 0.25
    for t_idx, (col, label, color) in enumerate(tracks):
        vals = track_df.set_index("short_name").loc[models_order, col].to_numpy()
        bars = axes[1].bar(x + (t_idx - 1) * bar_w, vals, width=bar_w, color=color, alpha=0.9, label=label)
        for bar, v in zip(bars, vals):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.06,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models_order, rotation=16, ha="right", fontsize=9.0, fontweight="bold")
    axes[1].set_ylabel("Hold-Out Test RMSE ($1,000s)", fontsize=10)
    axes[1].set_ylim(0, track_df[["all_test_rmse", "uncensored_subset_rmse", "uncensored_refit_rmse"]].to_numpy().max() + 1.0)
    axes[1].set_title(
        "B. Right-Censoring Sensitivity Analysis\n(Impact of the MEDV = 50.0 Ceiling on Test RMSE)",
        fontsize=11.2,
        fontweight="bold",
    )
    axes[1].legend(loc="upper right", fontsize=8.4)

    fig.suptitle(
        "Hold-Out Error Analysis & Right-Censoring Sensitivity Track (MEDV = 50.0)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run final hold-out evaluation, residual diagnostics, and sensitivity re-fit."""
    sns.set_theme(style="whitegrid", context="notebook")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = get_train_test_split(drop_ethical_b=True, exclude_censored=False)
    assert (len(X_train), len(X_test)) == (379, 127)

    X_train_unc, X_test_unc, y_train_unc, y_test_unc = get_train_test_split(
        drop_ethical_b=True, exclude_censored=True
    )

    cv = get_cv_splitter()
    tuned_by_name = load_tuned_params()
    specs = make_final_model_specs(tuned_by_name)

    short_labels = {
        specs[0]["model_name"]: "OLS Linear",
        specs[1]["model_name"]: "OLS Poly-2",
        specs[2]["model_name"]: "Tuned Ridge",
        specs[3]["model_name"]: "Tuned Lasso",
        specs[4]["model_name"]: "Tuned Elastic Net",
    }

    final_rows = []
    track_rows = []
    preds_by_model = {}
    uncensored_mask = (y_test < 50.0).to_numpy()

    for spec in specs:
        name = spec["model_name"]
        pipe = build_linear_pipeline(
            spec["estimator"](), scale=True, extra_steps=spec["extra_steps"]
        )
        # Use stored Section 6 CV metrics for Tier C1 models, and compute CV for OLS Linear.
        if spec["cv_source"] is None:
            cv_metrics = evaluate_cv(pipe, X_train, y_train, cv=cv)
        else:
            src_m = tuned_by_name[spec["cv_source"]]
            cv_metrics = {
                "cv_rmse_mean": src_m["cv_rmse_mean"],
                "cv_rmse_std": src_m["cv_rmse_std"],
                "cv_mae_mean": src_m["cv_mae_mean"],
                "cv_r2_mean": src_m["cv_r2_mean"],
            }

        pipe.fit(X_train, y_train)
        holdout = evaluate_holdout(pipe, X_train, y_train, X_test, y_test)
        y_pred = pipe.predict(X_test)
        preds_by_model[name] = y_pred

        # Evaluate primary fit separately on uncensored vs. censored test subsets.
        unc_rmse = float(root_mean_squared_error(y_test[uncensored_mask], y_pred[uncensored_mask]))
        unc_mae = float(mean_absolute_error(y_test[uncensored_mask], y_pred[uncensored_mask]))
        unc_r2 = float(r2_score(y_test[uncensored_mask], y_pred[uncensored_mask]))
        cen_rmse = float(root_mean_squared_error(y_test[~uncensored_mask], y_pred[~uncensored_mask]))
        cen_mae = float(mean_absolute_error(y_test[~uncensored_mask], y_pred[~uncensored_mask]))

        # Sensitivity track: refit on uncensored train rows (MEDV < 50.0) and test on uncensored test rows.
        pipe_unc = build_linear_pipeline(
            spec["estimator"](), scale=True, extra_steps=spec["extra_steps"]
        )
        pipe_unc.fit(X_train_unc, y_train_unc)
        holdout_unc_refit = evaluate_holdout(
            pipe_unc, X_train_unc, y_train_unc, X_test_unc, y_test_unc
        )

        final_rows.append(
            {
                "model_name": name,
                "short_name": short_labels[name],
                "tier": spec["tier"],
                "cv_rmse_mean": float(cv_metrics["cv_rmse_mean"]),
                "cv_rmse_std": float(cv_metrics["cv_rmse_std"]),
                "cv_mae_mean": float(cv_metrics["cv_mae_mean"]),
                "cv_r2_mean": float(cv_metrics["cv_r2_mean"]),
                **holdout,
            }
        )
        track_rows.append(
            {
                "model_name": name,
                "short_name": short_labels[name],
                "all_test_rmse": holdout["test_rmse"],
                "all_test_mae": holdout["test_mae"],
                "all_test_r2": holdout["test_r2"],
                "uncensored_subset_rmse": unc_rmse,
                "uncensored_subset_mae": unc_mae,
                "uncensored_subset_r2": unc_r2,
                "censored_subset_rmse": cen_rmse,
                "censored_subset_mae": cen_mae,
                "uncensored_refit_rmse": holdout_unc_refit["test_rmse"],
                "uncensored_refit_mae": holdout_unc_refit["test_mae"],
                "uncensored_refit_r2": holdout_unc_refit["test_r2"],
            }
        )

    # Error analysis on the CV-winning model (Tuned Elastic Net).
    best_model_name = specs[4]["model_name"]
    ols_linear_name = specs[0]["model_name"]
    y_pred_best = preds_by_model[best_model_name]
    err_df = X_test.copy()
    err_df["test_index"] = X_test.index
    err_df["y_true"] = y_test.to_numpy()
    err_df["y_pred"] = y_pred_best
    err_df["residual"] = err_df["y_true"] - err_df["y_pred"]
    err_df["abs_error"] = np.abs(err_df["residual"])
    err_df["is_censored"] = err_df["y_true"] == 50.0
    worst_10 = err_df.sort_values("abs_error", ascending=False).head(10).reset_index(drop=True)

    summary = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_test_censored": int((~uncensored_mask).sum()),
        "n_test_uncensored": int(uncensored_mask.sum()),
        "sensitivity_n_train_uncensored": int(len(X_train_unc)),
        "sensitivity_n_test_uncensored": int(len(X_test_unc)),
        "final_benchmark": final_rows,
        "censoring_sensitivity": track_rows,
        "worst_10_test_errors": worst_10[
            ["test_index", "CRIM", "RM", "LSTAT", "RAD", "TAX", "y_true", "y_pred", "residual", "abs_error", "is_censored"]
        ].to_dict(orient="records"),
    }

    out_json = OUTPUTS_DIR / "evaluation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_residual_diagnostics(
        y_test=y_test,
        preds_by_model=preds_by_model,
        best_model_label=best_model_name,
        ols_linear_label=ols_linear_name,
        out_path=FIGURES_DIR / "fig_7_1_residual_diagnostics.png",
    )
    plot_error_and_censoring_analysis(
        worst_errors_df=worst_10,
        track_df=pd.DataFrame(track_rows),
        out_path=FIGURES_DIR / "fig_7_2_error_censoring_analysis.png",
    )

    for row in final_rows:
        print(
            f"{row['short_name']:18s} | Train={row['train_rmse']:.3f} | "
            f"CV={row['cv_rmse_mean']:.3f}+/-{row['cv_rmse_std']:.3f} | "
            f"Test RMSE={row['test_rmse']:.3f} | MAE={row['test_mae']:.3f} | "
            f"R2={row['test_r2']:.3f} | active={row['n_nonzero_features']}"
        )


if __name__ == "__main__":
    main()
