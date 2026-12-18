"""Section 5 feature engineering and preprocessing ablation strictly on X_train.

Evaluates progressive preprocessing tiers (linear baseline, Yeo-Johnson feature
skewness mitigation, log1p target transform, and degree-2 polynomial expansion)
across OLS, RidgeCV, LassoCV, and ElasticNetCV inside 5x5 repeated CV.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer

from src.data import PROJECT_ROOT
from src.pipeline import (
    RANDOM_STATE,
    build_linear_pipeline,
    count_nonzero_coefs,
    evaluate_cv,
    get_cv_splitter,
    get_train_test_split,
)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = PROJECT_ROOT / "figures"

CONTINUOUS_COLS = [
    "CRIM",
    "ZN",
    "INDUS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "LSTAT",
]
BINARY_COLS = ["CHAS"]


def make_yeo_johnson_transformer() -> ColumnTransformer:
    """Apply Yeo-Johnson PowerTransformer to continuous predictors while keeping CHAS raw."""
    return ColumnTransformer(
        transformers=[
            ("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=False), CONTINUOUS_COLS),
            ("binary", "passthrough", BINARY_COLS),
        ],
        verbose_feature_names_out=False,
    )


def make_tier_specs() -> list[dict]:
    """Define progressive preprocessing tiers grounded in Section 2 EDA findings."""
    return [
        {
            "tier_id": "A",
            "label": "Tier A: Linear Baseline",
            "short_label": "A: Linear",
            "extra_steps": lambda: [],
            "log_target": False,
        },
        {
            "tier_id": "B1",
            "label": "Tier B1: Yeo-Johnson X",
            "short_label": "B1: YJ(X)",
            "extra_steps": lambda: [("skew", make_yeo_johnson_transformer())],
            "log_target": False,
        },
        {
            "tier_id": "B2",
            "label": "Tier B2: Log Target (log1p y)",
            "short_label": "B2: Log(y)",
            "extra_steps": lambda: [],
            "log_target": True,
        },
        {
            "tier_id": "B3",
            "label": "Tier B3: Yeo-Johnson X + Log Target",
            "short_label": "B3: YJ(X)+Log(y)",
            "extra_steps": lambda: [("skew", make_yeo_johnson_transformer())],
            "log_target": True,
        },
        {
            "tier_id": "C1",
            "label": "Tier C1: Degree-2 Poly (Raw X)",
            "short_label": "C1: Poly2",
            "extra_steps": lambda: [("poly", PolynomialFeatures(degree=2, include_bias=False))],
            "log_target": False,
        },
        {
            "tier_id": "C2",
            "label": "Tier C2: Yeo-Johnson X + Degree-2 Poly",
            "short_label": "C2: YJ(X)+Poly2",
            "extra_steps": lambda: [
                ("skew", make_yeo_johnson_transformer()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ],
            "log_target": False,
        },
        {
            "tier_id": "C3",
            "label": "Tier C3: Yeo-Johnson X + Poly2 + Log Target",
            "short_label": "C3: YJ+Poly2+Log(y)",
            "extra_steps": lambda: [
                ("skew", make_yeo_johnson_transformer()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ],
            "log_target": True,
        },
    ]


def make_model_factories() -> dict[str, callable]:
    """Return model constructors using inner CV so each family is fairly regularized per tier."""
    return {
        "OLS": lambda: LinearRegression(),
        "Ridge": lambda: RidgeCV(alphas=np.logspace(-3, 4, 60)),
        "Lasso": lambda: LassoCV(
            alphas=60, cv=5, max_iter=100000, tol=1e-3, random_state=RANDOM_STATE
        ),
        "Elastic Net": lambda: ElasticNetCV(
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95],
            alphas=40,
            cv=5,
            max_iter=100000,
            tol=1e-3,
            random_state=RANDOM_STATE,
        ),
    }


def _count_total_features(fitted_estimator) -> int:
    """Return total transformed feature count entering the linear model."""
    est = fitted_estimator.regressor_ if hasattr(fitted_estimator, "regressor_") else fitted_estimator
    model_step = est.named_steps["model"]
    return int(np.asarray(model_step.coef_).ravel().size)


def plot_ablation_results(df_res: pd.DataFrame, out_path: Path) -> None:
    """Plot CV RMSE across preprocessing tiers and Train-vs-CV overfitting gaps."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    tier_order = df_res["short_label"].drop_duplicates().tolist()
    model_order = ["OLS", "Ridge", "Lasso", "Elastic Net"]
    palette = {
        "OLS": "#7f8c8d",
        "Ridge": "#2c5f8a",
        "Lasso": "#d97724",
        "Elastic Net": "#2e8b57",
    }

    # Panel A: Grouped bar chart of 5x5 CV RMSE (mean +/- SD) across all tiers.
    x = np.arange(len(tier_order))
    bar_w = 0.19
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(model_order))

    for m_idx, model_name in enumerate(model_order):
        sub = df_res[df_res["model_name"] == model_name].set_index("short_label").loc[tier_order]
        axes[0].bar(
            x + offsets[m_idx],
            sub["cv_rmse_mean"],
            width=bar_w,
            yerr=sub["cv_rmse_std"],
            capsize=2.5,
            color=palette[model_name],
            alpha=0.9,
            label=model_name,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )

    best_row = df_res.loc[df_res["cv_rmse_mean"].idxmin()]
    best_x = tier_order.index(best_row["short_label"]) + offsets[model_order.index(best_row["model_name"])]
    axes[0].annotate(
        f"Best: {best_row['model_name']} ({best_row['short_label']})\nCV RMSE = {best_row['cv_rmse_mean']:.2f} +/- {best_row['cv_rmse_std']:.2f}",
        xy=(best_x, best_row["cv_rmse_mean"] + best_row["cv_rmse_std"] + 0.08),
        xytext=(best_x - 0.55, 5.75),
        fontsize=8.5,
        fontweight="bold",
        color="#1a3d5c",
        arrowprops={"arrowstyle": "->", "color": "#1a3d5c", "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eef5fb", "edgecolor": "#2c5f8a"},
    )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tier_order, rotation=22, ha="right", fontsize=9.0, fontweight="bold")
    axes[0].set_ylabel("5x5 Repeated CV RMSE ($1,000s)", fontsize=10)
    axes[0].set_ylim(0, max(7.2, df_res["cv_rmse_mean"].max() + 1.1))
    axes[0].set_title(
        "A. Cross-Validation RMSE Across Preprocessing Tiers\n(Mean +/- 1 SD on X_train, n = 379)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].legend(loc="upper left", ncol=2, fontsize=8.8)

    # Panel B: Train vs. CV RMSE dumbbell plot comparing Linear vs. Poly-2 regimes.
    focus_tiers = ["A: Linear", "C1: Poly2", "C2: YJ(X)+Poly2"]
    sub_b = df_res[df_res["short_label"].isin(focus_tiers)].copy()
    sub_b["row_label"] = sub_b["short_label"] + " | " + sub_b["model_name"]
    sub_b = sub_b.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(sub_b))

    for idx, row in sub_b.iterrows():
        color = palette[row["model_name"]]
        axes[1].plot(
            [row["train_rmse_mean"], row["cv_rmse_mean"]],
            [idx, idx],
            color=color,
            linewidth=2.3,
            alpha=0.85,
        )
        axes[1].scatter(row["train_rmse_mean"], idx, color="white", edgecolor=color, s=55, zorder=3, linewidth=2.0)
        axes[1].scatter(row["cv_rmse_mean"], idx, color=color, s=60, zorder=4)
        gap = row["cv_rmse_mean"] - row["train_rmse_mean"]
        axes[1].text(
            row["cv_rmse_mean"] + 0.08,
            idx,
            f"CV {row['cv_rmse_mean']:.2f} (gap +{gap:.2f})",
            va="center",
            ha="left",
            fontsize=8.0,
        )

    # Legend proxies for hollow Train vs. solid CV markers.
    axes[1].scatter([], [], color="white", edgecolor="#333333", s=55, linewidth=1.8, label="Train RMSE")
    axes[1].scatter([], [], color="#333333", s=60, label="CV RMSE")
    axes[1].axhline(3.5, color="#bbbbbb", linestyle="--", linewidth=0.9)
    axes[1].axhline(7.5, color="#bbbbbb", linestyle="--", linewidth=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sub_b["row_label"], fontsize=8.5, fontweight="bold")
    axes[1].set_xlabel("RMSE ($1,000s)", fontsize=10)
    axes[1].set_xlim(1.8, sub_b["cv_rmse_mean"].max() + 1.55)
    axes[1].set_title(
        "B. Train vs. CV Overfitting Gap\n(Linear 12-Feature vs. Degree-2 Polynomial 90-Feature Regime)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].legend(loc="lower right", fontsize=8.8)

    fig.suptitle(
        "Feature Engineering & Preprocessing Ablation: Skewness, Log Target, and Polynomial Expansion",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run Section 5 CV ablation strictly on X_train and export JSON + figure."""
    sns.set_theme(style="whitegrid", context="notebook")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = get_train_test_split(drop_ethical_b=True, exclude_censored=False)
    assert X_train.shape == (379, 12), f"Expected (379, 12), got {X_train.shape}"

    cv = get_cv_splitter()
    tiers = make_tier_specs()
    model_factories = make_model_factories()

    rows = []
    for tier in tiers:
        for model_name, factory in model_factories.items():
            pipe = build_linear_pipeline(
                estimator=factory(),
                scale=True,
                extra_steps=tier["extra_steps"](),
                log_target=tier["log_target"],
            )
            cv_metrics = evaluate_cv(pipe, X_train, y_train, cv=cv)
            pipe.fit(X_train, y_train)
            n_total = _count_total_features(pipe)
            n_nonzero = count_nonzero_coefs(pipe)

            rows.append(
                {
                    "tier_id": tier["tier_id"],
                    "tier_label": tier["label"],
                    "short_label": tier["short_label"],
                    "log_target": tier["log_target"],
                    "model_name": model_name,
                    "n_total_features": n_total,
                    "n_nonzero_features": n_nonzero,
                    "overfit_gap_rmse": float(cv_metrics["cv_rmse_mean"] - cv_metrics["train_rmse_mean"]),
                    **cv_metrics,
                }
            )

    df_res = pd.DataFrame(rows)
    best_overall = df_res.loc[df_res["cv_rmse_mean"].idxmin()].to_dict()
    best_by_model = {
        m: df_res[df_res["model_name"] == m].sort_values("cv_rmse_mean").iloc[0].to_dict()
        for m in model_factories
    }

    summary = {
        "n_train": int(len(X_train)),
        "cv_scheme": "5x5 RepeatedKFold (25 folds)",
        "ablation_results": rows,
        "best_overall": best_overall,
        "best_by_model": best_by_model,
    }

    out_json = OUTPUTS_DIR / "ablation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_fig = FIGURES_DIR / "fig_5_1_ablation_comparison.png"
    plot_ablation_results(df_res, out_fig)

    print(
        f"Ablation complete. Best overall: {best_overall['tier_label']} | {best_overall['model_name']} "
        f"(CV RMSE = {best_overall['cv_rmse_mean']:.3f} +/- {best_overall['cv_rmse_std']:.3f}, "
        f"R2 = {best_overall['cv_r2_mean']:.3f})"
    )


if __name__ == "__main__":
    main()
