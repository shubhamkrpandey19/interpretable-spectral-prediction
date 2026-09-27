#!/usr/bin/env python3
"""Train 13 regression models with default hyperparameters (Fig S7, Table S2).

Uses the preprocessing in preprocess.py (zero-variance filter, stratified split, LassoCV).
Models are created without a random seed, as in the original runs, so scores vary slightly
between runs. The models used in the paper are in models/baseline/.

Run from the repository root:
    python ml/train_baseline_models.py        # -> work/baseline/
"""
import argparse
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from preprocess import ENCODED, ROOT, load_and_split

# Font used in the paper figures (falls back to Arial or DejaVu Sans if Helvetica is not installed)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]


def file_stem(name):
    """'SVM Regressor (RBF)' -> 'svm_regressor_rbf'"""
    return re.sub(r"[()]", "", name).replace(" ", "_").lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoded", default=ENCODED)
    parser.add_argument("--outdir", default=ROOT / "work/baseline")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    (outdir / "models").mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, _, _ = load_and_split(args.encoded)

    # Models (with default params)
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Lasso Regression": Lasso(max_iter=5000),
        "Random Forest": RandomForestRegressor(),
        "SVM Regressor (RBF)": SVR(kernel='rbf'),
        "KNN Regressor": KNeighborsRegressor(),
        "Decision Tree": DecisionTreeRegressor(),
        "Gradient Boosting": GradientBoostingRegressor(),
        "AdaBoost": AdaBoostRegressor(),
        "XGBoost": XGBRegressor(),
        "Extra Trees": ExtraTreesRegressor(),
        "CatBoost": CatBoostRegressor(verbose=0, allow_writing_files=False),
        "MLP Regressor": MLPRegressor(max_iter=500),
    }

    # Train models, save results and predictions
    results = {}
    train_preds = {}
    test_preds = {}

    for name, model in models.items():
        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)

        results[name] = {
            "train_r2": r2_score(y_train, y_pred_train),
            "train_mae": mean_absolute_error(y_train, y_pred_train),
            "test_r2": r2_score(y_test, y_pred_test),
            "test_mae": mean_absolute_error(y_test, y_pred_test),
        }
        train_preds[name] = y_pred_train
        test_preds[name] = y_pred_test

        joblib.dump({"model": model, "features": list(X_train.columns), "stage": "baseline"},
                    outdir / "models" / f"{file_stem(name)}_default.pkl")
        print(f"{name:22s} test R²={results[name]['test_r2']:.3f}  MAE={results[name]['test_mae']:.2f} nm")

    pd.DataFrame(results).T.rename_axis("model").to_csv(outdir / "baseline_model_results.csv")

    # Plot
    cols = 5
    rows = 3

    plt.figure(figsize=(9, 7), dpi=600)

    lims = [450, 650]
    fit_x = np.linspace(lims[0], lims[1], 200)

    for idx, name in enumerate(models.keys(), 1):

        ax = plt.subplot(rows, cols, idx)

        y_pred_train = train_preds[name]
        y_pred_test = test_preds[name]

        ax.scatter(
            y_train, y_pred_train,
            s=18, alpha=0.7, linewidth=0.4,
            color="#0072B2", edgecolor="k"
        )

        ax.scatter(
            y_test, y_pred_test,
            s=18, alpha=0.9, linewidth=0.4,
            color="#E69F00", edgecolor="k"
        )

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")

        ax.plot(lims, lims, color="gray", lw=0.8)
        m_t, b_t = np.polyfit(y_train, y_pred_train, 1)
        ax.plot(fit_x, m_t * fit_x + b_t, "g--", lw=0.8)
        m_s, b_s = np.polyfit(y_test, y_pred_test, 1)
        ax.plot(fit_x, m_s * fit_x + b_s, "r--", lw=0.8)

        ax.set_title(name, fontsize=10, pad=20)

        r = results[name]
        ax.text(
            0.5, 1.01,
            f"Train R²={r['train_r2']:.2f}, MAE={r['train_mae']:.1f} nm" "\n"
            f"Test R²={r['test_r2']:.2f}, MAE={r['test_mae']:.1f} nm",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8
        )

        ax.set_xlabel("Exp. λ$_{max}$ (nm)", fontsize=8)
        ax.set_ylabel("Pred. λ$_{max}$ (nm)", fontsize=8)

    # Add legend outside plot
    legend_elements = [
        plt.Line2D([], [], marker='o', linestyle='', color="#0072B2",
                   markeredgecolor='k', label='Train'),
        plt.Line2D([], [], marker='o', linestyle='', color="#E69F00",
                   markeredgecolor='k', label='Test'),
        plt.Line2D([], [], color='gray', lw=1, label='1:1 line'),
        plt.Line2D([], [], color='green', lw=1, linestyle='--', label='Train fit'),
        plt.Line2D([], [], color='red', lw=1, linestyle='--', label='Test fit'),
    ]

    plt.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=1,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(1.5, 0.05)
    )

    plt.subplots_adjust(
        left=0.06,
        right=0.98,
        top=0.95,
        bottom=0.12,
        wspace=0.35,
        hspace=0.45
    )

    plt.savefig(outdir / "baseline_model_comparison.png", dpi=600)
    plt.close()
    print(f"Wrote models, results and plot to {outdir}")


if __name__ == "__main__":
    main()
