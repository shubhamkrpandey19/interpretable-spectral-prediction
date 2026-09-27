#!/usr/bin/env python3
"""Grid-search hyperparameters for six models, evaluate on the test set, and run SHAP.

Steps:
  1. preprocessing from preprocess.py (zero-variance filter, stratified split, LassoCV)
  2. grid search with k-fold cross-validation on the training set (lowest mean MAE wins)
     (Table S3, Fig S8)
  3. evaluation of the tuned models on the held-out test set (Fig S9)
  4. SHAP (TreeExplainer) for XGBoost on the training and test sets (Fig 4)

Models are created without a random seed, as in the original runs. The models used in the
paper are in models/selected_six/.

Run from the repository root:
    python ml/tune_hyperparameters.py                 # full grid search, 5-fold CV -> work/tuning/
    python ml/tune_hyperparameters.py --cv 10         # 10-fold CV
    python ml/tune_hyperparameters.py --only "Ridge Regression" "KNN Regressor"
    python ml/tune_hyperparameters.py --evaluate-only models/selected_six   # skip the search
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from preprocess import ENCODED, ROOT, load_and_split

# Font used in the paper figures (falls back to Arial or DejaVu Sans if Helvetica is not installed)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]

# Six models for hyperparameter tuning
MODELS = {
    "Ridge Regression": Ridge(),
    "Random Forest": RandomForestRegressor(),
    "XGBoost": XGBRegressor(),
    "CatBoost": CatBoostRegressor(verbose=0, allow_writing_files=False),
    "KNN Regressor": KNeighborsRegressor(),
    "MLP Regressor": MLPRegressor(),
}

PARAM_GRIDS = {
    # Ridge Regression
    "Ridge Regression": {
        "alpha": [0.01, 0.1, 1, 10, 100],  # regularization strength
    },
    # Random Forest
    "Random Forest": {
        "n_estimators": [100, 300, 500],         # number of trees
        "max_depth": [None, 10, 20, 30],         # tree depth
        "min_samples_split": [2, 5, 10],         # min split nodes
        "min_samples_leaf": [1, 2, 4],           # min samples in leaf
        "max_features": ["sqrt", "log2", None],  # number of features at split
    },
    # XGBoost
    "XGBoost": {
        "n_estimators": [200, 500, 1000],        # boosting rounds
        "max_depth": [3, 5, 7, 10],              # tree depth
        "learning_rate": [0.01, 0.05, 0.1, 0.2], # shrinkage
        "subsample": [0.7, 0.8, 1.0],            # row sampling
        "colsample_bytree": [0.7, 0.8, 1.0],     # feature sampling
        "reg_alpha": [0, 0.1, 1],                # L1 regularization
        "reg_lambda": [1, 5, 10],                # L2 regularization
    },
    # CatBoost
    "CatBoost": {
        "iterations": [500, 1000],               # boosting rounds
        "depth": [4, 6, 8, 10],                  # tree depth
        "learning_rate": [0.01, 0.05, 0.1],      # shrinkage
        "l2_leaf_reg": [1, 3, 5, 7, 9],          # L2 regularization
    },
    # KNN
    "KNN Regressor": {
        "n_neighbors": [3, 5, 10, 15, 25],       # neighbors
        "weights": ["uniform", "distance"],      # uniform vs distance weighting
        "metric": ["euclidean", "manhattan"],    # distance metric
    },
    # MLP
    "MLP Regressor": {
        "hidden_layer_sizes": [(100,), (100, 100), (50, 100, 50)],
        "activation": ["relu", "tanh"],
        "solver": ["adam", "lbfgs"],
        "alpha": [0.0001, 0.001, 0.01],
        "learning_rate": ["constant", "adaptive"],        # only for adam/sgd
        "learning_rate_init": [0.001, 0.0005, 0.0001],    # step size
        "max_iter": [500, 1000],
    },
}


def file_stem(name):
    """'Random Forest' -> 'random_forest'"""
    return name.replace(" ", "_").lower()


def grid_search(names, X_train, y_train, cv, outdir):
    """Grid search with k-fold CV; save best models, best parameters and per-fold scores."""
    warnings.filterwarnings("ignore")

    best_models = {}
    best_results = {}
    cv_scores_all = {}

    for name in names:
        print(f"Running GridSearch for {name}...")

        grid = GridSearchCV(
            estimator=MODELS[name],
            param_grid=PARAM_GRIDS[name],
            cv=cv,
            scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
            refit="mae",
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)

        # Pick best model
        best_models[name] = grid.best_estimator_
        best_idx = grid.best_index_

        # Collect summary results
        best_results[name] = {
            "best_params": grid.best_params_,
            "cv_mae_mean": -grid.cv_results_["mean_test_mae"][best_idx],
            "cv_mae_std": grid.cv_results_["std_test_mae"][best_idx],
            "cv_r2_mean": grid.cv_results_["mean_test_r2"][best_idx],
            "cv_r2_std": grid.cv_results_["std_test_r2"][best_idx],
        }

        # Store per-fold scores
        folds_mae = [-grid.cv_results_[f"split{i}_test_mae"][best_idx] for i in range(cv)]
        folds_r2 = [grid.cv_results_[f"split{i}_test_r2"][best_idx] for i in range(cv)]
        cv_scores_all[name] = {"mae": folds_mae, "r2": folds_r2}

        print(f"{name}")
        print(f"   Best params: {grid.best_params_}")
        print(f"   CV MAE: {best_results[name]['cv_mae_mean']:.3f} ± {best_results[name]['cv_mae_std']:.3f}")
        print(f"   CV R²:  {best_results[name]['cv_r2_mean']:.3f} ± {best_results[name]['cv_r2_std']:.3f}")

        joblib.dump(best_models[name], outdir / "models" / f"{file_stem(name)}_best.pkl")

    # Save the optimal hyperparameters and model performance
    with open(outdir / "best_results.json", "w") as f:
        json.dump(best_results, f, indent=4, default=list)

    with open(outdir / "cv_scores_all.json", "w") as f:
        json.dump(cv_scores_all, f, indent=4)

    return best_models, best_results


def evaluate(best_models, best_results, X_train, X_test, y_train, y_test, outdir):
    """Train and test metrics for each tuned model (hold-out 20%)."""
    results_summary = []

    for name, model in best_models.items():
        # Training predictions
        y_pred_train = model.predict(X_train)
        mae_train = mean_absolute_error(y_train, y_pred_train)
        rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
        r2_train = r2_score(y_train, y_pred_train)

        # Test predictions
        y_pred_test = model.predict(X_test)
        mae_test = mean_absolute_error(y_test, y_pred_test)
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
        r2_test = r2_score(y_test, y_pred_test)

        # CV performance
        cv_mae = best_results[name]["cv_mae_mean"] if name in best_results else None

        results_summary.append({
            "Model": name,
            "Train R²": r2_train, "Train MAE": mae_train, "Train RMSE": rmse_train,
            "CV MAE": cv_mae,
            "Test R²": r2_test, "Test MAE": mae_test, "Test RMSE": rmse_test,
        })

    results_df = pd.DataFrame(results_summary).set_index("Model")
    print(results_df.round(3))
    results_df.to_csv(outdir / "tuned_model_results.csv")


def shap_analysis(model, X_train, X_test, outdir):
    """SHAP summary plots for the XGBoost model (training and test sets)."""
    explainer = shap.TreeExplainer(model, X_train)

    for label, X in [("train", X_train), ("test", X_test)]:
        shap_values = explainer(X)
        shap.summary_plot(shap_values, X, show=False)
        plt.savefig(outdir / f"shap_summary_xgboost_{label}.png", dpi=600, bbox_inches="tight")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoded", default=ENCODED)
    parser.add_argument("--cv", type=int, default=5, help="number of cross-validation folds (paper: 5 and 10)")
    parser.add_argument("--only", nargs="+", choices=list(MODELS), help="tune only these models")
    parser.add_argument("--evaluate-only", metavar="MODEL_DIR",
                        help="skip the grid search and evaluate saved *_best.pkl models, "
                             "e.g. models/selected_six (reads best_results.json from models/model_configs/)")
    parser.add_argument("--outdir", default=ROOT / "work/tuning")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    (outdir / "models").mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, _, _ = load_and_split(args.encoded)
    names = args.only or list(MODELS)

    if args.evaluate_only:
        with open(ROOT / "models/model_configs/best_results.json") as f:
            best_results = json.load(f)
        best_models = {name: joblib.load(Path(args.evaluate_only) / f"{file_stem(name)}_best.pkl") for name in names}
    else:
        best_models, best_results = grid_search(names, X_train, y_train, args.cv, outdir)

    evaluate(best_models, best_results, X_train, X_test, y_train, y_test, outdir)

    if "XGBoost" in best_models:
        shap_analysis(best_models["XGBoost"], X_train, X_test, outdir)
    print(f"Wrote results to {outdir}")


if __name__ == "__main__":
    main()
