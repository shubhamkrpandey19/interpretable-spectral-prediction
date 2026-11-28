#!/usr/bin/env python3
"""Reverse ablation: add each excluded chromophore-proximal residue back to the model.

Nine residues within 5 A of the retinal are not part of the 24-residue set used by the final
model: alignment columns 154, 412, 414, 415, 418, 419, 420, 421 and 422 (P50, L211, V213,
S214, V217, G218, F219, G220 and L221 in bacteriorhodopsin numbering). Each one is added
back on its own and the model is retrained, to test whether it carries extra spectral
information (Table S4, Table S5, Fig S10).

Every comparison is one-to-one: only the added residue changes.
  - the 702 training and 176 test rows of preprocess.py (random_state=42)
  - the 70 LassoCV features of the 24-residue model, kept as they are and NOT re-selected
  - all 21 one-hot columns of the added residue appended to them (91 features)
  - the tuned hyperparameters of the final model (models/model_configs/best_results.json)
  - the same 5 unshuffled CV folds that the original grid search used
  - random seed 0 for Random Forest, XGBoost, CatBoost and MLP. Random Forest and MLP were
    trained without a fixed seed in the final model, so their baselines here differ slightly
    from the main text.

Outputs (in --outdir):
  table_s4_cv_mae.csv    5-fold CV MAE, rows = baseline + 9 residues, columns = 6 models
  table_s4_test_mae.csv  test-set MAE, same layout
  reverse_ablation_long.csv  both metrics plus R2, RMSE and the change from the baseline
  table_s5_shap.csv      SHAP rank of the added columns in each XGBoost model (test set)

Run from the repository root:
    python ml/reverse_ablation.py              # -> work/ablation/
    python ml/reverse_ablation.py --no-shap    # tables only
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from preprocess import ENCODED, ROOT, load_and_split

# Alignment column and the corresponding bacteriorhodopsin residue (Table S1)
POSITIONS = {154: "P50", 412: "L211", 414: "V213", 415: "S214", 418: "V217",
             419: "G218", 420: "F219", 421: "G220", 422: "L221"}

MODEL_NAMES = ["Ridge Regression", "Random Forest", "XGBoost",
               "CatBoost", "KNN Regressor", "MLP Regressor"]
SHORT = {"Ridge Regression": "Ridge", "Random Forest": "RF", "XGBoost": "XGBoost",
         "CatBoost": "CatBoost", "KNN Regressor": "KNN", "MLP Regressor": "MLP"}

# Same folds as GridSearchCV(cv=5) uses for a regressor: KFold(5), no shuffling
CV = KFold(n_splits=5, shuffle=False)
SEED = 0


def make_model(name, params, seed=SEED):
    """One of the six models with the tuned hyperparameters of the final model."""
    p = dict(params)
    if name == "Ridge Regression":
        return Ridge(**p)
    if name == "KNN Regressor":
        return KNeighborsRegressor(**p)
    if name == "Random Forest":
        return RandomForestRegressor(**p, random_state=seed, n_jobs=-1)
    if name == "XGBoost":
        return XGBRegressor(**p, random_state=seed)
    if name == "CatBoost":
        return CatBoostRegressor(**p, verbose=0, random_seed=seed,
                                 thread_count=-1, allow_writing_files=False)
    if name == "MLP Regressor":
        return MLPRegressor(**p, random_state=seed)
    raise ValueError(name)


def tuned_params():
    with open(ROOT / "models/model_configs/best_results.json") as f:
        results = json.load(f)
    params = {}
    for name, r in results.items():
        p = dict(r["best_params"])
        if "hidden_layer_sizes" in p:  # stored as a list in JSON
            p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        params[name] = p
    return params


def short_name(column):
    """'Pos 205_D' -> 'D205', 'Pos 412_GAP' -> 'gap412' (naming used in the paper)."""
    pos, aa = column.replace("Pos ", "").split("_")
    return f"{'gap' if aa == 'GAP' else aa}{pos}"


def feature_sets(encoded, base_features, train_idx, ablation_dir):
    """Baseline (70 features) plus one condition per added residue (91 features)."""
    base = pd.read_csv(encoded)
    sets = {"Baseline (24 residues)": (base, list(base_features), [])}

    for pos, residue in POSITIONS.items():
        d = pd.read_csv(ablation_dir / f"imp24encoded_wPos{pos}.csv")
        # Same dataset and row order, same values in the 70 baseline features
        assert d["Name"].equals(base["Name"]), f"row order differs for position {pos}"
        assert d["lmax"].equals(base["lmax"]), f"targets differ for position {pos}"
        assert np.array_equal(d[base_features].values, base[base_features].values), \
            f"baseline features differ for position {pos}"
        added = [c for c in d.columns if c.startswith(f"Pos {pos}_")]
        assert added and not set(added) & set(base_features)
        varying = int((d.loc[train_idx, added].var() > 0).sum())
        print(f"{residue} ({pos}): {len(added)} one-hot columns added, {varying} vary in training")
        sets[f"{residue} ({pos})"] = (d, list(base_features) + added, added)
    return sets


def run_tables(sets, y, train_idx, test_idx, params, outdir):
    rows = []
    for condition, (d, columns, _) in sets.items():
        X_train, X_test = d.loc[train_idx, columns], d.loc[test_idx, columns]
        y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        for name in MODEL_NAMES:
            cv = cross_validate(make_model(name, params[name]), X_train, y_train, cv=CV,
                                scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
                                n_jobs=-1)
            model = make_model(name, params[name]).fit(X_train, y_train)
            pred = model.predict(X_test)
            rows.append({
                "Condition": condition, "Model": name, "n_features": len(columns),
                "CV MAE": -cv["test_mae"].mean(), "CV R²": cv["test_r2"].mean(),
                "Test MAE": mean_absolute_error(y_test, pred),
                "Test R²": r2_score(y_test, pred),
                "Test RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            })
        print(f"  done: {condition}", flush=True)

    long = pd.DataFrame(rows)
    baseline = long[long.Condition.str.startswith("Baseline")].set_index("Model")
    for metric in ["CV MAE", "CV R²", "Test MAE", "Test R²"]:
        long[f"Δ {metric}"] = long[metric] - long.Model.map(baseline[metric])
    long.round(4).to_csv(outdir / "reverse_ablation_long.csv", index=False)

    for metric, fname in [("CV MAE", "table_s4_cv_mae.csv"),
                          ("Test MAE", "table_s4_test_mae.csv")]:
        wide = long.pivot(index="Condition", columns="Model", values=metric)
        wide = wide.loc[list(sets), MODEL_NAMES].rename(columns=SHORT)
        wide.round(3).to_csv(outdir / fname)
        print(f"\n{metric} (nm)\n{wide.round(3).to_string()}")
    return long


def run_shap(sets, y, train_idx, test_idx, params, outdir):
    """SHAP rank of the added columns in each XGBoost model (Table S5).

    TreeExplainer without a background dataset, as used for the ranks reported in the paper.
    """
    import shap

    rows = []
    for condition, (d, columns, added) in sets.items():
        model = make_model("XGBoost", params["XGBoost"]).fit(
            d.loc[train_idx, columns], y.loc[train_idx])
        values = shap.TreeExplainer(model).shap_values(d.loc[test_idx, columns])
        importance = pd.Series(np.abs(values).mean(axis=0),
                               index=[short_name(c) for c in columns]).sort_values(ascending=False)
        rank = pd.Series(range(1, len(importance) + 1), index=importance.index)

        # Baseline model, kept as a check on the ranking
        if not added:
            print("Baseline, five most important features:", ", ".join(importance.index[:5]))
            continue

        present = [short_name(c) for c in added if importance[short_name(c)] > 0]
        present.sort(key=lambda s: rank[s])
        others = [f"{s} ({rank[s]})" for s in present[1:] if rank[s] <= 20]
        rows.append({
            "Added position (BR residue)": condition,
            "Highest-ranked feature": present[0],
            f"Rank (of {len(columns)})": int(rank[present[0]]),
            "Mean |SHAP| (nm)": importance[present[0]],
            "Other features in top 20 (rank)": ", ".join(others) if others else "–",
        })
        print(f"  {condition}: {present[0]} at rank {rank[present[0]]}")

    table = pd.DataFrame(rows)
    table.round(3).to_csv(outdir / "table_s5_shap.csv", index=False)
    print(f"\n{table.round(3).to_string(index=False)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoded", default=ENCODED)
    parser.add_argument("--ablation-dir", default=ROOT / "data/processed/reverse_ablation",
                        help="directory with the imp24encoded_wPos<N>.csv files")
    parser.add_argument("--no-shap", action="store_true", help="skip Table S5")
    parser.add_argument("--outdir", default=ROOT / "work/ablation")
    args = parser.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    warnings.filterwarnings("ignore")
    X_train, X_test, y_train, y_test, _, base_features = load_and_split(args.encoded)
    y = pd.concat([y_train, y_test]).sort_index()
    train_idx, test_idx = list(X_train.index), list(X_test.index)
    assert len(base_features) == 70, f"expected the 70 Lasso features, got {len(base_features)}"

    sets = feature_sets(args.encoded, base_features, train_idx, Path(args.ablation_dir))
    params = tuned_params()
    run_tables(sets, y, train_idx, test_idx, params, outdir)
    if not args.no_shap:
        run_shap(sets, y, train_idx, test_idx, params, outdir)
    print(f"\nWrote tables to {outdir}")


if __name__ == "__main__":
    main()
