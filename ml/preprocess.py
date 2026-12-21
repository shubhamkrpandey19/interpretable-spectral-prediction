#!/usr/bin/env python3
"""Feature filtering, train/test split and Lasso feature selection.

Steps (same order as in the paper):
  1. remove zero-variance features
  2. 80:20 train/test split, stratified on λmax (5 quantile bins); the lowest and highest
     λmax are forced into the training set
  3. LassoCV (5-fold) on the training set only; the selected features are applied to the test set

Used by train_baseline_models.py and tune_hyperparameters.py. Run on its own to write the
split and feature lists:
    python ml/preprocess.py        # -> work/preprocess/
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
ENCODED = ROOT / "data/processed/imp24encoded.csv"


def load_and_split(encoded_file=ENCODED, random_state=42):
    """Return X_train, X_test, y_train, y_test and the two feature lists."""
    # Load encoded dataset
    df = pd.read_csv(encoded_file)
    X = df.drop(columns=["Name", "lmax"])
    y = df["lmax"]
    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)

    # Feature filtering: remove features with 0 variance
    selector = VarianceThreshold(threshold=0.0)
    X_reduced = selector.fit_transform(X)
    variance_features = X.columns[selector.get_support()]
    X = pd.DataFrame(X_reduced, columns=variance_features, index=X.index)
    print("Features after removing zero-variance:", X.shape[1])

    # Train-test split using quantile-based stratified sampling
    # Put the extreme min and max λmax in the training set
    force_train_idx = [y.idxmin(), y.idxmax()]
    remaining_idx = y.index.difference(force_train_idx)

    # Remaining data are split with stratification on λmax bins
    y_bins = pd.qcut(y.loc[remaining_idx], q=5, duplicates="drop")
    X_train_rem, X_test, y_train_rem, y_test = train_test_split(
        X.loc[remaining_idx],
        y.loc[remaining_idx],
        test_size=0.2,  # 80-20 split
        random_state=random_state,
        stratify=y_bins,
    )
    X_train = pd.concat([X_train_rem, X.loc[force_train_idx]])
    y_train = pd.concat([y_train_rem, y.loc[force_train_idx]])
    print("Train shape:", X_train.shape, y_train.shape)
    print("Test shape :", X_test.shape, y_test.shape)
    print("λmax range in training:", y_train.min(), "to", y_train.max())
    print("λmax range in test    :", y_test.min(), "to", y_test.max())

    # Embedded feature selection (training set only)
    lasso = LassoCV(cv=5, random_state=random_state)
    lasso.fit(X_train, y_train)
    lasso_features = X_train.columns[lasso.coef_ != 0]
    X_train = X_train[lasso_features]
    X_test = X_test[lasso_features]
    print("Features after Lasso selection:", len(lasso_features))

    return X_train, X_test, y_train, y_test, list(variance_features), list(lasso_features)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoded", default=ENCODED)
    parser.add_argument("--outdir", default=ROOT / "work/preprocess")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test, variance_features, lasso_features = load_and_split(args.encoded)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(outdir / "X_train_lasso.csv", index=False)
    X_test.to_csv(outdir / "X_test_lasso.csv", index=False)
    y_train.to_csv(outdir / "y_train.csv", index=False)
    y_test.to_csv(outdir / "y_test.csv", index=False)
    pd.DataFrame({"feature": variance_features}).to_csv(
        outdir / "feature_list_after_removing_zero_variance.csv", index=False)
    pd.DataFrame({"feature": lasso_features}).to_csv(
        outdir / "feature_list_after_lasso_feature_selection.csv", index=False)
    print(f"Wrote split and feature lists to {outdir}")


if __name__ == "__main__":
    main()
