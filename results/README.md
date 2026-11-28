# Results

Tables shipped with the paper that are produced by the scripts in `ml/`.
Everything else the scripts write goes to `work/` and is not tracked.

## reverse_ablation/

Written by `python ml/reverse_ablation.py`. Each of the nine chromophore-proximal
residues left out of the 24-residue set is added back on its own, with the split,
the 70 baseline features, the cross-validation folds and the hyperparameters kept
fixed (91 features per condition, random seed 0).

| File | Contents |
|---|---|
| `table_s4_cv_mae.csv` | Table S4A: 5-fold cross-validation MAE (nm) of the six models |
| `table_s4_test_mae.csv` | Table S4B: test-set MAE (nm) of the six models |
| `table_s5_shap.csv` | Table S5: SHAP rank of the added columns in each XGBoost model |
| `reverse_ablation_long.csv` | All metrics per condition and model, with the change from the baseline |

Fig S10 plots the two Table S4 panels as radar charts.
