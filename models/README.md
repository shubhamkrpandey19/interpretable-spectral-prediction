# Models

Trained models used in the paper. Load them with the package versions in
`environment/requirements.txt` (Python 3.12.11, scikit-learn 1.7.1,
xgboost 3.0.4, catboost 1.2.8); other versions may fail to load.

## baseline/
13 regressors trained with default hyperparameters (Table S2, Fig S7).
Each file is a dict: `model` (fitted estimator), `features` (the 70
feature names), `stage` ("baseline").

## selected_six/
The six models tuned by grid search with 5-fold CV (Table S3, Fig S9).
Each file is the fitted estimator. `xgboost_best.pkl` is the final model
used for SHAP.

## model_configs/
- `baseline_parameters.yaml`: full default settings of the 13 baseline
  models. Read it with `yaml.load(f, Loader=yaml.UnsafeLoader)`
  (it contains a Python tuple).
- `best_results.json`: best hyperparameters and CV scores of the six
  tuned models.

## Test-set performance (176 sequences, `data/splits/`)

| Model          | Train R² | Train MAE (nm) | Test R² | Test MAE (nm) |
|----------------|---------:|---------------:|--------:|--------------:|
| XGBoost        | 0.935 | 5.47 | 0.910 | 6.50 |
| CatBoost       | 0.934 | 5.56 | 0.898 | 6.84 |
| Random Forest  | 0.928 | 6.09 | 0.887 | 7.11 |
| MLP            | 0.936 | 5.29 | 0.868 | 7.51 |
| KNN            | 0.935 | 4.98 | 0.859 | 7.95 |
| Ridge          | 0.863 | 8.82 | 0.860 | 8.96 |

## Example
```python
import joblib, pandas as pd
model = joblib.load("models/selected_six/xgboost_best.pkl")
X_test = pd.read_csv("data/splits/X_test_lasso.csv")
pred = model.predict(X_test)
```
