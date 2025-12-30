# %%
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LassoCV
from sklearn.metrics import classification_report
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor, ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import pearsonr

# %% [markdown]
# # Load Encoded Dataset

# %%
df = pd.read_csv("imp24encoded.csv")
X = df.drop(columns=["Name", "lmax"])
y = df["lmax"]
print("Feature shape:", X.shape)
print("Target shape:", y.shape)

# %% [markdown]
# # Feature filteration

# %%
# We removed features with 0 variance
selector = VarianceThreshold(threshold=0.0)
X_reduced = selector.fit_transform(X)

selected_features = X.columns[selector.get_support()]
X = pd.DataFrame(X_reduced, columns=selected_features, index=X.index)

print("Original features:", df.drop(columns=["Name","lmax"]).shape[1])
print("Features after removing zero-variance:", X.shape[1])

# %% [markdown]
# # Train–test split using quantile-based stratified sampling

# %%
# Find extreme min and max λmax
min_idx = y.idxmin()
max_idx = y.idxmax()

#put extreme values in training set
force_train_idx = [min_idx, max_idx]
remaining_idx = y.index.difference(force_train_idx)

# remaining data will be used for stratified splitting
# Create bins for stratification
y_bins = pd.qcut(y.loc[remaining_idx], q=5, duplicates="drop")

X_train_rem, X_test, y_train_rem, y_test = train_test_split(
    X.loc[remaining_idx],
    y.loc[remaining_idx],
    test_size=0.2,  #80-20 split
    random_state=42,
    stratify=y_bins
)

X_train = pd.concat([X_train_rem, X.loc[force_train_idx]])
y_train = pd.concat([y_train_rem, y.loc[force_train_idx]])
print("Train shape:", X_train.shape, y_train.shape)
print("Test shape :", X_test.shape, y_test.shape)
print("\nλmax range in training:", y_train.min(), "to", y_train.max())
print("λmax range in test    :", y_test.min(), "to", y_test.max())

# %% [markdown]
# # Embedded feature selection

# %%
lasso = LassoCV(cv=5, random_state=42)
lasso.fit(X_train, y_train)

selected_features = X_train.columns[lasso.coef_ != 0]
X_train_sel = X_train[selected_features]
X_test_sel  = X_test[selected_features]

X_train = X_train_sel
X_test = X_test_sel
# Final shapes
X_train.shape, X_test.shape

# %% [markdown]
# # Defining grid for hyperparameter optimization
# 

# %%
# Six models for hyperparameter tuning
models_variety = {
    "Ridge Regression": Ridge(),
    "Random Forest": RandomForestRegressor(),
    "XGBoost": XGBRegressor(),
    "CatBoost": CatBoostRegressor(verbose=0),
    "KNN Regressor": KNeighborsRegressor(),
    "MLP Regressor": MLPRegressor()
}

from sklearn.model_selection import GridSearchCV

# Ridge Regression
ridge_params = {
    "alpha": [0.01, 0.1, 1, 10, 100]  # regularization strength
}

# Random Forest
rf_params = {
    "n_estimators": [100, 300, 500],         # number of trees
    "max_depth": [None, 10, 20, 30],         # tree depth
    "min_samples_split": [2, 5, 10],         # min split nodes
    "min_samples_leaf": [1, 2, 4],           # min samples in leaf
    "max_features": ["sqrt", "log2", None]   # number of features at split
}

# XGBoost
xgb_params = {
    "n_estimators": [200, 500, 1000],        # boosting rounds
    "max_depth": [3, 5, 7, 10],              # tree depth
    "learning_rate": [0.01, 0.05, 0.1, 0.2], # shrinkage
    "subsample": [0.7, 0.8, 1.0],            # row sampling
    "colsample_bytree": [0.7, 0.8, 1.0],     # feature sampling
    "reg_alpha": [0, 0.1, 1],                # L1 regularization
    "reg_lambda": [1, 5, 10]                 # L2 regularization
}

# CatBoost
cat_params = {
    "iterations": [500, 1000],               # boosting rounds
    "depth": [4, 6, 8, 10],                  # tree depth
    "learning_rate": [0.01, 0.05, 0.1],      # shrinkage
    "l2_leaf_reg": [1, 3, 5, 7, 9]           # L2 regularization
}

# KNN
knn_params = {
    "n_neighbors": [3, 5, 10, 15, 25],       # neighbors
    "weights": ["uniform", "distance"],      # uniform vs distance weighting
    "metric": ["euclidean", "manhattan"]     # distance metric
}

# MLP
mlp_params = {
    "hidden_layer_sizes": [(100,), (100,100), (50,100,50)],
    "activation": ["relu", "tanh"],
    "solver": ["adam", "lbfgs"],
    "alpha": [0.0001, 0.001, 0.01],
    "learning_rate": ["constant", "adaptive"],  # only for adam/sgd
    "learning_rate_init": [0.001, 0.0005, 0.0001],  # step size
    "max_iter": [500, 1000]
}

# Store all in dictionary
param_grids = {
    "Ridge Regression": ridge_params,
    "Random Forest": rf_params,
    "XGBoost": xgb_params,
    "CatBoost": cat_params,
    "KNN Regressor": knn_params,
    "MLP Regressor": mlp_params
}


# %% [markdown]
# # Grid search with cross-validation (CV=5)

# %%
import warnings
warnings.filterwarnings("ignore")

best_models = {}
best_results = {}
cv_scores_all = {}  

for name, model in models_variety.items():
    print(f"Running GridSearch for {name}...")

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=5,
        scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
        refit="mae",
        n_jobs=-1,
        verbose=0
    )
    grid.fit(X_train, y_train)

    # pick best model
    best_models[name] = grid.best_estimator_
    best_idx = grid.best_index_

    # collect summary results
    best_results[name] = {
        "best_params": grid.best_params_,
        "cv_mae_mean": -grid.cv_results_["mean_test_mae"][best_idx],
        "cv_mae_std":  grid.cv_results_["std_test_mae"][best_idx],
        "cv_r2_mean":   grid.cv_results_["mean_test_r2"][best_idx],
        "cv_r2_std":    grid.cv_results_["std_test_r2"][best_idx],
    }

    # strore per-fold scores
    folds_mae = [-grid.cv_results_[f"split{i}_test_mae"][best_idx] for i in range(5)]
    folds_r2  = [ grid.cv_results_[f"split{i}_test_r2"][best_idx] for i in range(5)]
    cv_scores_all[name] = {"mae": folds_mae, "r2": folds_r2}

    print(f"{name}")
    print(f"   Best params: {grid.best_params_}")
    print(f"   CV MAE: {best_results[name]['cv_mae_mean']:.3f} ± {best_results[name]['cv_mae_std']:.3f}")
    print(f"   CV R²:  {best_results[name]['cv_r2_mean']:.3f} ± {best_results[name]['cv_r2_std']:.3f}")

#save the optimal hyperparameters and model perfoermance

with open("best_results.json", "w") as f:
    json.dump(best_results, f, indent=4)

with open("cv_scores_all.json", "w") as f:
    json.dump(cv_scores_all, f, indent=4)

#save model as pkl files
import joblib
for name, model in best_models.items():
    joblib.dump(model, f"github_repo/interpretable-spectral-prediction/models/selected_six/f{name.replace(' ','_').lower()}_best.pkl")



# %% [markdown]
# # Train model with tuned hyperparamters and evaluate on Test set (hold out-20%)

# %%
import json
import joblib
# call parameters and collect the CV results
with open("best_results.json", "r") as f:
    best_results = json.load(f)

best_models = {}

#load best model we saved earlier in pkl files
for name in best_results.keys():

    fname = f"{name.replace(' ','_').lower()}_best.pkl"
    
    model = joblib.load(fname)
    best_models[name] = model

print(best_models.keys())

results_summary = []

for name, model in best_models.items():
    # Training predictions
    y_pred_train = model.predict(X_train)
    mae_train = mean_absolute_error(y_train, y_pred_train)
    mse_train = mean_squared_error(y_train, y_pred_train)
    rmse_train = np.sqrt(mse_train)
    r2_train = r2_score(y_train, y_pred_train)
    
    # Test predictions
    y_pred_test = model.predict(X_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    mse_test = mean_squared_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mse_test)
    r2_test = r2_score(y_test, y_pred_test)
    
    # CV performance 
    cv_mae = best_results[name]["cv_mae_mean"] if name in best_results else None

    results_summary.append({
        "Model": name,
        "Train R²": r2_train, "Train MAE": mae_train, "Train RMSE": rmse_train,
        "CV MAE": cv_mae,
        "Test R²": r2_test, "Test MAE": mae_test, "Test RMSE": rmse_test
    })

results_df = pd.DataFrame(results_summary).set_index("Model")
print(results_df.round(3))


# %% [markdown]
# # SHAP analysis for model interpretability (XGBoost)

# %%
import shap

model = best_models["XGBoost"]

# Explainer
explainer = shap.TreeExplainer(model, X_train)

# On training data
shap_values_train = explainer(X_train)
shap.summary_plot(shap_values_train, X_train, show=True)
plt.show()

# On test
shap_values_test = explainer(X_test)
shap.summary_plot(shap_values_test, X_test, show=True)
plt.show()




