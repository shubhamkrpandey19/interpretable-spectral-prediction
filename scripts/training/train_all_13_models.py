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
# # Model training with baseline parameters

# %%

# Model (with default params)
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
    "CatBoost": CatBoostRegressor(verbose=0),
    "MLP Regressor": MLPRegressor(max_iter=500)  
}

# %%
# Train models 
# save results and predictions
results = {}
train_preds = {}
test_preds = {}

for name, model in models.items():
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    results[name] = {
        "train_r2":  r2_score(y_train, y_pred_train),
        "train_mae": mean_absolute_error(y_train, y_pred_train),
        "test_r2":   r2_score(y_test, y_pred_test),
        "test_mae":  mean_absolute_error(y_test, y_pred_test),
    }

    train_preds[name] = y_pred_train
    test_preds[name]  = y_pred_test


# plot 
cols = 5
rows = 3

plt.figure(figsize=(9, 7), dpi=600)

lims = [450, 650]
fit_x = np.linspace(lims[0], lims[1], 200)

for idx, name in enumerate(models.keys(), 1):

    ax = plt.subplot(rows, cols, idx)

    y_pred_train = train_preds[name]
    y_pred_test  = test_preds[name]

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


#add legend outside plot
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

plt.show()



