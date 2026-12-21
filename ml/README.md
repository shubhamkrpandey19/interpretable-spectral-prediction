# Machine learning

Scripts for λ<sub>max</sub> prediction from one-hot encoded chromophore-proximal
residues. Run all commands from the repository root. Outputs go to
`work/` (not tracked by git).

## Setup
```bash
pip install -r environment/requirements.txt
```

## Run order

1. **Encode residues** (MSA → one-hot)
   ```bash
   python ml/encode_residues.py
   ```
   Writes `work/encoding/imp24encoded.csv` (identical to
   `data/processed/imp24encoded.csv`). For the reverse ablation
   (24 + 1 positions):
   ```bash
   python ml/encode_residues.py --add-position 154
   ```

2. **Preprocess** (zero-variance filter → stratified 80:20 split → LassoCV)
   ```bash
   python ml/preprocess.py
   ```
   Writes `work/preprocess/` (identical to `data/splits/` and
   `data/features/`). The other scripts call this step themselves.

3. **Baseline models** (13 regressors, default settings; Fig S7)
   ```bash
   python ml/train_baseline_models.py
   ```
   Writes `work/baseline/`: models, results table, plot.

4. **Hyperparameter tuning, test evaluation and SHAP**
   (Table S3, Figs S8, S9, 4)
   ```bash
   python ml/tune_hyperparameters.py            # 5-fold CV
   python ml/tune_hyperparameters.py --cv 10    # 10-fold CV
   ```
   The full grid search takes several hours. To evaluate the models
   used in the paper and redo SHAP without the search:
   ```bash
   python ml/tune_hyperparameters.py --evaluate-only models/selected_six
   ```
   Writes `work/tuning/`.

5. **K-means clustering** (Fig S2)
   ```bash
   python ml/kmeans_clustering.py
   ```
   Writes `work/clustering/`.

6. **Reverse ablation** (Tables S4 and S5; the values plotted in Fig S10)
   ```bash
   python ml/reverse_ablation.py
   ```
   Adds each of the nine excluded chromophore-proximal residues back to the
   model one at a time, keeping the split, the 70 baseline features, the
   folds and the hyperparameters fixed. Takes about 4 minutes. Writes
   `work/ablation/`; the same tables are in `results/reverse_ablation/`.

## Notes
- The split and LassoCV use `random_state=42`, so steps 1–2 reproduce
  the shipped data exactly. The models have no fixed seed (as in the
  original runs), so step 3–4 scores can differ slightly between runs
  for Random Forest, Decision Tree, Extra Trees, Gradient Boosting,
  AdaBoost and MLP. The models used in the paper are in `models/`.
  `reverse_ablation.py` is the exception: it fixes the seed at 0 for
  Random Forest, XGBoost, CatBoost and MLP, so its tables are reproducible.
- K-means scans k = 1–10; k = 5 clusters are fitted on the 2D PCA
  projection.
