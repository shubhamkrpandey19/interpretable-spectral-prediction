# Figures and tables

Where each figure and table in the paper and Supporting Information comes from.
"Data only" means the data are in this repository but the plotting code is not included.

## Main text

| Figure | Content | Code | Data |
|---|---|---|---|
| Graphical abstract | Study overview | image: `figures/graphical_abstract.png` | — |
| Fig 1 | ML workflow | schematic | — |
| Fig 2 | KR2 simulation system | structure image (PyMOL/VMD) | `md/system_preparation/` |
| Fig 3 | XGBoost parity plot (test set) | data only | `models/selected_six/xgboost_best.pkl`, `data/splits/` |
| Fig 4 | SHAP summary (XGBoost, test set) | `ml/tune_hyperparameters.py` | `models/selected_six/xgboost_best.pkl`, `data/splits/` |
| Fig 5A | Pocket volume | calculated with ParKVFinder (not included) | MD output files (not included) |
| Fig 5B | Pocket hydration | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig 6 | Retinal RMSD | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig 7 | β-ionone ring – Cα153 distance | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig 8 | Retinal torsions and angle | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig 9 | PSB hydrogen bonds | calculated outside the notebook (not included) | MD output files (not included) |
| Fig 10 | PSB–Asp116 / PSB–Asp251 distances | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig 11 | Bond lengths and BLA | data only | `qmmm/bla/bond_lengths.csv` |

## Supporting Information

| Figure / Table | Content | Code | Data |
|---|---|---|---|
| Fig S1 | BR reference structure (5ZIM) | structure image (PyMOL) | `data/alignment/within5A.txt` |
| Fig S2 | K-means elbow plot and PCA clusters | `ml/kmeans_clustering.py` | `data/processed/imp24encoded.csv` |
| Fig S3 | Sequences per wild-type family | data only | `data/alignment/labels.csv` (Wildtype column) |
| Fig S4 | Sequence length distribution | data only | `data/alignment/finaldataset_duplicatefree_with5zim.fas` |
| Fig S5 | λ<sub>max</sub> distribution | data only | `data/alignment/labels.csv` |
| Fig S6 | λ<sub>max</sub> in training and test sets | data only | `data/splits/y_train.csv`, `data/splits/y_test.csv` |
| Fig S7 | 13 baseline models | `ml/train_baseline_models.py` | `models/baseline/` |
| Fig S8 | 5-fold and 10-fold CV scores | data only; per-fold scores are written by `ml/tune_hyperparameters.py` (`--cv 5` / `--cv 10`, `cv_scores_all.json`) | 5-fold summary in `models/model_configs/best_results.json` |
| Fig S9 | Parity plots of the six tuned models | data only | `models/selected_six/`, `data/splits/` |
| Fig S10 | Reverse ablation: radar charts of CV MAE (A) and test MAE (B) | data only; the plotted values are Table S4, written by `ml/reverse_ablation.py` | `results/reverse_ablation/table_s4_*.csv` |
| Fig S11 | Protein backbone RMSD | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig S12 | Per-residue Cα RMSF | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig S13 | Helix RMSD (H4, H6, H7) | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig S14 | Inter-helix distance H2–H7 | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig S15 | Retinal atomic RMSF | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig S16 | Retinal torsion angles | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig S17 | Retinal radius of gyration | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Fig S18 | Hydrophobic contact occupancy | `md/analysis/md_analysis.ipynb` | trajectories (not included) |
| Table S1 | MSA ↔ BR ↔ KR2 numbering | — | `data/alignment/` |
| Table S2 | Default hyperparameters | `ml/train_baseline_models.py` | `models/model_configs/baseline_parameters.yaml` |
| Table S3 | Tuned hyperparameters | `ml/tune_hyperparameters.py` | `models/model_configs/best_results.json` |
| Table S4 | Reverse ablation: CV and test MAE of the six models after adding each residue | `ml/reverse_ablation.py` | `results/reverse_ablation/table_s4_cv_mae.csv`, `table_s4_test_mae.csv` |
| Table S5 | SHAP importance of the nine added positions (XGBoost) | `ml/reverse_ablation.py` | `results/reverse_ablation/table_s5_shap.csv` |
| Table S6 | Retinal bond lengths and BLA, WT | — | `qmmm/bla/bond_lengths.csv` |
| Table S7 | Retinal bond lengths and BLA, G153V | — | `qmmm/bla/bond_lengths.csv` |
| Table S8 | Retinal bond lengths and BLA, S254M | — | `qmmm/bla/bond_lengths.csv` |
