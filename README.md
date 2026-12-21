# Interpretable spectral prediction of microbial rhodopsins

Code and data for:

> **From Sequence to Mechanism: Interpretable Machine Learning and
> Multiscale Molecular Analysis of Spectral Tuning in Microbial
> Rhodopsins**
> Shubham Kumar Pandey, Aajinkya Naik, Jagdish Suresh Patel

![Graphical abstract](figures/graphical_abstract.png)

We predict the absorption maximum (λ<sub>max</sub>) of 878 microbial rhodopsins
from one-hot encoded residues around the retinal chromophore
(XGBoost: test R² = 0.91, MAE = 6.5 nm), interpret the model with SHAP,
and study two SHAP-prioritised KR2 mutants (G153V, S254M) with 3 × 1 μs
MD simulations and QM/MM bond-length alternation analysis.

## Repository structure

| Folder | Contents |
|---|---|
| `data/` | Alignment, encoded features, feature lists, train/test split |
| `ml/` | Encoding, preprocessing, model training, tuning, SHAP, k-means |
| `models/` | Trained models (13 baseline, 6 tuned) and their settings |
| `md/` | MD system inputs and GROMACS parameters |
| `qmmm/` | Clustering, representative and optimised structures, QSite inputs, bond lengths |
| `results/` | Reverse ablation tables (Tables S4, S5) |
| `figures/` | Graphical abstract and the list of figures and tables in the paper and the Supporting Information |
| `environment/` | Python package versions |

Each folder has its own README.

## Quick start (machine learning)

```bash
pip install -r environment/requirements.txt
python ml/encode_residues.py
python ml/preprocess.py
python ml/train_baseline_models.py
python ml/tune_hyperparameters.py --evaluate-only models/selected_six
```

Run all commands from the repository root. Outputs go to `work/`.

## Not included
- The original dataset table (see `data/raw/README.md`)
- MD trajectories (available on request)
- Schrödinger `.mae` structure files and the full QSite output structures
  (the optimised retinal geometries are in `qmmm/optimized_retinal/`)

## Citation
Please cite the paper above (citation details will be added on publication).

## Contact
Jagdish Suresh Patel (corresponding author): jspatel@uidaho.edu

## License
MIT (see `LICENSE`).
