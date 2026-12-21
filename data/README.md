# Data

Inputs for the machine-learning part. All files are derived from the
Inoue et al. (2021) dataset (see `raw/README.md`): 878 microbial
rhodopsin sequences with experimental λ<sub>max</sub> (nm).

## alignment/
- `finaldataset_duplicatefree_with5zim.fas`: multiple sequence alignment
  (ClustalW, MEGA11) of the 878 sequences plus the bacteriorhodopsin
  reference (PDB 5ZIM, first record). 487 columns.
- `imp24.txt`: the 24 alignment columns used as features.
- `within5A.txt`: the 24 columns plus 9 more within 5 Å of retinal (33).
- `labels.csv` (878 × 3): Name, lmax (nm) and Wildtype (the wild-type family the
  sequence belongs to, 75 families) for each sequence, in alignment order (reference
  excluded). `ml/encode_residues.py` uses Name and lmax.

## processed/
- `imp24encoded.csv` (878 × 506): Name, lmax and 504 one-hot features
  (24 positions × 21 tokens). Column `Pos 205_D` = Asp at alignment column 205.
- `reverse_ablation/imp24encoded_wPos<N>.csv` (9 files, 878 × 527):
  same as above plus one extra position N (154, 412, 414, 415, 418,
  419, 420, 421, 422).

## features/
- `feature_list_after_removing_zero_variance.csv`: 224 features left
  after removing columns that never change.
- `feature_list_after_lasso_feature_selection.csv`: 70 features kept
  by LassoCV (5-fold) on the training set.

## splits/
- `X_train_lasso.csv` (702 × 70), `y_train.csv` (702 × 1)
- `X_test_lasso.csv` (176 × 70), `y_test.csv` (176 × 1)

80:20 split stratified on λ<sub>max</sub> (5 quantile bins, seed 42). The lowest and
highest λ<sub>max</sub> are forced into the training set.
