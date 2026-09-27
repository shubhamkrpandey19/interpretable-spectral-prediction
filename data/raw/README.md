# Raw dataset

The microbial rhodopsin dataset (sequences, experimental λ<sub>max</sub> values and metadata) was curated by
Inoue et al. The original table is not included in this folder. Download it from Supplementary
Data 1 of:

> Inoue, K.; Karasuyama, M.; Nakamura, R.; Konno, M.; Yamada, D.; Mannen, K.; Nagata, T.; Inatsu, Y.;
> Yawo, H.; Yura, K.; Béjà, O.; Kandori, H.; Takeuchi, I. Exploration of Natural Red-Shifted
> Rhodopsins Using a Machine Learning-Based Bayesian Experimental Design. *Commun. Biol.* **2021**,
> 4, 362. https://doi.org/10.1038/s42003-021-01878-9

See also the earlier dataset description in Karasuyama et al., *Sci. Rep.* **2018**, 8, 15580
(https://doi.org/10.1038/s41598-018-33984-w).

The original dataset has 884 sequences. Six duplicate sequences were removed, leaving 878.
The following files in this repository are derived from that 878-sequence set:

- `data/alignment/finaldataset_duplicatefree_with5zim.fas`: multiple sequence alignment of the
  878 sequences plus the bacteriorhodopsin reference (PDB 5ZIM)
- `data/processed/imp24encoded.csv`: sequence names, λ<sub>max</sub> (nm) and one-hot encoded features
