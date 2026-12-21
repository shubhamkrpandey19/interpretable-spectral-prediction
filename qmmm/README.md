# QM/MM

QM/MM geometry optimisation of the retinal chromophore in
representative MD structures, followed by bond-length alternation (BLA).

## clustering/
GROMOS clustering of each 1 μs trajectory separately (backbone RMSD,
0.2 nm cutoff, 1,001 frames at 1 ns): `{rep}_{system}_cluster.log`.
`extract_all_cluster_representatives.sh` extracts the middle frame of
every cluster from these logs (`gmx trjconv -dump`).

## representative_structures/
The middle frame of each cluster (full system, 19 structures).

## qsite_inputs/
QSite (Schrödinger 2025-3, Jaguar 12.9) input for each structure:
B3LYP/6-31G*, charge +1, S-OPLS force field for the MM region.
QM region: retinal chromophore (LYR255); QM/MM boundary between
LYR255 Cγ (QM) and Cβ (MM), capped with hydrogen.
The `.mae` structure files named in `MAEFILE:` are not included.

## qsite_outputs/
The QSite output structure of each job, gzip-compressed Maestro format
(19 files, `{rep}_{system}_cluster_{n}_qsite_output.maegz`). These are
the full optimised systems, with the QM/MM energy, HOMO and LUMO stored
alongside the coordinates. Open them in Maestro. The local directory
recorded in `s_m_Source_Path` has been removed.

## optimized_retinal/
The QM/MM-optimised LYR255 residue from each QSite job, extracted from
`qsite_outputs/` for readers without Maestro (19 files, 68 atoms each):
`{rep}_{system}_cluster_{n}_retinal_optimized.pdb`. The bond lengths in
`bla/bond_lengths.csv` (`optimized_A`) are measured from these
coordinates; the rest of the optimised system is not included.

## bla/
`bond_lengths.csv`: C–C and C=C bond lengths before and after
optimisation (Tables S6–S8). `initial_A` is measured from
`representative_structures/`, `optimized_A` from `optimized_retinal/`.
BLA = mean(5 C–C) − mean(5 C=C) along C5–C15; the C15=N⁺ bond is
excluded. Retinal bond names are given next to the CHARMM atom names
used in the structures.

## Structures, cluster sizes and QSite jobs

| Replicate | System | Cluster | Frames (%) | Middle frame | QSite input | Original job name |
|---|---|---:|---:|---:|---|---|
| rep1 | WT    | 1 | 1,001 (100.0) | 699 ns | rep1_WT_cluster_1.in | rep1_WT |
| rep2 | WT    | 1 | 1,001 (100.0) | 676 ns | rep2_WT_cluster_1.in | rep2_WT |
| rep3 | WT    | 1 | 998 (99.7)    | 615 ns | rep3_WT_cluster_1.in | rep3_WT |
| rep3 | WT    | 2 | 3 (0.3)       | 534 ns | rep3_WT_cluster_2.in | rep3_2_WT |
| rep1 | G153V | 1 | 817 (81.6)    | 360 ns | rep1_G153V_cluster_1.in | rep1_G153V |
| rep1 | G153V | 2 | 134 (13.4)    | 953 ns | rep1_G153V_cluster_2.in | rep1_2_G153V |
| rep1 | G153V | 3 | 38 (3.8)      | 153 ns | rep1_G153V_cluster_3.in | rep1_3_G153V |
| rep1 | G153V | 4 | 9 (0.9)       | 981 ns | rep1_G153V_cluster_4.in | rep1_4_G153V |
| rep1 | G153V | 5 | 2 (0.2)       | 102 ns | rep1_G153V_cluster_5.in | rep1_5_G153V |
| rep1 | G153V | 6 | 1 (0.1)       | 768 ns | rep1_G153V_cluster_6.in | rep1_6_G153V |
| rep2 | G153V | 1 | 1,000 (99.9)  | 761 ns | rep2_G153V_cluster_1.in | rep2_G153V |
| rep2 | G153V | 2 | 1 (0.1)       | 816 ns | rep2_G153V_cluster_2.in | rep2_2_G153V |
| rep3 | G153V | 1 | 991 (99.0)    | 542 ns | rep3_G153V_cluster_1.in | rep3_G153V |
| rep3 | G153V | 2 | 10 (1.0)      | 676 ns | rep3_G153V_cluster_2.in | rep3_2_G153V |
| rep1 | S254M | 1 | 1,000 (99.9)  | 678 ns | rep1_S254M_cluster_1.in | rep1_S254M |
| rep1 | S254M | 2 | 1 (0.1)       | 224 ns | rep1_S254M_cluster_2.in | rep1_2_S254M |
| rep2 | S254M | 1 | 1,001 (100.0) | 515 ns | rep2_S254M_cluster_1.in | rep2_S254M |
| rep3 | S254M | 1 | 998 (99.7)    | 697 ns | rep3_S254M_cluster_1.in | rep3_S254M |
| rep3 | S254M | 2 | 3 (0.3)       | 143 ns | rep3_S254M_cluster_2.in | rep3_2_S254M |

Structure files are named
`{rep}_{system}_cluster_{n}_middle_{time}ns.pdb`.
