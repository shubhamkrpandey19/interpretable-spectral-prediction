# Molecular dynamics

Inputs and analysis for the KR2 simulations (WT, G153V, S254M;
3 independent replicates × 1 μs each).

## system_preparation/
CHARMM-GUI systems built from PDB 3X3C (mutants made in UCSF Chimera):
KR2 in a POPC bilayer, TIP3P water, Na⁺/Cl⁻, pH 8, CHARMM36.
`{WT,G153V,S254M}/step5_input.pdb` (57,495 / 57,522 / 57,534 atoms).

## parameters/
GROMACS .mdp files:
- `step6.0_minimization.mdp`: steepest descent, 50,000 steps
- `step6.1`–`step6.6_equilibration.mdp`: 5 ns total with decreasing
  restraints (6.1–6.2 NVT, 6.3–6.6 NPT)
- `step7_production.mdp`: 100 ns per run; 10 runs joined = 1 μs

All steps: 303.15 K (v-rescale); NPT at 1 bar (C-rescale, semi-isotropic).
Frames saved every 100 ps; analysis used every 10th frame (1 ns, 1,001 frames).

## analysis/
`md_analysis.ipynb`: analysis of the three replicates (mean ± SD)
for Figs 5B, 6, 7, 8, 10 and S11–S18, using MDAnalysis and
GROMACS output. It reads the processed trajectories and GROMACS output
files, which are not included here. Pocket volume (Fig 5A, ParKVFinder) and hydrogen
bonds (Fig 9) were calculated separately; BLA (Fig 11) is in `qmmm/bla/`.

Trajectories are not included because of their size (available on request).
