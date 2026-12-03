# Alanine Dipeptide (ADP) Data

- `adp.pdb`: Topology and reference geometry for 22-atom Alanine Dipeptide in implicit solvent (AMBER99SB-ILDN / OBC2).
- `gt/Ala2TSF300.npy` (or `gt/adp_coords.pt`): Ground-truth Cartesian trajectory coordinates (`[N, 22, 3]` or `[N, 66]` in nm at 300 K, matching the `Ala2TSF300` Boltzmann Generator benchmark protocol) placed under `data/adp/gt/` for evaluation (`msampler-eval --system adp`).

Large trajectory files (`*.npy`, `*.pt`) are excluded from version control via `.gitignore`.
