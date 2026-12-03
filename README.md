# PPL: High-Fidelity Boltzmann Sampling via Physical Prior Lifted Continuous GFlowNets

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-0b6bcb)](https://weilab-fudan.github.io/PPL/)
[![Venue](https://img.shields.io/badge/NeurIPS%202026-Main%20Track-1f6feb)](https://neurips.cc/virtual/2026/poster/154030)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **High-Fidelity Boltzmann Sampling via Physical Prior Lifted Continuous GFlowNets** (NeurIPS 2026).

- **Project Website**: https://weilab-fudan.github.io/PPL/
- **Paper PDF**: [`docs/assets/paper/PPL_NeurIPS2026.pdf`](docs/assets/paper/PPL_NeurIPS2026.pdf)
- **Explainer Video (1080p EN)**: [`docs/assets/video/PPL_Gemini_1080p_EN.mp4`](docs/assets/video/PPL_Gemini_1080p_EN.mp4)
- **Conference Poster (V17 PDF)**: [`docs/assets/poster/PPL_NeurIPS2026_poster_v17.pdf`](docs/assets/poster/PPL_NeurIPS2026_poster_v17.pdf)

---

## Overview

Sampling unnormalized Boltzmann densities $\pi(x) \propto \exp[-\beta E(x)]$ across separated metastable basins is challenging: classical MCMC mixes slowly across high energy barriers, while standard continuous GFlowNets trained with on-policy rollouts suffer from severe non-stationarity.

**Physical Prior Lifted Continuous GFlowNets (PPL)** decouple exploration from generative modeling in three stages:

1. **Stage 1 (`remd`)**: Collect exploratory configurations from a tractable physical prior (e.g., high-temperature Replica-Exchange MD / Parallel Tempering at $T_{\text{prior}} > T_{\text{target}}$) along with target-temperature cache statistics.
2. **Stage 2 (`teacher`)**: Learn and **freeze** a Flow-Matching reference map $R_\theta$ bridging the physical prior $\pi_{\text{ref}}$ to the target manifold.
3. **Stage 3 (`rwtb`)**: Train the standalone continuous GFlowNet generator $G_\phi$ and log partition estimate $\log Z$ using **Reference-Weighted Trajectory Balance (RWTB)**, correcting reference proposal bias via importance weights $\omega_\theta$ computed along the frozen map $R_\theta$.
4. **Inference (`eval`)**: Discard $R_\theta$ and draw i.i.d. Boltzmann samples directly through a single ODE integration of $G_\phi$.

---

## Code Release Status

| Benchmark System | Dimension | Coordinates & Architecture | Status | Code & Data Paths |
|---|---:|---|---|---|
| **DW-4** (Double-Well) | $d=8$ | Cartesian · High-Temp REMD ($T_{\text{prior}}=20 \to T_{\text{target}}=1$) + EGNN | Released | [`msampler/configs/dw4.py`](msampler/configs/dw4.py), [`msampler/systems/dw4.py`](msampler/systems/dw4.py), [`data/dw4/download.sh`](data/dw4/download.sh) |
| **Alanine Dipeptide (ADP)** | $d=60 / 79$ | Internal (`bgflow`, AMBER99SB-ILDN + OBC2) · High-Temp REMD ($600\,\text{K} \to 300\,\text{K}$) + VelocityNet | Released | [`msampler/configs/adp.py`](msampler/configs/adp.py), [`msampler/systems/adp.py`](msampler/systems/adp.py), [`data/adp/`](data/adp/README.md) |
| **LJ-13** | $d=39$ | Cartesian · EGNN | Coming Soon | — |
| **LJ-55** | $d=165$ | Cartesian · EGNN | Coming Soon | — |
| **Chignolin** | $d=267$ | Internal (`bgflow`) + VelocityNet | Coming Soon | — |

---

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

This installs the core package (`msampler`), console scripts (`msampler-train`, `msampler-eval`), PyTorch, `accelerate`, `tyro`, `POT`, and core utilities required for **DW-4**.

### Additional Dependencies for Alanine Dipeptide (ADP)

ADP internal-coordinate transforms and AMBER99SB-ILDN + OBC2 implicit-solvent energies require **OpenMM**, **openmmtools**, and **bgflow**:

```bash
pip install "openmm>=8.0.0" openmmtools MDAnalysis
# bgflow is not on PyPI; install from its public repository:
pip install "git+https://github.com/noegroup/bgflow.git"
```

---

## Reproduction Guide

Both `python -m msampler.train` / `python -m msampler.eval` and the installed console entry points `msampler-train` / `msampler-eval` are equivalent. Multi-GPU training is supported via Hugging Face Accelerate (`accelerate launch -m msampler.train ...`).

### 1. DW-4 ($d=8$, 4 particles in 2D)

1. **Download ground-truth test split** (10,000 test configurations from DEM -> `data/dw4/gt/test_split_DW4.npy`) and generate the REMD cache:

```bash
bash data/dw4/download.sh
python -m msampler.train --system.name dw4 --stage remd
```

2. **Stage 2 — Train frozen reference map $R_\theta$ (`teacher`)**:

```bash
python -m msampler.train --system.name dw4 --stage teacher
```

*(Default DW-4 teacher settings in [`msampler/configs/dw4.py`](msampler/configs/dw4.py): SE(3)/SE(2)-equivariant `egnn`, `hidden_dim=256`, `n_layers=4`, `n_epochs=1000`, `batch_size=2048`, `lr=5e-4`, `ema_decay=0.9997`.)*

3. **Stage 3 — Train continuous GFlowNet $G_\phi$ via RWTB (`rwtb`)**:

```bash
python -m msampler.train --system.name dw4 --stage rwtb \
  --data.teacher-path runs/<RUN_DIR>/teacher/teacher_best.pt \
  --rwtb.n-epochs 500 \
  --rwtb.batch-size 256 \
  --rwtb.lr 1e-6 \
  --rwtb.proposal-type high_temp_boltzmann \
  --rwtb.final-base-type high_temp_boltzmann
```

*(To run Stages 1 -> 2 -> 3 in a single command, pass `--stage all`.)*

4. **Evaluate DW-4** (geometric $W_2$, energy $W_2$, interatomic $W_2$ over 2,000 generated samples):

```bash
python -m msampler.eval --system dw4 \
  --checkpoint runs/<RUN_DIR>/rwtb/rwtb_best.pt
```

---

### 2. Alanine Dipeptide (ADP, $d=60$ IC / $d=79$ sin-cos IC)

1. **Generate OpenMM REMD cache & normalizers** ($T_{\text{target}}=300\,\text{K}$, $T_{\text{prior}}=600\,\text{K}$):

```bash
python -m msampler.train --system.name adp --stage remd
```

*(Optional ground-truth reference: place `Ala2TSF300.npy` in `data/adp/gt/` or supply `--gt-path` during evaluation; see [`data/adp/README.md`](data/adp/README.md).)*

2. **Stage 2 — Train reference map $R_\theta$ (`teacher`)**:

```bash
python -m msampler.train --system.name adp --stage teacher
```

*(Defaults to 79D sin/cos torsion encoding with `hidden_dim=512`, `n_layers=6`. To train directly in 60D raw internal coordinates with a smaller MLP, pass `--no-system.use-sincos-torsion --system.hidden-dim 256 --system.n-layers 3` [or `--system.no-use-sincos-torsion` depending on `tyro` version].)*

3. **Stage 3 — Train RWTB generator $G_\phi$ (`rwtb`)**:

```bash
python -m msampler.train --system.name adp --stage rwtb \
  --data.teacher-path runs/<RUN_DIR>/teacher/teacher_best.pt \
  --rwtb.energy-units reduced_at_target \
  --rwtb.proposal-type high_temp_boltzmann \
  --rwtb.final-base-type high_temp_boltzmann
```

*(Passing `--rwtb.energy-units reduced_at_target` converts OpenMM's $k_B T_{\text{target}}$-reduced kJ/mol values cleanly to the dimensionless temperature-scaled potential across temperatures.)*

4. **Evaluate ADP** (marginal dihedral KL across $\phi, \psi, \gamma_1, \gamma_2, \gamma_3$ and Ramachandran $(\phi, \psi)$ $W_2$):

```bash
python -m msampler.eval --system adp \
  --checkpoint runs/<RUN_DIR>/rwtb/rwtb_best.pt \
  --asbs-align
```

*(`--asbs-align` follows the standard 10M-sample KL / 10k-sample $W_2$ protocol without clash rejection; omit `--asbs-align` for quick diagnostics with energy & clash statistics.)*

---

## Repository Structure

```text
.
├── data/
│   ├── adp/
│   │   ├── README.md                  # ADP structure & ground-truth instructions
│   │   └── adp.pdb                    # 22-atom Alanine Dipeptide topology
│   └── dw4/
│       └── download.sh                # Downloads DW-4 DEM test split
├── docs/                              # GitHub Pages project website
│   ├── index.html
│   ├── style.css
│   └── assets/                        # Paper PDF, poster PDF/preview, video, figures
├── msampler/
│   ├── configs/                       # Base, DW-4, and ADP configurations
│   ├── geometry/                      # Internal coordinates, normalizers, alignment
│   ├── networks/                      # VelocityNet (MLP) & SE(n)-equivariant EGNN
│   ├── ode/                           # ODE integrators & Hutchinson divergence
│   ├── sampling/                      # REMD (PyTorch & OpenMM) + PT prior utilities
│   ├── systems/                       # DW4System & ADPSystem definitions
│   ├── trainers/                      # Teacher (FM), Student (TB), and RWTB trainers
│   ├── tests/                         # Unit tests
│   ├── eval.py                        # Evaluation CLI (msampler-eval)
│   └── train.py                       # Training CLI (msampler-train)
├── LICENSE                            # MIT License
├── pyproject.toml
└── requirements.txt
```

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{tian2026ppl,
  title     = {High-Fidelity Boltzmann Sampling via Physical Prior Lifted Continuous GFlowNets},
  author    = {Tian, Xizhi and Deng, Wenhao and Hui, Haojia and Chen, Hang and Wei, Long},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/poster/154030}
}
```

### Acknowledgement

This research is supported by Grant `JIH2325037Y` from Fudan University. Computations were performed using the CFFF platform of Fudan University.
