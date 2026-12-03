"""
Internal Coordinate Domain Utilities
====================================

Helper utilities for keeping bgflow-style internal coordinates in a valid range.

In this project, ADP internal coordinates are produced by
`bgflow.GlobalInternalCoordinateTransformation(normalize_angles=True)`, which uses:
- bonds: positive (nm)
- angles: in [0, 1] (corresponds to [0, pi])
- torsions: in [0, 1] with periodicity (corresponds to [-pi, pi])

Neural ODE sampling in normalized space can yield out-of-domain values after denormalization.
Projecting them back prevents invalid IC→XYZ reconstructions and catastrophic energies.
"""

from __future__ import annotations

import torch


def project_bgflow_ic_60d(
    ic: torch.Tensor,
    *,
    n_bonds: int = 21,
    n_angles: int = 20,
    n_torsions: int = 19,
    normalize_angles: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Project a [B,60] IC tensor into bgflow's expected domain.

    This function is intentionally pure (no bgflow dependency).
    """
    if ic.dim() != 2 or ic.shape[-1] != (n_bonds + n_angles + n_torsions):
        return ic

    bonds = ic[:, :n_bonds]
    angles = ic[:, n_bonds : n_bonds + n_angles]
    torsions = ic[:, n_bonds + n_angles :]

    bonds = torch.clamp(bonds, min=eps)

    if normalize_angles:
        angles = torch.clamp(angles, min=eps, max=1.0 - eps)
        torsions = torch.remainder(torsions, 1.0)
        torsions = torch.clamp(torsions, min=eps, max=1.0 - eps)
    else:
        angles = torch.clamp(angles, min=eps, max=torch.pi - eps)
        torsions = torch.remainder(torsions + torch.pi, 2 * torch.pi) - torch.pi

    return torch.cat([bonds, angles, torsions], dim=-1)

