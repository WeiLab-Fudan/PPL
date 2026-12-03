"""
DW4 System
===========

4-particle double-well system in 2D.
Total dimension: 8 (4 particles × 2D)
"""
import torch
import numpy as np
from pathlib import Path
from typing import Callable, Optional

from .cartesian import CartesianSystem
from ..utils import get_project_root


class DW4System(CartesianSystem):
    """
    4-particle Double-Well system.

    Energy: pairwise double-well potential (ASBS formula)
        E(d) = a * (d - offset)^4 + b * (d - offset)^2 + c

    where d is the distance between particle pairs (6 pairs for 4 particles).
    Default: a=0.9, b=-4, c=0, offset=4 (matches ASBS exactly).
    """

    name = 'dw4'

    def get_energy_fn(self, soft_core: bool = False) -> Callable:
        """
        Create DW4 energy function.

        Args:
            soft_core: Use soft-core distances to avoid gradient explosion

        Returns:
            energy_fn: [batch, 8] -> [batch]
        """
        cfg = self.config

        # DW4 parameters (ASBS compatible)
        a = cfg.dw_a
        b = cfg.dw_b
        c = getattr(cfg, 'dw_c', 0.0)  # ASBS default: 0
        offset = cfg.dw_offset
        n_particles = cfg.n_particles
        spatial_dim = cfg.spatial_dim

        # Soft-core parameter
        alpha = 0.5 if soft_core else 0.0

        def energy_fn(x: torch.Tensor) -> torch.Tensor:
            """
            Compute DW4 energy.

            Args:
                x: [batch, 8] positions (4 particles × 2D)

            Returns:
                energies: [batch]
            """
            # Reshape to [batch, n_particles, spatial_dim]
            x = x.reshape(-1, n_particles, spatial_dim)

            # Compute all pairwise distances
            # diff: [batch, n_particles, n_particles, spatial_dim]
            diff = x[:, :, None, :] - x[:, None, :, :]

            # r_squared: [batch, n_particles, n_particles]
            r_squared = torch.sum(diff ** 2, dim=-1)

            if soft_core:
                distances = torch.sqrt(r_squared + alpha ** 2)
            else:
                distances = torch.sqrt(r_squared + 1e-8)

            # Extract upper triangular (6 pairs for 4 particles)
            mask = torch.triu(
                torch.ones((n_particles, n_particles), device=x.device),
                diagonal=1
            ) == 1
            distances = distances[:, mask]  # [batch, 6]

            # Double-well potential (ASBS formula)
            # E = a*(d-offset)^4 + b*(d-offset)^2 + c
            d_shifted = distances - offset
            energies = a * d_shifted ** 4 + b * d_shifted ** 2 + c

            # Sum over all pairs
            return energies.sum(dim=-1)  # [batch]

        return energy_fn

    def get_gt_path(self) -> Path:
        """Get path to DW4 ground truth samples.

        GT location: data/dw4/gt/test_split_DW4.npy

        Returns:
            Path to GT file (may not exist if not downloaded)
        """
        return get_project_root() / "data" / "dw4" / "gt" / "test_split_DW4.npy"

    def load_gt_samples(self) -> Optional[torch.Tensor]:
        """Load DW4 ground truth samples if available.

        Returns:
            GT samples [N, 8] or None if not found
        """
        gt_path = self.get_gt_path()
        if not gt_path.exists():
            print(f"GT not found: {gt_path}")
            print("Run: bash data/dw4/download.sh")
            return None

        print(f"Loading GT from {gt_path}")
        gt = np.load(gt_path)
        return torch.from_numpy(gt).float()
