"""
Internal Coordinate Geometry for Alanine Dipeptide
===================================================

Provides coordinate transformation between:
- 66D Cartesian (22 atoms × 3)
- 60D Internal Coordinates (21 bonds + 20 angles + 19 torsions)

Uses bgflow.GlobalInternalCoordinateTransformation for the actual transform.

The global rotation/translation (6 DoF) is stored as a reference frame
from the first sample seen, enabling reconstruction from IC space.
"""

import torch
import torch.nn as nn
from torch import Tensor
import numpy as np
import math

from .base import Geometry


class TorsionEncoder:
    """
    Encode torsion angles using sin/cos representation.

    Converts between:
    - Raw IC: [batch, 60] = bonds(21) + angles(20) + torsions(19)
    - Encoded IC: [batch, 79] = bonds(21) + angles(20) + sin(38) + cos(38)

    This properly handles the periodic nature of torsion angles by mapping
    them to points on a circle, where Euclidean distance approximates
    circular distance.

    With bgflow's normalize_angles=True, torsions are in [0, 1] (mapping [-π, π]).
    We encode as: (sin(2π * θ), cos(2π * θ))

    Attributes:
        n_bonds: Number of bond features (21)
        n_angles: Number of angle features (20)
        n_torsions: Number of torsion angles (19)
        raw_dim: Original IC dimension (60)
        encoded_dim: Encoded IC dimension (79)
    """

    def __init__(self, n_bonds: int = 21, n_angles: int = 20, n_torsions: int = 19):
        self.n_bonds = n_bonds
        self.n_angles = n_angles
        self.n_torsions = n_torsions

        self.raw_dim = n_bonds + n_angles + n_torsions  # 60
        self.encoded_dim = n_bonds + n_angles + 2 * n_torsions  # 79

        # Indices for splitting
        self._bond_end = n_bonds
        self._angle_end = n_bonds + n_angles
        self._torsion_end = n_bonds + n_angles + n_torsions

    def encode(self, ic: Tensor) -> Tensor:
        """
        Encode raw IC to sin/cos representation.

        Args:
            ic: [batch, 60] raw Internal Coordinates
                - [:, 0:21]: bonds
                - [:, 21:41]: angles
                - [:, 41:60]: torsions (in [0, 1] from bgflow)

        Returns:
            encoded: [batch, 79] encoded IC
                - [:, 0:21]: bonds (unchanged)
                - [:, 21:41]: angles (unchanged)
                - [:, 41:60]: sin(2π * torsions)
                - [:, 60:79]: cos(2π * torsions)
        """
        bonds = ic[:, :self._bond_end]
        angles = ic[:, self._bond_end:self._angle_end]
        torsions = ic[:, self._angle_end:self._torsion_end]

        # Convert torsions [0, 1] to radians [0, 2π] for sin/cos
        theta = 2 * math.pi * torsions
        sin_t = torch.sin(theta)
        cos_t = torch.cos(theta)

        return torch.cat([bonds, angles, sin_t, cos_t], dim=-1)

    def decode(self, encoded: Tensor) -> Tensor:
        """
        Decode sin/cos representation back to raw IC.

        Args:
            encoded: [batch, 79] encoded IC
                - [:, 0:21]: bonds
                - [:, 21:41]: angles
                - [:, 41:60]: sin values
                - [:, 60:79]: cos values

        Returns:
            ic: [batch, 60] raw Internal Coordinates
                - [:, 0:21]: bonds
                - [:, 21:41]: angles
                - [:, 41:60]: torsions (in [0, 1])
        """
        bonds = encoded[:, :self._bond_end]
        angles = encoded[:, self._bond_end:self._angle_end]
        sin_t = encoded[:, self._angle_end:self._angle_end + self.n_torsions]
        cos_t = encoded[:, self._angle_end + self.n_torsions:]

        # atan2 returns angle in [-π, π], convert to [0, 1]
        theta = torch.atan2(sin_t, cos_t)  # [-π, π]
        torsions = (theta / (2 * math.pi)) % 1.0  # [0, 1]

        return torch.cat([bonds, angles, torsions], dim=-1)


# ADP Z-matrix from bgmol (22 atoms)
DEFAULT_Z_MATRIX = np.array([
    [0, 1, 4, 6], [1, 4, 6, 8], [2, 1, 4, 0], [3, 1, 4, 0],
    [4, 6, 8, 14], [5, 4, 6, 8], [7, 6, 8, 4], [11, 10, 8, 6],
    [12, 10, 8, 11], [13, 10, 8, 11], [15, 14, 8, 16], [16, 14, 8, 6],
    [17, 16, 14, 15], [18, 16, 14, 8], [19, 18, 16, 14],
    [20, 18, 16, 19], [21, 18, 16, 19]
])

DEFAULT_GLOBAL_Z_MATRIX = np.vstack([
    DEFAULT_Z_MATRIX,
    np.array([
        [9, 8, 6, 14],
        [10, 8, 14, 6],
        [6, 8, 14, -1],
        [8, 14, -1, -1],
        [14, -1, -1, -1]
    ])
])


class InternalCoordinateGeometry(Geometry):
    """
    Geometry for 60D Internal Coordinates using bgflow.

    Converts between:
    - Cartesian: [batch, 22, 3] or [batch, 66]
    - Internal: [batch, 60] = [bonds(21) | angles(20) | torsions(19)]

    The global reference frame (origin + rotation, 6 DoF) is stored from
    a reference structure to enable reconstruction from IC to XYZ.

    Attributes:
        n_bonds: Number of bond distances (21)
        n_angles: Number of bond angles (20)
        n_torsions: Number of torsion angles (19)
        dim: Total IC dimension (60)
    """

    def __init__(self, z_matrix=None, device='cuda', normalize_angles=True):
        """
        Initialize the IC geometry.

        Args:
            z_matrix: Z-matrix definition [n_atoms, 4]. If None, uses ADP default.
            device: Device for tensors
            normalize_angles: Whether to normalize angles in bgflow transform
        """
        if z_matrix is None:
            z_matrix = DEFAULT_GLOBAL_Z_MATRIX

        # bgflow pulls in many submodules; some optional stacks (openmmtools/pymbar/jax) can
        # significantly slow startup and produce noisy warnings, but are not needed here.
        from ..compat.block_imports import block_optional_deps
        block_optional_deps(
            prefixes=("openmmtools", "pymbar", "jax", "jaxlib", "jax_cuda12_plugin"),
            reason="IC transform only; avoid bgflow optional deps that can stall ADP runs.",
        )

        import bgflow

        self.normalize_angles = normalize_angles
        self._boundary_eps = 1e-6

        self.transform = bgflow.GlobalInternalCoordinateTransformation(
            z_matrix=z_matrix,
            normalize_angles=normalize_angles
        )
        self.device = device

        # IC dimensions
        self.n_bonds = 21
        self.n_angles = 20
        self.n_torsions = 19
        self.dim = self.n_bonds + self.n_angles + self.n_torsions  # 60

        # Reference frame for reconstruction (set by first cartesian_to_ic call)
        self._ref_origin = None
        self._ref_rotation = None

    def set_reference_frame(self, xyz: Tensor):
        """
        Set the reference frame from a Cartesian structure.

        This stores the global origin and rotation that will be used
        when reconstructing Cartesian coordinates from IC.

        Args:
            xyz: [batch, 22, 3] or [batch, 66] reference structure
        """
        xyz_flat = xyz.reshape(-1, 66).float()
        _, _, _, origin, rotation, _ = self.transform.forward(xyz_flat)
        # Store mean reference frame as constants.
        #
        # NOTE: bgflow's IC transform can create autograd graphs even when xyz does
        # not require gradients (it may internally use autograd for log-det terms).
        # If we keep those graphs on the cached reference tensors, later training
        # can hit "Trying to backward through the graph a second time" because the
        # cached tensors would carry a stale graph across steps/iterations.
        self._ref_origin = origin.mean(dim=0, keepdim=True).detach()  # [1, 1, 3]
        self._ref_rotation = rotation.mean(dim=0, keepdim=True).detach()  # [1, 3]

    def cartesian_to_ic(self, xyz: Tensor) -> tuple[Tensor, Tensor]:
        """
        Convert Cartesian to Internal Coordinates.

        Args:
            xyz: [batch, 22, 3] or [batch, 66] Cartesian coordinates

        Returns:
            ic: [batch, 60] Internal coordinates (bonds | angles | torsions)
            log_det: [batch] Log determinant of the Jacobian
        """
        xyz_flat = xyz.reshape(-1, 66).float()
        bonds, angles, torsions, origin, rotation, log_det = self.transform.forward(xyz_flat)

        # Store reference frame if not set
        if self._ref_origin is None:
            self._ref_origin = origin.mean(dim=0, keepdim=True).detach()
            self._ref_rotation = rotation.mean(dim=0, keepdim=True).detach()

        # Concatenate IC components
        ic = torch.cat([bonds, angles, torsions], dim=-1)  # [batch, 60]

        return ic, log_det.squeeze(-1)

    def _project_ic_to_domain(self, ic: Tensor) -> Tensor:
        """
        Project IC values into the domain expected by bgflow.

        With `normalize_angles=True` (the default used in this project), bgflow represents:
        - bond lengths in nm (positive)
        - angles in [0, 1] (corresponding to [0, pi])
        - torsions in [0, 1] with periodicity (corresponding to [-pi, pi])

        During FM ODE integration in normalized space, denormalization can produce out-of-domain
        IC values (especially torsions). Feeding those into the inverse transform can yield invalid
        Cartesian structures and huge OpenMM energies.
        """
        if ic.dim() != 2 or ic.shape[-1] != self.dim:
            return ic

        bonds = ic[:, :self.n_bonds]
        angles = ic[:, self.n_bonds:self.n_bonds + self.n_angles]
        torsions = ic[:, self.n_bonds + self.n_angles:]

        eps = self._boundary_eps

        # Bonds must be strictly positive.
        bonds = torch.clamp(bonds, min=eps)

        if self.normalize_angles:
            # Keep angles away from exact boundaries to satisfy bgflow's boundary enforcement.
            angles = torch.clamp(angles, min=eps, max=1.0 - eps)

            # Wrap torsions to [0,1) then keep away from exact boundaries.
            torsions = torch.remainder(torsions, 1.0)
            torsions = torch.clamp(torsions, min=eps, max=1.0 - eps)
        else:
            angles = torch.clamp(angles, min=eps, max=torch.pi - eps)
            torsions = torch.remainder(torsions + torch.pi, 2 * torch.pi) - torch.pi

        return torch.cat([bonds, angles, torsions], dim=-1)

    def ic_to_cartesian(self, ic: Tensor) -> tuple[Tensor, Tensor]:
        """
        Convert Internal Coordinates to Cartesian.

        Uses the stored reference frame for global position/orientation.

        Args:
            ic: [batch, 60] Internal coordinates

        Returns:
            xyz: [batch, 22, 3] Cartesian coordinates
            log_det: [batch] Log determinant of the inverse Jacobian
        """
        if self._ref_origin is None:
            raise RuntimeError(
                "Reference frame not set. Call set_reference_frame() or "
                "cartesian_to_ic() first to establish the global frame."
            )

        batch_size = ic.shape[0]

        ic = self._project_ic_to_domain(ic)

        # Split IC into components
        bonds = ic[:, :self.n_bonds]
        angles = ic[:, self.n_bonds:self.n_bonds + self.n_angles]
        torsions = ic[:, self.n_bonds + self.n_angles:]

        # Expand reference frame to batch size
        origin = self._ref_origin.expand(batch_size, -1, -1).to(ic.device)
        rotation = self._ref_rotation.expand(batch_size, -1).to(ic.device)

        # Inverse transform
        xyz_flat, log_det = self.transform._inverse(
            bonds.float(), angles.float(), torsions.float(),
            origin.float(), rotation.float()
        )

        return xyz_flat.reshape(-1, 22, 3), log_det.squeeze(-1)

    # ========== Geometry Interface ==========

    def interpolate(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """
        Linear interpolation in IC space.

        For internal coordinates, we use simple linear interpolation.
        Note: angles are assumed to be unwrapped/normalized.

        Args:
            x0: [batch, 60] starting IC
            x1: [batch, 60] ending IC
            t: [batch] or [batch, 1] time in [0, 1]

        Returns:
            x_t: [batch, 60] interpolated IC
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        return (1 - t) * x0 + t * x1

    def target_velocity(self, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Target velocity for flow matching: v = x1 - x0.

        Args:
            x0: [batch, 60] starting IC
            x1: [batch, 60] ending IC

        Returns:
            v: [batch, 60] target velocity
        """
        return x1 - x0

    def step(self, x: Tensor, v: Tensor, dt: float) -> Tensor:
        """
        Euler step in IC space: x_new = x + v * dt.

        Args:
            x: [batch, 60] current IC
            v: [batch, 60] velocity
            dt: time step

        Returns:
            x_new: [batch, 60] new IC
        """
        return x + v * dt

    def distance(self, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Euclidean distance in IC space.

        Args:
            x0: [batch, 60] first IC
            x1: [batch, 60] second IC

        Returns:
            d: [batch] distances
        """
        return torch.norm(x1 - x0, dim=-1)
