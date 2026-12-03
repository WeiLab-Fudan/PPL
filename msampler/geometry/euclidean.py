"""
Euclidean Geometry
===================

Standard Euclidean geometry for Cartesian coordinate systems.

Used for:
- DW4: 4 particles in 2D
- General 2D/3D multi-particle Cartesian systems
"""
import torch
from torch import Tensor

from .base import Geometry


class EuclideanGeometry(Geometry):
    """
    Euclidean geometry operations.

    All operations are standard linear algebra in R^d.
    """

    def interpolate(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """
        Linear interpolation: x_t = (1 - t) * x_0 + t * x_1

        Args:
            x0: [batch, dim] starting point (t=0)
            x1: [batch, dim] ending point (t=1)
            t: [batch] or [batch, 1] time in [0, 1]

        Returns:
            x_t: [batch, dim] interpolated point
        """
        # Ensure t has correct shape for broadcasting
        if t.dim() == 1:
            t = t.unsqueeze(-1)  # [batch, 1]

        return (1 - t) * x0 + t * x1

    def target_velocity(self, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Constant velocity: v = x_1 - x_0

        This velocity moves x_0 to x_1 in unit time.

        Args:
            x0: [batch, dim] starting point
            x1: [batch, dim] ending point

        Returns:
            v: [batch, dim] target velocity
        """
        return x1 - x0

    def step(self, x: Tensor, v: Tensor, dt: float) -> Tensor:
        """
        Euler step: x_new = x + v * dt

        Args:
            x: [batch, dim] current position
            v: [batch, dim] velocity
            dt: time step

        Returns:
            x_new: [batch, dim] new position
        """
        return x + v * dt

    def distance(self, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Euclidean L2 distance.

        Args:
            x0: [batch, dim] first points
            x1: [batch, dim] second points

        Returns:
            d: [batch] Euclidean distances
        """
        return torch.norm(x1 - x0, dim=-1)

    def remove_com(self, x: Tensor, n_particles: int, spatial_dim: int) -> Tensor:
        """
        Remove center of mass from positions.

        Useful for translation-invariant systems.

        Args:
            x: [batch, dim] positions (dim = n_particles * spatial_dim)
            n_particles: number of particles
            spatial_dim: spatial dimension per particle

        Returns:
            x_centered: [batch, dim] COM-removed positions
        """
        # Reshape to [batch, n_particles, spatial_dim]
        batch_size = x.shape[0]
        x_reshaped = x.reshape(batch_size, n_particles, spatial_dim)

        # Compute and remove COM
        com = x_reshaped.mean(dim=1, keepdim=True)
        x_centered = x_reshaped - com

        # Flatten back
        return x_centered.reshape(batch_size, -1)


# Random rotation utilities for data augmentation (Cartesian systems only)

def random_rotation_se2(x: Tensor, n_particles: int = None) -> Tensor:
    """
    Apply random SE(2) rotation to 2D Cartesian coordinates.

    For systems with translational and rotational invariance (e.g., DW4).
    Rotation is applied around the center of mass.

    Args:
        x: [batch, dim] coordinates (dim = n_particles * 2)
        n_particles: number of particles (auto-detected if None)

    Returns:
        x_rot: [batch, dim] randomly rotated coordinates
    """
    batch_size = x.shape[0]
    dim = x.shape[1]

    # Auto-detect n_particles
    if n_particles is None:
        n_particles = dim // 2
        if dim % 2 != 0:
            raise ValueError(f"Dimension {dim} not divisible by 2 for SE(2)")

    # Reshape to [batch, n_particles, 2]
    x_reshaped = x.reshape(batch_size, n_particles, 2)

    # Sample random rotation angles (one per sample in batch)
    theta = torch.rand(batch_size, device=x.device) * 2 * torch.pi  # [batch]

    # Build rotation matrices [batch, 2, 2]
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)
    R = torch.stack([
        torch.stack([cos_theta, -sin_theta], dim=-1),
        torch.stack([sin_theta, cos_theta], dim=-1)
    ], dim=1)  # [batch, 2, 2]

    # Apply rotation: x_rot = x @ R^T  (Einstein notation: batch,particle,spatial @ batch,spatial,spatial)
    x_rot = torch.einsum('bni,bji->bnj', x_reshaped, R)  # [batch, n_particles, 2]

    # Flatten back
    return x_rot.reshape(batch_size, -1)


def random_rotation_se3(x: Tensor, n_particles: int = None) -> Tensor:
    """
    Apply random SE(3) rotation to 3D Cartesian coordinates.

    For systems with translational and rotational invariance in 3D.
    Rotation is uniformly sampled from SO(3) and applied around the center of mass.

    Args:
        x: [batch, dim] coordinates (dim = n_particles * 3)
        n_particles: number of particles (auto-detected if None)

    Returns:
        x_rot: [batch, dim] randomly rotated coordinates
    """
    batch_size = x.shape[0]
    dim = x.shape[1]

    # Auto-detect n_particles
    if n_particles is None:
        n_particles = dim // 3
        if dim % 3 != 0:
            raise ValueError(f"Dimension {dim} not divisible by 3 for SE(3)")

    # Reshape to [batch, n_particles, 3]
    x_reshaped = x.reshape(batch_size, n_particles, 3)

    # Sample uniformly from SO(3) using unit quaternions
    # Reference: http://planning.cs.uiuc.edu/node198.html
    u = torch.rand(batch_size, 3, device=x.device)
    q = torch.stack([
        torch.sqrt(1 - u[:, 0]) * torch.sin(2 * torch.pi * u[:, 1]),
        torch.sqrt(1 - u[:, 0]) * torch.cos(2 * torch.pi * u[:, 1]),
        torch.sqrt(u[:, 0]) * torch.sin(2 * torch.pi * u[:, 2]),
        torch.sqrt(u[:, 0]) * torch.cos(2 * torch.pi * u[:, 2]),
    ], dim=-1)  # [batch, 4] - unit quaternions

    # Convert quaternion to rotation matrix
    # https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation#Quaternion-derived_rotation_matrix
    w, x_q, y_q, z_q = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = torch.stack([
        torch.stack([1 - 2*(y_q**2 + z_q**2), 2*(x_q*y_q - w*z_q), 2*(x_q*z_q + w*y_q)], dim=-1),
        torch.stack([2*(x_q*y_q + w*z_q), 1 - 2*(x_q**2 + z_q**2), 2*(y_q*z_q - w*x_q)], dim=-1),
        torch.stack([2*(x_q*z_q - w*y_q), 2*(y_q*z_q + w*x_q), 1 - 2*(x_q**2 + y_q**2)], dim=-1),
    ], dim=1)  # [batch, 3, 3]

    # Apply rotation: x_rot = x @ R^T
    x_rot = torch.einsum('bni,bji->bnj', x_reshaped, R)  # [batch, n_particles, 3]

    # Flatten back
    return x_rot.reshape(batch_size, -1)
