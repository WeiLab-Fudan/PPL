"""
OT Pairing Utilities
=====================

Optimal Transport pairing for flow matching training.

Usage:
    from msampler.ode import compute_global_ot_pairing
    indices = compute_global_ot_pairing(x_0, x_1)
    x_1_paired = x_1[indices]
"""
import torch
import numpy as np
from typing import Optional


def compute_global_ot_pairing(x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
    """
    Compute global optimal transport pairing using POT library.

    This is designed to be called ONCE before training, not per-batch.
    Uses exact EMD solution which is slower but more accurate.

    Args:
        x_0: [N, D] source samples (GT/target)
        x_1: [N, D] target samples (Prior)

    Returns:
        indices: [N] index mapping where x_1[indices[i]] pairs with x_0[i]
    """
    try:
        import ot
    except ImportError:
        raise ImportError("POT required for OT pairing. Install: pip install POT")

    n = len(x_0)
    device = x_0.device

    print(f"Computing global OT pairing for {n} samples...")

    # Compute cost matrix (squared Euclidean distance)
    # Do this on CPU for POT compatibility
    M = ot.dist(x_0.cpu().numpy(), x_1.cpu().numpy())

    # Uniform weights
    a = np.ones(n) / n
    b = np.ones(n) / n

    # Solve exact OT using EMD
    P = ot.emd(a, b, M)  # [N, N] transport plan

    # For each x_0[i], find x_1[j] with highest transport mass
    indices = P.argmax(axis=1)

    print(f"OT pairing computed.")

    return torch.tensor(indices, device=device, dtype=torch.long)


def compute_ot_pairing(x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
    """
    Compute optimal transport pairing using POT library.

    Args:
        x_0: [N, D] source samples (GT)
        x_1: [M, D] target samples (Prior)

    Returns:
        indices: [N] index mapping, x_1[indices[i]] pairs with x_0[i]
    """
    try:
        import ot

        # Cost matrix (squared Euclidean distance)
        M = ot.dist(x_0.cpu().numpy(), x_1.cpu().numpy())

        # Uniform weights
        a = np.ones(len(x_0)) / len(x_0)
        b = np.ones(len(x_1)) / len(x_1)

        # Solve OT (exact solution)
        P = ot.emd(a, b, M)  # [N, M] transport plan

        # For each x_0[i], find x_1[j] with highest transport mass
        indices = P.argmax(axis=1)

        return torch.tensor(indices, device=x_0.device, dtype=torch.long)

    except ImportError:
        print("Warning: POT not installed, using nearest neighbor pairing")
        return compute_nn_pairing(x_0, x_1)


def compute_nn_pairing(x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
    """
    Fallback: nearest neighbor pairing.

    Args:
        x_0: [N, D] source samples
        x_1: [M, D] target samples

    Returns:
        indices: [N] nearest neighbor indices
    """
    dist = torch.cdist(x_0, x_1)  # [N, M]
    indices = dist.argmin(dim=1)
    return indices


def compute_batch_ot_pairing(x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
    """
    Mini-batch OT pairing using nearest neighbor (fallback).

    NOTE: This is a legacy function. For training, use compute_global_ot_pairing()
    to precompute OT indices once, rather than calling this per-batch.

    Args:
        x_0: [N, D] source samples (GT)
        x_1: [M, D] target samples (Prior), M >= N

    Returns:
        indices: [N] nearest neighbor indices
    """
    # Simple nearest neighbor pairing (fast but not optimal)
    dist = torch.cdist(x_0, x_1)  # [N, M]
    indices = dist.argmin(dim=1)
    return indices


def augment_se2_paired(
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    n_particles: int = 4,
    p: float = 0.5,
) -> tuple:
    """
    Apply same random SE(2) rotation to paired samples.

    Args:
        x_0: [batch, dim] source samples
        x_1: [batch, dim] target samples
        n_particles: number of particles
        p: probability of applying augmentation

    Returns:
        x_0_aug, x_1_aug: augmented samples
    """
    batch_size = x_0.shape[0]
    device = x_0.device

    mask = torch.rand(batch_size, device=device) < p
    if not mask.any():
        return x_0, x_1

    # Random rotation angles
    theta = torch.zeros(batch_size, device=device)
    theta[mask] = torch.rand(mask.sum(), device=device) * 2 * np.pi

    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    # 2D rotation matrix [batch, 2, 2]
    R = torch.stack([
        torch.stack([cos_t, -sin_t], dim=-1),
        torch.stack([sin_t, cos_t], dim=-1),
    ], dim=-2)

    def rotate(x):
        x_reshape = x.reshape(batch_size, n_particles, 2)
        x_rotated = torch.einsum('bij,bpj->bpi', R, x_reshape)
        return x_rotated.reshape(batch_size, -1)

    return rotate(x_0), rotate(x_1)


def augment_se3_paired(
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    n_particles: int = 13,
    p: float = 0.5,
) -> tuple:
    """
    Apply same random SE(3) rotation to paired samples.

    For 3D multi-particle Cartesian systems.

    Args:
        x_0: [batch, dim] source samples (dim = n_particles * 3)
        x_1: [batch, dim] target samples
        n_particles: number of particles
        p: probability of applying augmentation

    Returns:
        x_0_aug, x_1_aug: augmented samples
    """
    batch_size = x_0.shape[0]
    device = x_0.device

    mask = torch.rand(batch_size, device=device) < p
    if not mask.any():
        return x_0, x_1

    # Sample uniformly from SO(3) using unit quaternions
    # Reference: http://planning.cs.uiuc.edu/node198.html
    u = torch.rand(batch_size, 3, device=device)
    q = torch.stack([
        torch.sqrt(1 - u[:, 0]) * torch.sin(2 * np.pi * u[:, 1]),
        torch.sqrt(1 - u[:, 0]) * torch.cos(2 * np.pi * u[:, 1]),
        torch.sqrt(u[:, 0]) * torch.sin(2 * np.pi * u[:, 2]),
        torch.sqrt(u[:, 0]) * torch.cos(2 * np.pi * u[:, 2]),
    ], dim=-1)  # [batch, 4]

    # Convert quaternion to rotation matrix
    w, x_q, y_q, z_q = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = torch.stack([
        torch.stack([1 - 2*(y_q**2 + z_q**2), 2*(x_q*y_q - w*z_q), 2*(x_q*z_q + w*y_q)], dim=-1),
        torch.stack([2*(x_q*y_q + w*z_q), 1 - 2*(x_q**2 + z_q**2), 2*(y_q*z_q - w*x_q)], dim=-1),
        torch.stack([2*(x_q*z_q - w*y_q), 2*(y_q*z_q + w*x_q), 1 - 2*(x_q**2 + y_q**2)], dim=-1),
    ], dim=1)  # [batch, 3, 3]

    # Only apply rotation to masked samples
    R_identity = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)
    R = torch.where(mask.view(-1, 1, 1), R, R_identity)

    def rotate(x):
        x_reshape = x.reshape(batch_size, n_particles, 3)
        x_rotated = torch.einsum('bij,bpj->bpi', R, x_reshape)
        return x_rotated.reshape(batch_size, -1)

    return rotate(x_0), rotate(x_1)
