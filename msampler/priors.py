"""
Prior Distributions for Molecular Sampling
===========================================

Implements prior distributions for Flow Matching on particle systems.

Two priors are provided:
1. CenteredGauss: Isotropic Gaussian with zero COM constraint
2. Harmonic: Non-isotropic Gaussian based on harmonic spring potential

Mathematical Background (Harmonic Prior):
-----------------------------------------
Consider n particles connected by springs. The potential energy is:

    U = 0.5 * Σ_{i<j} ||r_i - r_j||²

This can be written as a quadratic form:

    U = 0.5 * x^T R x

where R is the Hessian matrix. For fully-connected particles:
- Diagonal blocks: I (identity)
- Off-diagonal blocks: -0.5 * I

The equilibrium distribution is P(x) ∝ exp(-U) = N(0, R⁻¹).

To sample from this singular Gaussian (due to COM constraint):
1. Compute covariance Σ = R⁻¹
2. SVD decompose: Σ = A @ A^T where A = U @ sqrt(S)
3. Sample z ~ N(0, I) in reduced rank space
4. Transform: x = A @ z
5. Remove COM (numerical stability)

Reference: https://arxiv.org/pdf/2304.02198
"""

import math
import torch
from typing import Tuple, Optional


class CenteredGauss:
    """
    Isotropic Gaussian prior with zero center-of-mass constraint.

    Sampling:
        1. x ~ N(0, scale² * I)
        2. x = x - mean(x)  (remove COM)

    This is the simplest prior - particles are independent.
    """

    def __init__(
        self,
        n_particles: int,
        spatial_dim: int,
        scale: float = 1.0,
        device: str = 'cpu',
    ):
        """
        Args:
            n_particles: Number of particles
            spatial_dim: Spatial dimension (2 or 3)
            scale: Standard deviation of the Gaussian
            device: Torch device
        """
        self.n_particles = n_particles
        self.spatial_dim = spatial_dim
        self.dim = n_particles * spatial_dim
        self.scale = scale
        self.device = device
        self.name = 'centered_gauss'

    def sample(self, n_samples: int) -> torch.Tensor:
        """
        Sample from centered isotropic Gaussian.

        Args:
            n_samples: Number of samples to generate

        Returns:
            samples: [n_samples, dim] with zero COM
        """
        # Sample from isotropic Gaussian
        samples = torch.randn(n_samples, self.dim, device=self.device) * self.scale

        # Remove center of mass
        samples = samples.view(n_samples, self.n_particles, self.spatial_dim)
        samples = samples - samples.mean(dim=1, keepdim=True)
        samples = samples.view(n_samples, self.dim)

        return samples

    def to(self, device: str) -> 'CenteredGauss':
        """Move to device."""
        self.device = device
        return self


class HarmonicPrior:
    """
    Non-isotropic Gaussian prior based on harmonic spring potential.

    Physical model: All particle pairs connected by springs.

    Potential: U = 0.5 * Σ_{i<j} ||r_i - r_j||²

    This creates correlations between particles - nearby particles
    tend to stay close together.

    The covariance matrix is computed from the Hessian of U.
    Due to translational invariance, the covariance is singular
    (rank = dim - spatial_dim), so we use SVD for sampling.
    """

    def __init__(
        self,
        n_particles: int,
        spatial_dim: int,
        scale: float = 1.0,
        device: str = 'cpu',
    ):
        """
        Args:
            n_particles: Number of particles
            spatial_dim: Spatial dimension (2 or 3)
            scale: Scale factor (multiplies samples)
            device: Torch device
        """
        self.n_particles = n_particles
        self.spatial_dim = spatial_dim
        self.dim = n_particles * spatial_dim
        self.scale = scale
        self.device = device
        self.name = 'harmonic'

        # Precompute covariance decomposition
        self._compute_decomposition()

    def _compute_decomposition(self):
        """
        Compute SVD decomposition of covariance matrix.

        The Hessian R of the harmonic potential has structure:
        - R[i,i] block = I (for each particle)
        - R[i,j] block = -0.5 * I (for i != j)

        Covariance Σ = R⁻¹, then Σ = A @ A^T via SVD.
        """
        n = self.n_particles
        d = self.spatial_dim

        # Build Hessian R as Kronecker product
        # A_ij = 1 if i==j, -0.5 otherwise
        A = -0.5 * torch.ones(n, n)
        A[torch.arange(n), torch.arange(n)] = 1.0
        B = torch.eye(d)

        # R = A ⊗ B (Kronecker product)
        R = torch.kron(A, B)

        # Covariance = R^{-1}
        cov = torch.linalg.inv(R)

        # SVD decomposition: cov = U @ S @ V^T = A @ A^T
        # where A = U @ sqrt(S)
        U, S, Vt = torch.linalg.svd(cov)

        # Numerical rank (drop near-zero singular values)
        tol = 1e-8
        rank = (S > tol).sum().item()

        # A matrix for sampling: x = A @ z where z ~ N(0, I)
        self.rank = rank
        self.A = U[:, :rank] @ torch.diag(torch.sqrt(S[:rank]))
        self.A = self.A.to(self.device)

    def sample(
        self,
        n_samples: int,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Sample from harmonic prior.

        Method:
            1. z ~ N(0, I) in rank-dimensional space
            2. x = A @ z, so x ~ N(0, A @ A^T)
            3. Remove COM (numerical stability)

        Args:
            n_samples: Number of samples to generate
            generator: Optional torch.Generator for deterministic sampling
                without touching global RNG state (CPU or CUDA). When None,
                samples from the default global RNG.

        Returns:
            samples: [n_samples, dim] with zero COM
        """
        # Sample in reduced space
        z = torch.randn(
            n_samples, self.rank, device=self.device, generator=generator
        )

        # Transform to full space
        samples = z @ self.A.T  # [n_samples, dim]

        # Apply scale
        samples = samples * self.scale

        # Remove COM (for numerical stability)
        samples = samples.view(n_samples, self.n_particles, self.spatial_dim)
        samples = samples - samples.mean(dim=1, keepdim=True)
        samples = samples.view(n_samples, self.dim)

        return samples

    def to(self, device: str) -> 'HarmonicPrior':
        """Move to device."""
        self.device = device
        self.A = self.A.to(device)
        return self


def get_prior(
    prior_type: str,
    n_particles: int,
    spatial_dim: int,
    scale: float = 1.0,
    device: str = 'cpu',
) -> CenteredGauss | HarmonicPrior:
    """
    Factory function to get prior distribution.

    Args:
        prior_type: 'centered_gauss' or 'harmonic'
        n_particles: Number of particles
        spatial_dim: Spatial dimension
        scale: Scale factor
        device: Torch device

    Returns:
        Prior distribution object with .sample(n) method
    """
    if prior_type == 'centered_gauss':
        return CenteredGauss(n_particles, spatial_dim, scale, device)
    elif prior_type == 'harmonic':
        return HarmonicPrior(n_particles, spatial_dim, scale, device)
    else:
        raise ValueError(f"Unknown prior type: {prior_type}. Use 'centered_gauss' or 'harmonic'.")
