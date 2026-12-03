"""
Cartesian System Base Class
============================

Base for systems in Cartesian (Euclidean) space (e.g., DW4).

Shared features:
- PyTorch-based Langevin dynamics and REMD
- Per-dimension normalization
- Center-of-mass removal
"""
import torch
from typing import Callable, Optional
from tqdm import tqdm

from .base import BaseSystem, SamplingResult


class CartesianSystem(BaseSystem):
    """
    Base class for Cartesian-space molecular systems.

    Provides shared implementation for:
    - PyTorch REMD sampling
    - Langevin dynamics for prior sampling
    - Euclidean geometry with COM removal
    - Per-dimension normalization
    """

    def get_remd_kwargs(self, n_replicas: int, device: str) -> dict:
        """
        Get system-specific REMD parameters.

        Override in subclasses to customize REMD behavior.

        Args:
            n_replicas: Number of REMD replicas
            device: Computation device

        Returns:
            Dict with optional keys: grad_clip, init_samples, gamma, etc.
        """
        return {}

    def run_sampling(self, device: str = 'cuda') -> SamplingResult:
        """
        Run REMD at T_target + collect prior samples at T_prior.

        The REMD ladder goes from T_target to T_prior. We collect:
        - x_0: samples at T_target (lowest temp) - for FM training
        - x_1: samples at T_prior (highest temp) - for FM training (matched count)
        - x_1_pool: larger pool of prior samples - for TB online training

        Args:
            device: Computation device

        Returns:
            SamplingResult with x_0 (target), x_1 (prior), normalizer
        """
        from ..sampling import run_remd
        from ..geometry import PerDimensionNormalizer

        cfg = self.config
        energy_fn = self.get_energy_fn()

        print(f"\n[{self.name}] REMD Sampling")
        print(f"  T_target: {cfg.T_target}, T_prior: {cfg.T_prior}")
        print(f"  n_replicas: {cfg.n_replicas}, n_iterations: {cfg.n_iterations}")

        # Get system-specific REMD kwargs (e.g., grad_clip, init_samples for LJ)
        remd_kwargs = self.get_remd_kwargs(cfg.n_replicas, device)
        if remd_kwargs:
            print(f"\n[0/2] System-specific REMD kwargs: {list(remd_kwargs.keys())}")

        # REMD sampling - collects both target and prior samples
        print(f"\n[1/2] REMD sampling...")
        print(f"  n_steps_per_iter: {cfg.n_steps_per_iter}, dt: {cfg.remd_dt}, burn_in: {cfg.burn_in_fraction}")
        print(f"  T_range: ({cfg.T_target}, {cfg.T_prior})")
        result = run_remd(
            energy_fn=energy_fn,
            dim=cfg.dim,
            n_replicas=cfg.n_replicas,
            n_iterations=cfg.n_iterations,
            n_steps_per_iter=cfg.n_steps_per_iter,
            dt=cfg.remd_dt,
            T_range=(cfg.T_target, cfg.T_prior),
            burn_in_fraction=cfg.burn_in_fraction,
            save_path=None,
            device=device,
            verbose=True,
            collect_prior=True,
            prior_collect_every=1,  # Collect every iteration for larger pool
            **remd_kwargs,  # System-specific overrides (grad_clip, init_samples, etc.)
        )

        # Unpack results (with prior samples)
        x_0, E_0, x_1_pool, E_1_pool = result

        # Remove COM from REMD samples
        x_0 = self.remove_com(x_0.to(device)).cpu()
        x_1_pool = self.remove_com(x_1_pool.to(device)).cpu()

        # Use first N prior samples for FM training (matched with target)
        n_target = len(x_0)
        x_1 = x_1_pool[:n_target]
        E_1 = E_1_pool[:n_target]

        print(f"\n[2/2] Prior samples from REMD:")
        print(f"  x_1 (for FM): {x_1.shape}")
        print(f"  x_1_pool (for TB online): {x_1_pool.shape}")

        # Create normalizer
        print(f"\nCreating normalizer...")
        normalizer = self.create_normalizer(x_0)

        # Stats
        x_0_norm = normalizer.normalize(x_0)
        x_1_norm = normalizer.normalize(x_1)
        print(f"  x_0: shape={x_0.shape}, E={E_0.mean():.2f}±{E_0.std():.2f}")
        print(f"  x_1: shape={x_1.shape}, E={E_1.mean():.2f}±{E_1.std():.2f}")
        print(f"  x_0_norm: mean={x_0_norm.mean():.4f}, std={x_0_norm.std():.4f}")
        print(f"  x_1_norm: mean={x_1_norm.mean():.4f}, std={x_1_norm.std():.4f}")

        return SamplingResult(
            x_0=x_0,
            x_1=x_1,
            normalizer=normalizer,
            energies_target=E_0,
            energies_prior=E_1,
            metadata={
                'coord_mode': 'cartesian',
                'T_target': cfg.T_target,
                'T_prior': cfg.T_prior,
                'x_1_pool': x_1_pool,  # Larger prior pool for TB online
                'energies_prior_pool': E_1_pool,
            },
        )

    def _sample_at_temperature(
        self,
        T: float,
        n_samples: int,
        device: str,
    ) -> torch.Tensor:
        """
        Sample using Langevin dynamics at temperature T.

        Args:
            T: Temperature
            n_samples: Number of samples to generate
            device: Computation device

        Returns:
            samples: [n_samples, dim]
        """
        cfg = self.config
        energy_fn = self.get_energy_fn()

        # Initialize from random (smaller scale for stability)
        x = torch.randn(n_samples, cfg.dim, device=device) * 1.0

        # Langevin dynamics parameters - adaptive dt for high T
        n_steps = 2000 if T > 5.0 else 1000
        dt = 0.001 if T > 5.0 else 0.01  # Smaller dt for high T
        gamma = 1.0  # friction
        # Gradient clipping threshold.
        #
        # NOTE: For DW4 at high temperature, too-small grad_clip (e.g. 10)
        # makes the drift term too weak compared to noise and turns the sampler
        # into an almost-free random walk, yielding astronomically high energies.
        grad_clip = 1000.0 if T > 5.0 else 10.0

        # Noise scale: sqrt(2 * gamma * T * dt)
        noise_scale = (2.0 * gamma * T * dt) ** 0.5

        for _ in tqdm(range(n_steps), desc=f"Langevin T={T}", leave=False):
            x = x.requires_grad_(True)
            E = energy_fn(x)
            grad = torch.autograd.grad(E.sum(), x)[0]
            x = x.detach()

            # Clip gradient for stability at high T
            grad_norm = grad.norm(dim=-1, keepdim=True)
            grad = grad * torch.clamp(grad_clip / (grad_norm + 1e-8), max=1.0)

            # Langevin update: x += -grad * dt + noise
            x = x - grad * dt + noise_scale * torch.randn_like(x)

            # Remove COM
            x = self.remove_com(x)

        return x.cpu()

    def remove_com(self, x: torch.Tensor) -> torch.Tensor:
        """
        Remove center of mass from samples.

        Args:
            x: [batch, dim] where dim = n_particles * spatial_dim

        Returns:
            x with COM removed (per sample)
        """
        cfg = self.config
        n_particles = cfg.n_particles
        spatial_dim = cfg.spatial_dim

        # Reshape to [batch, n_particles, spatial_dim]
        batch_size = x.shape[0]
        x_reshaped = x.view(batch_size, n_particles, spatial_dim)

        # Compute and subtract COM
        com = x_reshaped.mean(dim=1, keepdim=True)
        x_centered = x_reshaped - com

        # Reshape back
        return x_centered.view(batch_size, -1)

    def create_normalizer(self, x_0: torch.Tensor):
        """
        Create per-dimension normalizer.

        Args:
            x_0: Target samples to fit on

        Returns:
            Fitted PerDimensionNormalizer
        """
        from ..geometry import PerDimensionNormalizer

        groups = self.config.normalize_groups
        normalizer = PerDimensionNormalizer(
            dim=x_0.shape[1],
            groups=groups,
            device='cpu',
        )
        normalizer.fit(x_0)
        return normalizer
