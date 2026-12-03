"""
DW4-Specific Configuration
===========================

Configuration and energy function for the 4-particle double-well system.
"""
from dataclasses import dataclass, field
from pathlib import Path
import torch

from .base import TrainConfig, SystemConfig, DataConfig, TeacherConfig, StudentConfig


@dataclass
class DW4SystemConfig(SystemConfig):
    """DW4-specific system configuration.

    SOTA parameters from scripts/experiments/dw4_baseline/base.sh.
    """

    name: str = 'dw4'
    geometry: str = 'euclidean'
    dim: int = 8  # 4 particles × 2D
    n_particles: int = 4
    spatial_dim: int = 2
    temperature: float = 1.0

    # Prior sampling settings (SOTA from base.sh)
    T_target: float = 1.0
    """Target temperature (reduced units)."""

    T_prior: float = 20.0
    """Prior temperature (SOTA: 20.0 for proper exchange rate)."""

    # REMD parameters (SOTA from base.sh)
    n_replicas: int = 8
    """Number of REMD replicas."""

    n_iterations: int = 20000
    """Number of REMD iterations."""

    burn_in_fraction: float = 0.2
    """Fraction of samples to discard as burn-in (SOTA: 0.2)."""

    # Normalization: single group for all coordinates
    normalize_groups: dict = field(default_factory=lambda: {'particles': (0, 8)})
    """All 8D coordinates in one group."""

    # Double-well energy parameters (ASBS reference)
    dw_a: float = 0.9
    """Quartic coefficient."""

    dw_b: float = -4.0
    """Quadratic coefficient."""

    dw_offset: float = 4.0
    """Distance offset for double-well."""

    # Network architecture (SOTA from base.sh - EGNN)
    network: str = 'egnn'
    """Network type (SOTA: egnn)."""

    hidden_dim: int = 256
    """Hidden dimension (SOTA: 256)."""

    n_layers: int = 4
    """Number of layers (SOTA: 4)."""


@dataclass
class DW4TeacherConfig(TeacherConfig):
    """DW4-specific teacher training configuration.

    Optimal parameters from T25 experiment (EW2=0.49).
    """

    n_epochs: int = 1000
    """Number of training epochs (T25 optimal)."""

    batch_size: int = 2048
    """Training batch size (T25 optimal)."""

    lr: float = 5e-4
    """Learning rate (T25 optimal)."""

    ema_decay: float = 0.9997
    """EMA decay rate (T25 optimal, critical parameter)."""


@dataclass
class DW4StudentConfig(StudentConfig):
    """DW4-specific student training configuration.

    Optimal parameters from R3 experiment (EW2=0.1229, 39% better than ASBS).
    """

    lr: float = 1e-6
    """Learning rate (R3 optimal: 1e-6)."""

    n_epochs: int = 300
    """Number of epochs (R3 optimal: 300, prevents overfitting)."""

    batch_size: int = 512
    """Batch size (R3 optimal: 512)."""

    grad_accum_steps: int = 1
    """Gradient accumulation steps (disabled)."""

    n_ode_steps: int = 100
    """Number of ODE steps (must be 100)."""

    use_fp16: bool = True
    """Enable FP16 mixed precision training (default on for DW4)."""


def get_dw4_config(
    buffer_dir: Path = None,
    model_dir: Path = None,
    teacher: TeacherConfig = None,
    student: StudentConfig = None,
    **overrides,
) -> TrainConfig:
    """
    Get DW4 configuration with optional overrides.

    Args:
        buffer_dir: Override buffer directory
        model_dir: Override model directory
        teacher: Override teacher config (default: DW4TeacherConfig)
        student: Override student config (default: DW4StudentConfig)
        **overrides: Additional TrainConfig field overrides (e.g., seed=123)

    Returns:
        TrainConfig with DW4 defaults

    Example:
        # Programmatic composition
        config = get_dw4_config(
            teacher=DW4TeacherConfig(lr=1e-4, n_epochs=500),
            seed=123,
        )

        # Or just use defaults (DW4TeacherConfig has lr=5e-4)
        config = get_dw4_config()
    """
    from ..utils import get_system_cache_dir

    # Use unified cache directory
    cache = get_system_cache_dir('dw4')
    default_buffer = cache
    default_model = cache / 'models'

    # Use system-specific configs if not overridden
    teacher = teacher or DW4TeacherConfig()
    student = student or DW4StudentConfig()

    return TrainConfig(
        system=DW4SystemConfig(),
        teacher=teacher,
        student=student,
        data=DataConfig(
            buffer_dir=buffer_dir or default_buffer,
            model_dir=model_dir or default_model,
            gt_path=(buffer_dir or default_buffer) / 'remd_samples.pt',
            prior_path=(buffer_dir or default_buffer) / 'heating_trajectories.pt',
        ),
        **overrides,
    )


def create_dw4_energy(config: DW4SystemConfig, soft_core: bool = False):
    """
    Create DW4 energy function.

    Pair-wise Double-Well Potential:
        E(d) = a * (d - offset)^4 + b * (d - offset)^2

    where d is the distance between particle pairs.

    Args:
        config: DW4 system configuration
        soft_core: If True, use soft-core distances to avoid gradient explosion

    Returns:
        energy_fn: Function [batch, dim] -> [batch]
    """
    a = config.dw_a
    b = config.dw_b
    offset = config.dw_offset
    n_particles = config.n_particles
    spatial_dim = config.spatial_dim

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

        # Compute all pair-wise distances
        # diff: [batch, n_particles, n_particles, spatial_dim]
        diff = x[:, :, None, :] - x[:, None, :, :]

        # r_squared: [batch, n_particles, n_particles]
        r_squared = torch.sum(diff ** 2, dim=-1)

        if soft_core:
            # Soft-core: d_eff = sqrt(r^2 + alpha^2)
            distances = torch.sqrt(r_squared + alpha**2)
        else:
            distances = torch.sqrt(r_squared + 1e-8)

        # Extract upper triangular (C(4,2)=6 pairs)
        mask = torch.triu(torch.ones((n_particles, n_particles), device=x.device), diagonal=1) == 1
        distances = distances[:, mask]  # [batch, 6]

        # Apply double-well potential
        d_shifted = distances - offset
        energies = a * d_shifted ** 4 + b * d_shifted ** 2

        # Sum over all pairs
        return energies.sum(dim=-1)  # [batch]

    return energy_fn


def get_energy_function(config: SystemConfig, soft_core: bool = False):
    """
    Factory function for energy functions.

    Args:
        config: System configuration
        soft_core: Use soft-core potential

    Returns:
        energy_fn: Callable[[Tensor], Tensor]
    """
    if config.name == 'dw4':
        if not isinstance(config, DW4SystemConfig):
            # Convert to DW4SystemConfig with defaults
            config = DW4SystemConfig(
                temperature=config.temperature,
            )
        return create_dw4_energy(config, soft_core=soft_core)
    else:
        raise ValueError(f"Unknown system: {config.name}")
