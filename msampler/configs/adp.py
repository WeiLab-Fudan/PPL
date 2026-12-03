"""
ADP (Alanine Dipeptide) Configuration
======================================

Configuration and energy function for the 22-atom Alanine Dipeptide system.

Two coordinate modes supported:
1. 'cartesian': 66D XYZ coordinates (22 atoms × 3D)
2. 'internal': 60D Internal Coordinates (21 bonds + 20 angles + 19 torsions)

Energy computed via OpenMM + bgflow in implicit solvent (OBC2).
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import torch
import torch.nn as nn

from .base import TrainConfig, SystemConfig, DataConfig, TeacherConfig, StudentConfig


@dataclass
class ADPSystemConfig(SystemConfig):
    """ADP-specific system configuration."""

    name: str = 'adp'
    geometry: str = 'internal'  # 'euclidean' for cartesian, 'internal' for IC

    # Coordinate mode
    coord_mode: Literal['cartesian', 'internal'] = 'internal'
    """
    'cartesian': 66D XYZ coordinates
    'internal': 60D Internal Coordinates (ASBS paper standard)
    """

    # Torsion encoding mode
    use_sincos_torsion: bool = True
    """
    Use sin/cos encoding for torsion angles to handle periodicity correctly.
    - True: 79D encoded IC (21 bonds + 20 angles + 19 sin + 19 cos)
    - False: 60D raw IC (21 bonds + 20 angles + 19 torsions)
    """

    # Dimension depends on coord_mode and use_sincos_torsion (set in __post_init__)
    dim: int = 79  # Will be updated based on coord_mode and use_sincos_torsion

    n_particles: int = 22
    spatial_dim: int = 3
    temperature: float = 1.0  # In kT units (T=300K is the reference)

    # Physical parameters
    temperature_kelvin: float = 300.0
    """Physical temperature in Kelvin."""

    implicit_solvent: bool = True
    """Use OBC2 implicit solvent (matches GT dataset)."""

    # Prior sampling settings (Kelvin)
    T_target: float = 300.0
    """Target temperature in Kelvin."""

    T_prior: float = 600.0
    """Prior temperature in Kelvin (high-T prior for FM / RWTB; 300 -> 600 K protocol)."""

    # Normalization groups: bonds, angles, torsions
    normalize_groups: dict = field(default_factory=lambda: {
        'bonds': (0, 21),
        'angles': (21, 41),
        'torsions': (41, 60),
    })
    """IC dimension groups for per-dimension normalization."""

    # REMD sampling parameters (high density based on DW4 lessons)
    n_replicas: int = 4
    """Number of REMD replicas (limited by GPU memory)."""

    n_iterations: int = 100000
    """REMD iterations. 100k × 0.8 (burn-in) = 80k samples."""

    n_steps_per_iter: int = 500
    """MD steps per REMD iteration. 500 × 2fs = 1ps."""

    burn_in_fraction: float = 0.2
    """Fraction of samples to discard as burn-in."""

    # Network architecture (larger for 79D IC space)
    hidden_dim: int = 512
    """Hidden dimension for MLP."""

    n_layers: int = 6
    """Number of layers."""

    time_emb_dim: int = 128
    """Time embedding dimension."""

    def __post_init__(self):
        """Update dim based on coord_mode and use_sincos_torsion."""
        if self.coord_mode == 'internal':
            if self.use_sincos_torsion:
                self.dim = 79  # 21 bonds + 20 angles + 19 sin + 19 cos
            else:
                self.dim = 60  # 21 bonds + 20 angles + 19 torsions
            self.geometry = 'internal'
        else:
            self.dim = 66  # 22 atoms × 3D
            self.geometry = 'euclidean'


@dataclass
class ADPTeacherConfig(TeacherConfig):
    """ADP-specific teacher training configuration."""

    lr: float = 1e-3
    """Learning rate."""

    use_augmentation: bool = False
    """Disabled: SE(2) augmentation only works for 2D particle space, not IC."""


class OpenMMEnergyADP(nn.Module):
    """
    OpenMM energy function for Alanine Dipeptide using bgflow.

    Returns energy in reduced units (kT) at T=300K.

    Input: [batch, 66] flattened XYZ coordinates in nm
    Output: [batch] energy in kT units
    """

    def __init__(
        self,
        temperature: float = 300.0,
        implicit_solvent: bool = True,
        device: str = 'cuda',
    ):
        super().__init__()

        self.temperature = temperature
        self.implicit_solvent = implicit_solvent
        self._device = device
        self._initialized = False

        # Lazy initialization (OpenMM is slow to import)
        self.bridge = None
        self.bgflow_energy = None

    def _lazy_init(self):
        """Lazy initialization of OpenMM components."""
        if self._initialized:
            return

        try:
            from openmm import openmm, unit
            import bgflow
        except ImportError as e:
            raise ImportError(
                f"Required packages not available: {e}\n"
                "Install with:\n"
                "  conda install -c conda-forge openmm openmmtools\n"
                "  pip install bgflow"
            )

        # Create ADP system with AMBER99SBILDN + OBC (matches Ala2TSF300 GT)
        # This ensures consistency between training energy and REMD sampling
        from msampler.sampling.openmm_remd import create_adp_system_tsf
        system, topology, positions, _ = create_adp_system_tsf(temperature=self.temperature)
        n_atoms = topology.getNumAtoms()
        assert n_atoms == 22, f"Expected 22 atoms, got {n_atoms}"

        print("[OpenMM Energy] Using AMBER99SBILDN + OBC (matches Ala2TSF300 GT)")

        # Create integrator (required by bgflow)
        integrator = openmm.LangevinIntegrator(
            self.temperature * unit.kelvin,
            1.0 / unit.picosecond,
            0.002 * unit.picosecond
        )

        # Create bgflow bridge
        platform_name = 'CUDA' if self._device == 'cuda' else 'CPU'
        self.bridge = bgflow.OpenMMBridge(
            system,
            integrator,
            platform_name=platform_name,
            n_workers=1,
        )
        self.bgflow_energy = bgflow.OpenMMEnergy(bridge=self.bridge)

        print(f"  N_atoms: {n_atoms}")
        print(f"  Temperature: {self.temperature} K")
        print(f"  Platform: {platform_name}")

        self._initialized = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute energy from XYZ coordinates.

        Args:
            x: [batch, 66] flattened XYZ in nm

        Returns:
            energy: [batch] in kT units
        """
        self._lazy_init()

        # bgflow expects [batch, 66] and returns [batch, 1]
        energy = self.bgflow_energy.energy(x)
        return energy.squeeze(-1)


class OpenMMEnergyIC(nn.Module):
    """
    OpenMM energy function that accepts 60D Internal Coordinates.

    Pipeline: IC [batch, 60] → XYZ [batch, 66] → OpenMM → Energy [batch]

    This wrapper handles the coordinate transformation from IC to Cartesian
    before passing to the underlying OpenMM energy function.
    """

    def __init__(
        self,
        ic_geometry=None,
        temperature: float = 300.0,
        implicit_solvent: bool = True,
        device: str = 'cuda',
    ):
        """
        Initialize IC energy function.

        Args:
            ic_geometry: InternalCoordinateGeometry instance. If None, created automatically.
            temperature: Temperature in Kelvin.
            implicit_solvent: Use OBC2 implicit solvent.
            device: Device for computation.
        """
        super().__init__()

        self._device = device
        self._ic_geometry = ic_geometry
        self._initialized = False

        # Underlying Cartesian energy function
        self.xyz_energy = OpenMMEnergyADP(
            temperature=temperature,
            implicit_solvent=implicit_solvent,
            device=device,
        )

    def _lazy_init(self):
        """Lazy initialization of IC geometry."""
        if self._initialized:
            return

        if self._ic_geometry is None:
            from msampler.geometry import InternalCoordinateGeometry
            self._ic_geometry = InternalCoordinateGeometry(device=self._device)

        self._initialized = True

    @property
    def ic_geometry(self):
        """Get the IC geometry (initializes if needed)."""
        self._lazy_init()
        return self._ic_geometry

    def forward(self, ic: torch.Tensor) -> torch.Tensor:
        """
        Compute energy from Internal Coordinates.

        Args:
            ic: [batch, 60] Internal Coordinates

        Returns:
            energy: [batch] in kT units
        """
        self._lazy_init()

        # Transform IC to Cartesian
        xyz, _ = self._ic_geometry.ic_to_cartesian(ic)

        # Flatten for OpenMM
        xyz_flat = xyz.reshape(-1, 66)

        # Compute energy
        return self.xyz_energy(xyz_flat)


def get_adp_config(
    buffer_dir: Path = None,
    model_dir: Path = None,
    gt_path: Path = None,
    coord_mode: str = 'internal',
    teacher: TeacherConfig = None,
    student: StudentConfig = None,
    **overrides,
) -> TrainConfig:
    """
    Get ADP configuration with optional overrides.

    Args:
        buffer_dir: Override buffer directory
        model_dir: Override model directory
        gt_path: Path to ground truth dataset (Ala2TSF300.npy)
        coord_mode: 'internal' (60D IC) or 'cartesian' (66D XYZ)
        teacher: Override teacher config (default: ADPTeacherConfig)
        student: Override student config (default: StudentConfig)
        **overrides: Additional TrainConfig field overrides

    Returns:
        TrainConfig with ADP defaults
    """
    from ..utils import get_system_cache_dir

    # Use unified cache directory
    cache = get_system_cache_dir('adp')
    default_buffer = cache
    default_model = cache / 'models'
    default_gt = cache / 'gt_samples.npy'

    # Use system-specific configs if not overridden
    teacher = teacher or ADPTeacherConfig()
    student = student or StudentConfig()

    return TrainConfig(
        system=ADPSystemConfig(coord_mode=coord_mode),
        teacher=teacher,
        student=student,
        data=DataConfig(
            buffer_dir=buffer_dir or default_buffer,
            model_dir=model_dir or default_model,
            gt_path=gt_path or default_gt,
        ),
        **overrides,
    )


def create_adp_energy(config: ADPSystemConfig, ic_geometry=None):
    """
    Create ADP energy function.

    For IC mode, returns OpenMMEnergyIC that accepts 60D IC input.
    For Cartesian mode, returns OpenMMEnergyADP that accepts 66D XYZ input.

    Args:
        config: ADP system configuration
        ic_geometry: Optional InternalCoordinateGeometry for IC mode

    Returns:
        energy_fn: Function [batch, dim] -> [batch] (energy in kT)
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if config.coord_mode == 'internal':
        # 60D IC input
        return OpenMMEnergyIC(
            ic_geometry=ic_geometry,
            temperature=config.temperature_kelvin,
            implicit_solvent=config.implicit_solvent,
            device=device,
        )
    else:
        # 66D Cartesian input
        return OpenMMEnergyADP(
            temperature=config.temperature_kelvin,
            implicit_solvent=config.implicit_solvent,
            device=device,
        )


def get_energy_function(config: SystemConfig, soft_core: bool = False):
    """
    Factory function for ADP energy.

    Args:
        config: System configuration
        soft_core: Ignored for ADP (handled by OpenMM internally)

    Returns:
        energy_fn: Callable[[Tensor], Tensor]
    """
    if config.name == 'adp':
        if not isinstance(config, ADPSystemConfig):
            config = ADPSystemConfig(temperature=config.temperature)
        return create_adp_energy(config)
    else:
        raise ValueError(f"This module only handles 'adp', got: {config.name}")
