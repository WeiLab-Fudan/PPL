"""
Internal Coordinate System Base Class
======================================

Base for systems using Internal Coordinates (IC) such as ADP.

Shared features:
- OpenMM-based REMD sampling
- IC ↔ XYZ coordinate transformation
- Per-dimension normalization with IC groups (bonds, angles, torsions)
- No center-of-mass removal (identity)
"""
import torch
from pathlib import Path
from typing import Callable, Optional, Tuple
from tqdm import tqdm

from .base import BaseSystem, SamplingResult


class ICSystem(BaseSystem):
    """
    Base class for Internal Coordinate systems.

    Provides shared implementation for:
    - OpenMM-based REMD sampling
    - IC ↔ XYZ coordinate transformation
    - Per-dimension normalization with IC groups
    - Identity COM removal (no-op in IC space)
    """

    # Subclasses should set these
    n_atoms: int = 0
    pdb_url: str = ""  # URL to download PDB file
    gt_url: str = ""   # URL to download GT samples

    def __init__(self, config: 'SystemConfig'):
        super().__init__(config)
        self._ic_geometry = None

    @property
    def ic_geometry(self):
        """Get IC geometry handler, creating if needed."""
        if self._ic_geometry is None:
            from ..geometry import InternalCoordinateGeometry
            self._ic_geometry = InternalCoordinateGeometry(device='cpu')
            self._set_reference_frame()
        return self._ic_geometry

    def initialize_reference_frame_from_xyz(self, xyz: torch.Tensor) -> None:
        """Initialize the IC frame directly from trusted Cartesian samples.

        Cache-loading paths already have the exact Cartesian structures used
        to produce their internal coordinates.  Initializing from those
        structures avoids the fallback ``openmmtools`` lookup used by the
        lazy :attr:`ic_geometry` property.  In particular, this is required
        for provenance-bound legacy pilot caches that intentionally do not
        rerun OpenMM sampling.
        """

        if not torch.is_tensor(xyz):
            raise TypeError("reference-frame XYZ must be a torch.Tensor")
        if xyz.ndim not in (2, 3):
            raise ValueError(
                "reference-frame XYZ must have shape [N, 66] or [N, 22, 3]"
            )
        if xyz.ndim == 2 and xyz.shape[1] != self.n_atoms * 3:
            raise ValueError(
                f"reference-frame XYZ must have {self.n_atoms * 3} columns"
            )
        if xyz.ndim == 3 and tuple(xyz.shape[1:]) != (self.n_atoms, 3):
            raise ValueError(
                f"reference-frame XYZ must have trailing shape "
                f"[{self.n_atoms}, 3]"
            )
        if len(xyz) == 0 or not xyz.is_floating_point():
            raise ValueError("reference-frame XYZ must be non-empty floating data")
        if not bool(torch.isfinite(xyz).all()):
            raise ValueError("reference-frame XYZ contains non-finite values")

        if self._ic_geometry is None:
            from ..geometry import InternalCoordinateGeometry

            # Construct the transform without invoking _set_reference_frame(),
            # whose openmmtools fallback is unnecessary when validated cached
            # Cartesian structures are already available.
            self._ic_geometry = InternalCoordinateGeometry(device='cpu')
        self._ic_geometry.set_reference_frame(
            xyz.detach().cpu().reshape(-1, self.n_atoms, 3)
        )

    def _set_reference_frame(self):
        """Set reference frame for IC geometry from PDB or openmmtools."""
        if self._ic_geometry is None:
            return

        # Try PDB file first
        pdb_path = self.cache_dir / f"{self.name}.pdb"
        if pdb_path.exists():
            try:
                from openmm import app, unit
                pdb = app.PDBFile(str(pdb_path))
                positions = pdb.getPositions(asNumpy=True)
                xyz = torch.tensor(
                    positions.value_in_unit(unit.nanometer),
                    dtype=torch.float32
                ).unsqueeze(0)
                self._ic_geometry.set_reference_frame(xyz)
                return
            except Exception as e:
                print(f"Warning: Failed to load PDB: {e}")

        # Fallback to openmmtools
        try:
            from openmmtools import testsystems
            from openmm import unit
            test_system = testsystems.AlanineDipeptideImplicit()
            positions = test_system.positions
            xyz = torch.tensor(
                positions.value_in_unit(unit.nanometer),
                dtype=torch.float32
            ).unsqueeze(0)
            self._ic_geometry.set_reference_frame(xyz)
        except Exception as e:
            print(f"Warning: Failed to set reference frame: {e}")

    def get_pdb_path(self) -> Path:
        """Get path to PDB file, downloading if needed."""
        pdb_path = self.cache_dir / f"{self.name}.pdb"
        if not pdb_path.exists() and self.pdb_url:
            from ..utils import download_if_missing
            download_if_missing(self.pdb_url, pdb_path, f"{self.name} PDB")
        return pdb_path

    def get_gt_path(self) -> Path:
        """Get path to GT samples, downloading if needed."""
        gt_path = self.cache_dir / "gt_samples.npy"
        if not gt_path.exists() and self.gt_url:
            from ..utils import download_if_missing
            download_if_missing(self.gt_url, gt_path, f"{self.name} GT samples")
        return gt_path

    def run_sampling(self, device: str = 'cuda') -> SamplingResult:
        """
        Run OpenMM REMD at T_target + direct MD at T_prior.

        Args:
            device: Computation device

        Returns:
            SamplingResult with x_0 (target IC), x_1 (prior IC), normalizer
        """
        from ..geometry import PerDimensionNormalizer

        cfg = self.config

        print(f"\n[{self.name}] OpenMM REMD Sampling")
        print(f"  T_target: {cfg.T_target}K, T_prior: {cfg.T_prior}K")
        print(f"  n_replicas: {cfg.n_replicas}, n_iterations: {cfg.n_iterations}")

        # 1. REMD at T_target
        print(f"\n[1/3] OpenMM REMD at T={cfg.T_target}K...")
        result_target = self._run_openmm_remd(
            T_base=cfg.T_target,
            T_max=cfg.T_target * 2,
            n_replicas=cfg.n_replicas,
            n_iterations=cfg.n_iterations,
            device=device,
        )

        # 2. Direct MD at T_prior (NO gradual heating)
        print(f"\n[2/3] Direct MD at T={cfg.T_prior}K...")
        result_prior = self._run_openmm_remd(
            T_base=cfg.T_prior,
            T_max=cfg.T_prior,  # Single temperature, no exchange
            n_replicas=1,
            n_iterations=cfg.n_iterations,
            device=device,
        )

        # Get IC samples
        x_0 = result_target['samples_ic']
        x_1 = result_prior['samples_ic']
        x_0_xyz = result_target['samples']
        x_1_xyz = result_prior['samples']

        # Set reference frame for IC geometry (needed for IC ↔ XYZ)
        if x_0_xyz is not None:
            self.ic_geometry.set_reference_frame(
                x_0_xyz.reshape(-1, self.n_atoms, 3)[:100]
            )

        # 3. Create normalizer
        print(f"\n[3/3] Creating normalizer...")
        normalizer = self.create_normalizer(x_0)

        # Stats
        x_0_norm = normalizer.normalize(x_0)
        x_1_norm = normalizer.normalize(x_1)
        print(f"  x_0: shape={x_0.shape}, E={result_target['energies'].mean():.2f}±{result_target['energies'].std():.2f}")
        print(f"  x_1: shape={x_1.shape}, E={result_prior['energies'].mean():.2f}±{result_prior['energies'].std():.2f}")
        print(f"  x_0_norm: mean={x_0_norm.mean():.4f}, std={x_0_norm.std():.4f}")
        print(f"  x_1_norm: mean={x_1_norm.mean():.4f}, std={x_1_norm.std():.4f}")

        return SamplingResult(
            x_0=x_0,
            x_1=x_1,
            normalizer=normalizer,
            energies_target=result_target['energies'],
            energies_prior=result_prior['energies'],
            metadata={
                'coord_mode': 'internal',
                'T_target': cfg.T_target,
                'T_prior': cfg.T_prior,
                'x_0_xyz': x_0_xyz,
                'x_1_xyz': x_1_xyz,
            },
        )

    def _run_openmm_remd(
        self,
        T_base: float,
        T_max: float,
        n_replicas: int,
        n_iterations: int,
        device: str,
    ) -> dict:
        """
        Run OpenMM REMD sampling.

        Subclasses must implement this with their specific OpenMM setup.

        Args:
            T_base: Base temperature (K)
            T_max: Max temperature for replica spread (K)
            n_replicas: Number of replicas
            n_iterations: Number of REMD iterations
            device: Computation device

        Returns:
            dict with 'samples' (XYZ), 'samples_ic' (IC), 'energies'
        """
        raise NotImplementedError("Subclasses must implement _run_openmm_remd")

    def _sample_at_temperature(
        self,
        T: float,
        n_samples: int,
        device: str,
    ) -> torch.Tensor:
        """
        Sample at temperature T using OpenMM MD.

        Args:
            T: Temperature in Kelvin
            n_samples: Number of samples
            device: Computation device

        Returns:
            samples: [n_samples, dim] in IC space
        """
        cfg = self.config
        n_iterations = max(1000, n_samples // 10)

        result = self._run_openmm_remd(
            T_base=T,
            T_max=T,
            n_replicas=1,
            n_iterations=n_iterations,
            device=device,
        )

        samples = result['samples_ic']

        # Subsample if we got more than needed
        if len(samples) > n_samples:
            indices = torch.randperm(len(samples))[:n_samples]
            samples = samples[indices]

        return samples

    def remove_com(self, x: torch.Tensor) -> torch.Tensor:
        """Identity - no COM removal in IC space."""
        return x

    def create_normalizer(self, x_0: torch.Tensor):
        """
        Create per-dimension normalizer with IC groups.

        Args:
            x_0: Target samples in IC space

        Returns:
            Fitted PerDimensionNormalizer with bond/angle/torsion groups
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

    def load_gt_samples(self) -> Optional[torch.Tensor]:
        """Load GT samples if available."""
        import numpy as np

        gt_path = self.get_gt_path()
        if not gt_path.exists():
            return None

        print(f"Loading GT samples from {gt_path}")
        gt_xyz = np.load(gt_path)
        gt_xyz = torch.from_numpy(gt_xyz).float()

        # Convert to IC if needed
        if gt_xyz.ndim == 3:
            # [N, n_atoms, 3]
            gt_ic, _ = self.ic_geometry.cartesian_to_ic(gt_xyz)
            return gt_ic.detach()
        elif gt_xyz.shape[-1] == self.n_atoms * 3:
            # [N, n_atoms*3] flattened XYZ
            gt_xyz = gt_xyz.reshape(-1, self.n_atoms, 3)
            gt_ic, _ = self.ic_geometry.cartesian_to_ic(gt_xyz)
            return gt_ic.detach()
        else:
            # Assume already IC
            return gt_xyz
