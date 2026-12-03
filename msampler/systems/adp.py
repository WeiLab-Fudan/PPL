"""
ADP (Alanine Dipeptide) System
===============================

22-atom Alanine Dipeptide in implicit solvent.

Coordinates:
- Cartesian: 66D (22 atoms × 3D)
- Internal: 60D (21 bonds + 20 angles + 19 torsions)

Uses AMBER99SBILDN + OBC force field to match Ala2TSF300 GT dataset.
"""
import torch
from pathlib import Path
from typing import Callable, Optional

from .internal_coords import ICSystem


# URLs for downloading data files
ADP_PDB_URL = ""  # TODO: host PDB file somewhere
ADP_GT_URL = ""   # TODO: host Ala2TSF300.npy somewhere


class ADPSystem(ICSystem):
    """
    Alanine Dipeptide system.

    Uses OpenMM with AMBER99SBILDN + OBC implicit solvent.
    Training typically done in 60D Internal Coordinates.
    """

    name = 'adp'
    n_atoms = 22
    pdb_url = ADP_PDB_URL
    gt_url = ADP_GT_URL

    def get_energy_fn(self, soft_core: bool = False) -> Callable:
        """
        Get ADP energy function for Internal Coordinates.

        Args:
            soft_core: Ignored for ADP (OpenMM handles this)

        Returns:
            energy_fn: [batch, 60] IC -> [batch] energy in kT
        """
        from ..configs.adp import OpenMMEnergyIC

        # ADP always uses T=300K for energy (kT conversion)
        # Note: cfg.T_target may be wrong if using generic SystemConfig instead of ADPSystemConfig
        T_kelvin = 300.0

        energy_fn = OpenMMEnergyIC(
            ic_geometry=self.ic_geometry,
            temperature=T_kelvin,
            implicit_solvent=True,
            device='cuda',
        )

        # Ensure IC geometry is set
        energy_fn._ic_geometry = self.ic_geometry
        energy_fn._initialized = True

        return energy_fn

    def get_pdb_path(self) -> Path:
        """
        Get path to ADP PDB file.

        Checks:
        1. cache_dir/adp.pdb
        2. package bundled PDB
        3. Download from URL (if available)
        """
        # Check cache first
        pdb_path = self.cache_dir / "adp.pdb"
        if pdb_path.exists():
            return pdb_path

        # Prefer project-wide data input when staged once across runs,
        # then copy it into the run cache for self-containment.
        from ..utils import get_project_root
        project_pdb = get_project_root() / "data" / "adp" / "adp.pdb"
        if project_pdb.exists():
            import shutil

            pdb_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(project_pdb, pdb_path)
            return pdb_path

        # Check package bundled PDB (legacy location)
        from ..utils import get_package_root
        legacy_pdb = get_package_root() / "buffers_adp" / "alanine-dipeptide.pdb"
        if legacy_pdb.exists():
            # Copy to cache for future use
            import shutil
            pdb_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(legacy_pdb, pdb_path)
            return pdb_path

        # Try downloading
        if self.pdb_url:
            from ..utils import download_if_missing
            return download_if_missing(self.pdb_url, pdb_path, "ADP PDB")

        raise FileNotFoundError(
            f"ADP PDB file not found. Expected at {pdb_path} or {legacy_pdb}. "
            "Please place alanine-dipeptide.pdb in the cache directory."
        )

    def get_gt_path(self) -> Path:
        """
        Get path to GT samples (Ala2TSF300.npy).

        Checks (in order):
        1. data/adp/gt/adp_coords.pt (new convention)
        2. cache_dir/gt_samples.npy (legacy)
        3. package bundled GT (legacy)
        4. Download from URL (if available)
        """
        from ..utils import get_project_root, get_package_root

        # Check project-wide data locations first.  The original dataset is
        # distributed as NumPy, while processed installations may use .pt.
        data_root = get_project_root() / "data" / "adp" / "gt"
        for data_gt in (
            data_root / "adp_coords.pt",
            data_root / "Ala2TSF300.npy",
        ):
            if data_gt.exists():
                return data_gt

        # Check cache (legacy)
        gt_path = self.cache_dir / "gt_samples.npy"
        if gt_path.exists():
            return gt_path

        # Check package bundled GT (legacy location)
        legacy_gt = get_package_root() / "buffers_adp" / "Ala2TSF300.npy"
        if legacy_gt.exists():
            # Copy to cache
            import shutil
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(legacy_gt, gt_path)
            return gt_path

        # Try downloading
        if self.gt_url:
            from ..utils import download_if_missing
            return download_if_missing(self.gt_url, gt_path, "ADP GT samples")

        # GT is optional - return expected path
        print("GT not found. Place Ala2TSF300.npy or adp_coords.pt under data/adp/gt/.")
        return data_root / "adp_coords.pt"

    def _run_openmm_remd(
        self,
        T_base: float,
        T_max: float,
        n_replicas: int,
        n_iterations: int,
        device: str,
    ) -> dict:
        """
        Run OpenMM REMD for ADP.

        Uses AMBER99SBILDN + OBC force field.
        """
        from ..sampling.openmm_remd import run_openmm_remd_adp

        cfg = self.config
        n_steps_per_iter = cfg.n_steps_per_iter
        save_interval = 10
        sampling_seed = getattr(cfg, "sampling_seed", None)
        explicit_burn_in = getattr(cfg, "burn_in_iterations", None)
        burn_in_iterations = (
            (
                int(explicit_burn_in)
                if explicit_burn_in is not None
                else int(n_iterations * float(cfg.burn_in_fraction))
            )
            if sampling_seed is not None
            else 0
        )
        if sampling_seed is None:
            temperatures = None
            stage_seed = None
        else:
            # Use a deterministic geometric T_base..T_max temperature ladder for
            # target REMD when sampling_seed is provided. Direct high-temperature
            # prior MD is the one-replica special case.
            temperatures = (
                [float(T_base)]
                if n_replicas == 1
                else [
                    float(T_base)
                    * (float(T_max) / float(T_base)) ** (index / (n_replicas - 1))
                    for index in range(n_replicas)
                ]
            )
            is_target_stage = (
                n_replicas > 1
                and abs(float(T_base) - float(cfg.T_target)) < 1e-12
            )
            stage_seed = int(sampling_seed) + (0 if is_target_stage else 600_000)

        result = run_openmm_remd_adp(
            n_replicas=n_replicas,
            n_iterations=n_iterations,
            steps_per_iter=n_steps_per_iter,
            save_interval=save_interval,
            T_base=T_base,
            T_max=T_max,
            save_path=None,
            device=device,
            verbose=True,
            return_ic=True,
            pdb_path=self.get_pdb_path(),
            seed=stage_seed,
            burn_in_iterations=burn_in_iterations,
            temperatures=temperatures,
        )

        return result

    def wrap_energy_with_denorm(
        self,
        energy_fn: Callable,
        normalizer,
        device: str,
        *,
        clip_norm: Optional[float] = 3.0,
    ) -> Callable:
        """
        Wrap energy function for normalized IC inputs.

        Special handling for ADP:
        - Ensures IC geometry is set on energy function
        - Optionally clips normalized values (default 3.0; pass None to disable for RWTB)
        - Wraps torsions to [0, 1] (bgflow convention)
        """
        import torch

        # Ensure IC geometry is set
        if hasattr(energy_fn, '_ic_geometry') and energy_fn._ic_geometry is None:
            energy_fn._ic_geometry = self.ic_geometry
            energy_fn._initialized = True

        # Custom wrapper with torsion wrap for bgflow compatibility
        normalizer_device = normalizer.to(device)
        n_bonds = 21
        n_angles = 20
        torsion_start = n_bonds + n_angles  # 41

        def wrapped(x_norm: torch.Tensor) -> torch.Tensor:
            if clip_norm is not None:
                x_norm = torch.clamp(x_norm, -float(clip_norm), float(clip_norm))
            x = normalizer_device.denormalize(x_norm)

            # Wrap torsions to [0, 1] for bgflow compatibility
            # bgflow maps torsions from [-π, π] to [0, 1]
            torsions = x[:, torsion_start:]
            torsions_wrapped = torsions - torsions.floor()
            x = torch.cat([x[:, :torsion_start], torsions_wrapped], dim=-1)

            return energy_fn(x)

        return wrapped

    def wrap_energy_with_sincos(
        self,
        energy_fn: Callable,
        normalizer,
        torsion_encoder,
        device: str,
        *,
        clip_norm: Optional[float] = 3.0,
    ) -> Callable:
        """
        Wrap energy function for sin/cos encoded IC inputs (79D).

        Pipeline: 79D normalized → 79D denormalized → 60D raw IC → energy

        This handles the decoding from sin/cos representation back to raw torsions
        before computing energy.

        Args:
            energy_fn: Energy function accepting 60D raw IC
            normalizer: EncodedICNormalizer for 79D encoded IC
            torsion_encoder: TorsionEncoder for encoding/decoding
            device: Device for computation

        Returns:
            Wrapped energy function accepting 79D normalized encoded IC
        """
        import torch

        # Ensure IC geometry is set
        if hasattr(energy_fn, '_ic_geometry') and energy_fn._ic_geometry is None:
            energy_fn._ic_geometry = self.ic_geometry
            energy_fn._initialized = True

        normalizer_device = normalizer.to(device)

        def wrapped(x_norm: torch.Tensor) -> torch.Tensor:
            if clip_norm is not None:
                x_norm = torch.clamp(x_norm, -float(clip_norm), float(clip_norm))

            # Denormalize 79D encoded IC
            x_encoded = normalizer_device.denormalize(x_norm)

            # Decode from 79D to 60D raw IC
            x_raw = torsion_encoder.decode(x_encoded)

            # Energy function expects 60D raw IC
            return energy_fn(x_raw)

        return wrapped
