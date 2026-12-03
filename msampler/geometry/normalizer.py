"""
Normalizers for Flow Matching Training
=======================================

Three types of normalizers:

1. **IsotropicNormalizer**: For Cartesian systems (e.g., DW4)
   - Uses GLOBAL (isotropic) std for all dimensions
   - Preserves rotational symmetry: Rotate(Normalize(x)) == Normalize(Rotate(x))
   - Allows direct rotation in normalized space

2. **PerDimensionNormalizer**: For internal coordinates (ADP)
   - Each dimension has its own mean and std
   - CANNOT rotate in normalized space (breaks geometry)

3. **EncodedICNormalizer**: For encoded IC with sin/cos torsions
   - Normalizes bonds/angles, passes through sin/cos

JSON formats:
- Isotropic: {"method": "isotropic", "dim": 8, "mean": [...], "std": 1.234}
- Per-dimension: {"method": "per_dimension", "dim": 60, "stats": {"mean": [...], "std": [...]}}
- Encoded IC: {"method": "encoded_ic", "dim": 79, "stats": {"mean": [...], "std": [...]}}
"""
import json
import torch
from pathlib import Path
from typing import Dict, Optional, Tuple, Union


def load_normalizer(path: Union[str, Path], device: str = 'cpu'):
    """
    Load a normalizer from JSON, dispatching by the saved `method` field.

    Supported methods:
    - `isotropic` -> IsotropicNormalizer
    - `per_dimension` -> PerDimensionNormalizer
    - `encoded_ic` -> EncodedICNormalizer

    Args:
        path: Path to the normalizer JSON file.
        device: Target device for loaded tensors.

    Returns:
        Loaded normalizer instance.
    """
    path = Path(path)
    with open(path, 'r') as f:
        config = json.load(f)

    method = config.get('method')
    if method == 'isotropic':
        return IsotropicNormalizer.load(path, device=device)
    if method == 'per_dimension':
        return PerDimensionNormalizer.load(path, device=device)
    if method == 'encoded_ic':
        return EncodedICNormalizer.load(path, device=device)

    raise ValueError(f"Unknown normalizer method '{method}' in {path}")


class IsotropicNormalizer:
    """
    Isotropic (global) normalization for Cartesian systems.

    Uses a SINGLE std value for all dimensions, preserving rotational symmetry.
    This is critical for physical systems where all spatial dimensions have the
    same units (Angstroms).

    Key property: Rotate(Normalize(x)) == Normalize(Rotate(x))

    Normalization: x̃ = (x - μ) / σ
    where:
    - μ: per-dimension mean (center of mass removal)
    - σ: GLOBAL std (scalar, same for all dimensions)
    """

    def __init__(
        self,
        dim: int,
        groups: Optional[Dict[str, Tuple[int, int]]] = None,
        device: str = 'cpu',
    ):
        """
        Args:
            dim: Feature dimension
            groups: Optional groups for documentation (e.g., {'particles': (0, 8)})
            device: Device for tensors
        """
        self.dim = dim
        self.groups = groups or {}
        self.device = device

        # Statistics
        self.mean: Optional[torch.Tensor] = None  # [dim] - per-dimension mean
        self.std: Optional[float] = None          # scalar - global std
        self._fitted = False

    def fit(self, x: torch.Tensor) -> 'IsotropicNormalizer':
        """
        Fit normalizer to data.

        For truly isotropic normalization (preserving rotation):
        - Mean: Set to ZERO (data should be COM-removed already)
        - Std: Global scalar

        Args:
            x: [N, dim] data tensor (should be COM-removed for Cartesian systems)

        Returns:
            self
        """
        if x.dim() != 2:
            raise ValueError(f"Expected 2D tensor, got {x.dim()}D")
        if x.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {x.shape[1]}")

        # Mean: Set to ZERO for true rotational symmetry
        # (data should already be COM-removed for Cartesian systems)
        self.mean = torch.zeros(self.dim, device=self.device)

        # Global std (scalar for all dimensions)
        self.std = x.std().item()  # Single scalar

        # Prevent division by zero
        if self.std < 1e-6:
            self.std = 1.0

        self._fitted = True
        return self

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize: x̃ = (x - μ) / σ

        Args:
            x: [N, dim] or [dim] input tensor

        Returns:
            Normalized tensor
        """
        self._check_fitted()
        mean = self.mean.to(x.device)
        return (x - mean) / self.std

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Denormalize: x = x̃ * σ + μ

        Args:
            x_norm: [N, dim] or [dim] normalized tensor

        Returns:
            Original scale tensor
        """
        self._check_fitted()
        mean = self.mean.to(x_norm.device)
        return x_norm * self.std + mean

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted. Call fit() first or load from file.")

    def to(self, device: str) -> 'IsotropicNormalizer':
        """Move normalizer to device."""
        self.device = device
        if self.mean is not None:
            self.mean = self.mean.to(device)
        # std is a scalar, no need to move
        return self

    def save(self, path: Union[str, Path]) -> None:
        """
        Save normalizer to JSON file.

        Args:
            path: Path to save JSON file
        """
        self._check_fitted()
        config = {
            'method': 'isotropic',
            'dim': self.dim,
            'groups': {k: list(v) for k, v in self.groups.items()},
            'mean': self.mean.cpu().tolist(),
            'std': self.std,  # Single scalar
        }
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path], device: str = 'cpu') -> 'IsotropicNormalizer':
        """
        Load normalizer from JSON file.

        Args:
            path: Path to JSON file
            device: Device for tensors

        Returns:
            Loaded normalizer
        """
        with open(path, 'r') as f:
            config = json.load(f)

        if config.get('method') != 'isotropic':
            raise ValueError(f"Expected method='isotropic', got '{config.get('method')}'")

        # Convert groups to tuples
        groups = {k: tuple(v) for k, v in config.get('groups', {}).items()}

        normalizer = cls(config['dim'], groups, device)
        normalizer.mean = torch.tensor(config['mean'], device=device)
        normalizer.std = float(config['std'])
        normalizer._fitted = True

        return normalizer

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        groups_str = ", ".join(f"{k}:{v}" for k, v in self.groups.items())
        std_str = f"std={self.std:.4f}" if self._fitted else "std=None"
        return f"IsotropicNormalizer(dim={self.dim}, {std_str}, groups={{{groups_str}}}, {status})"


class PerDimensionNormalizer:
    """
    Per-dimension standardization.

    Each dimension i has its own μ_i and σ_i:
        x̃_i = (x_i - μ_i) / σ_i

    Groups are for documentation/visualization only, not used in computation.
    """

    def __init__(
        self,
        dim: int,
        groups: Optional[Dict[str, Tuple[int, int]]] = None,
        device: str = 'cpu',
    ):
        """
        Args:
            dim: Feature dimension
            groups: Optional groups for documentation, e.g., {'bonds': (0, 21)}
            device: Device for tensors
        """
        self.dim = dim
        self.groups = groups or {}
        self.device = device

        # Statistics (to be fitted)
        self.mean: Optional[torch.Tensor] = None  # [dim]
        self.std: Optional[torch.Tensor] = None   # [dim]

        self._fitted = False

    def fit(self, x: torch.Tensor) -> 'PerDimensionNormalizer':
        """
        Estimate per-dimension statistics from data.

        Args:
            x: [N, dim] data tensor

        Returns:
            self
        """
        if x.dim() != 2:
            raise ValueError(f"Expected 2D tensor, got {x.dim()}D")
        if x.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {x.shape[1]}")

        self.mean = x.mean(dim=0).to(self.device)  # [dim]
        self.std = x.std(dim=0).to(self.device)    # [dim]

        # Prevent division by zero
        self.std = torch.clamp(self.std, min=1e-6)

        self._fitted = True
        return self

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize: x̃ = (x - μ) / σ

        Args:
            x: [N, dim] or [dim] input tensor

        Returns:
            Normalized tensor
        """
        self._check_fitted()
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        return (x - mean) / std

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Denormalize: x = x̃ * σ + μ

        Args:
            x_norm: [N, dim] or [dim] normalized tensor

        Returns:
            Original scale tensor
        """
        self._check_fitted()
        mean = self.mean.to(x_norm.device)
        std = self.std.to(x_norm.device)
        return x_norm * std + mean

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted. Call fit() first or load from file.")

    def to(self, device: str) -> 'PerDimensionNormalizer':
        """Move normalizer to device."""
        self.device = device
        if self.mean is not None:
            self.mean = self.mean.to(device)
        if self.std is not None:
            self.std = self.std.to(device)
        return self

    def save(self, path: Union[str, Path]) -> None:
        """
        Save normalizer to JSON file.

        Args:
            path: Path to save JSON file
        """
        self._check_fitted()
        config = {
            'method': 'per_dimension',
            'dim': self.dim,
            'groups': {k: list(v) for k, v in self.groups.items()},
            'stats': {
                'mean': self.mean.cpu().tolist(),
                'std': self.std.cpu().tolist(),
            }
        }
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path], device: str = 'cpu') -> 'PerDimensionNormalizer':
        """
        Load normalizer from JSON file.

        Args:
            path: Path to JSON file
            device: Device for tensors

        Returns:
            Loaded normalizer
        """
        with open(path, 'r') as f:
            config = json.load(f)

        if config.get('method') != 'per_dimension':
            raise ValueError(f"Expected method='per_dimension', got '{config.get('method')}'")

        # Convert groups to tuples
        groups = {k: tuple(v) for k, v in config.get('groups', {}).items()}

        normalizer = cls(config['dim'], groups, device)
        normalizer.mean = torch.tensor(config['stats']['mean'], device=device)
        normalizer.std = torch.tensor(config['stats']['std'], device=device)
        normalizer._fitted = True

        return normalizer

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        groups_str = ", ".join(f"{k}:{v}" for k, v in self.groups.items())
        return f"PerDimensionNormalizer(dim={self.dim}, groups={{{groups_str}}}, {status})"


class EncodedICNormalizer:
    """
    Normalizer for encoded IC (79D with sin/cos torsions).

    Structure:
    - bonds (21D): normalized with mean/std
    - angles (20D): normalized with mean/std
    - torsion_sin (19D): pass-through (already in [-1, 1])
    - torsion_cos (19D): pass-through (already in [-1, 1])

    This handles the mixed normalization strategy where periodic components
    (sin/cos) don't need statistical normalization.
    """

    def __init__(
        self,
        n_bonds: int = 21,
        n_angles: int = 20,
        n_torsions: int = 19,
        device: str = 'cpu',
    ):
        """
        Args:
            n_bonds: Number of bond features
            n_angles: Number of angle features
            n_torsions: Number of torsion angles (sin/cos each)
            device: Device for tensors
        """
        self.n_bonds = n_bonds
        self.n_angles = n_angles
        self.n_torsions = n_torsions
        self.device = device

        self.normalize_dim = n_bonds + n_angles  # 41D to normalize
        self.passthrough_dim = 2 * n_torsions    # 38D pass-through
        self.dim = self.normalize_dim + self.passthrough_dim  # 79D total

        self.groups = {
            'bonds': (0, n_bonds),
            'angles': (n_bonds, n_bonds + n_angles),
            'torsion_sin': (n_bonds + n_angles, n_bonds + n_angles + n_torsions),
            'torsion_cos': (n_bonds + n_angles + n_torsions, self.dim),
        }

        # Statistics for bonds+angles only
        self.mean: Optional[torch.Tensor] = None  # [41]
        self.std: Optional[torch.Tensor] = None   # [41]
        self._fitted = False

    def fit(self, x_encoded: torch.Tensor) -> 'EncodedICNormalizer':
        """
        Fit on encoded IC data.

        Only computes statistics for bonds and angles; torsion sin/cos
        are passed through without normalization.

        Args:
            x_encoded: [N, 79] encoded IC tensor

        Returns:
            self
        """
        if x_encoded.shape[1] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {x_encoded.shape[1]}")

        # Only fit on bonds+angles
        x_ba = x_encoded[:, :self.normalize_dim]
        self.mean = x_ba.mean(dim=0).to(self.device)
        self.std = x_ba.std(dim=0).to(self.device)
        self.std = torch.clamp(self.std, min=1e-6)

        self._fitted = True
        return self

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize encoded IC.

        Bonds+angles are standardized; torsion sin/cos pass through unchanged.

        Args:
            x: [N, 79] encoded IC

        Returns:
            Normalized tensor [N, 79]
        """
        self._check_fitted()
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)

        x_ba = x[:, :self.normalize_dim]
        x_torsion = x[:, self.normalize_dim:]

        x_ba_norm = (x_ba - mean) / std
        return torch.cat([x_ba_norm, x_torsion], dim=-1)

    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Denormalize encoded IC.

        Args:
            x_norm: [N, 79] normalized encoded IC

        Returns:
            Denormalized tensor [N, 79]
        """
        self._check_fitted()
        mean = self.mean.to(x_norm.device)
        std = self.std.to(x_norm.device)

        x_ba_norm = x_norm[:, :self.normalize_dim]
        x_torsion = x_norm[:, self.normalize_dim:]

        x_ba = x_ba_norm * std + mean
        return torch.cat([x_ba, x_torsion], dim=-1)

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted. Call fit() first or load from file.")

    def to(self, device: str) -> 'EncodedICNormalizer':
        """Move normalizer to device."""
        self.device = device
        if self.mean is not None:
            self.mean = self.mean.to(device)
        if self.std is not None:
            self.std = self.std.to(device)
        return self

    def save(self, path: Union[str, Path]) -> None:
        """Save normalizer to JSON file."""
        self._check_fitted()
        config = {
            'method': 'encoded_ic',
            'dim': self.dim,
            'n_bonds': self.n_bonds,
            'n_angles': self.n_angles,
            'n_torsions': self.n_torsions,
            'groups': {k: list(v) for k, v in self.groups.items()},
            'stats': {
                'mean': self.mean.cpu().tolist(),
                'std': self.std.cpu().tolist(),
            }
        }
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path], device: str = 'cpu') -> 'EncodedICNormalizer':
        """Load normalizer from JSON file."""
        with open(path, 'r') as f:
            config = json.load(f)

        if config.get('method') != 'encoded_ic':
            raise ValueError(f"Expected method='encoded_ic', got '{config.get('method')}'")

        normalizer = cls(
            n_bonds=config.get('n_bonds', 21),
            n_angles=config.get('n_angles', 20),
            n_torsions=config.get('n_torsions', 19),
            device=device,
        )
        normalizer.mean = torch.tensor(config['stats']['mean'], device=device)
        normalizer.std = torch.tensor(config['stats']['std'], device=device)
        normalizer._fitted = True

        return normalizer

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "not fitted"
        return f"EncodedICNormalizer(dim={self.dim}, normalize={self.normalize_dim}D, passthrough={self.passthrough_dim}D, {status})"
