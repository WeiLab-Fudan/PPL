"""
Base System Class
==================

Abstract base class for molecular systems.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Dict, Any
import torch


@dataclass
class SamplingResult:
    """
    Unified return type for REMD + prior sampling.

    Attributes:
        x_0: Target samples at T_target [N, dim]
        x_1: Prior samples at T_prior [N, dim]
        normalizer: Fitted normalizer for this data
        energies_target: Energies of x_0 samples
        energies_prior: Energies of x_1 samples
        metadata: Additional info (coord_mode, temperatures, etc.)
    """
    x_0: torch.Tensor
    x_1: torch.Tensor
    normalizer: Any  # PerDimensionNormalizer
    energies_target: Optional[torch.Tensor] = None
    energies_prior: Optional[torch.Tensor] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for saving."""
        return {
            'x_0': self.x_0,
            'x_1': self.x_1,
            'energies_target': self.energies_target,
            'energies_prior': self.energies_prior,
            **self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], normalizer: Any) -> 'SamplingResult':
        """Load from dictionary."""
        return cls(
            x_0=data['x_0'],
            x_1=data['x_1'],
            normalizer=normalizer,
            energies_target=data.get('energies_target'),
            energies_prior=data.get('energies_prior'),
            metadata={k: v for k, v in data.items()
                      if k not in ('x_0', 'x_1', 'energies_target', 'energies_prior')},
        )


class BaseSystem(ABC):
    """
    Abstract base for molecular systems.

    Encapsulates system-specific:
    - Energy function creation
    - REMD sampling at T_target
    - Prior sampling at T_prior (direct, no gradual heating)
    - Geometry (COM removal or identity for IC)
    - Normalization strategy

    Subclasses must implement:
    - name: str class attribute
    - get_energy_fn()
    - run_sampling()
    - remove_com()
    - create_normalizer()
    - _sample_at_temperature()
    """

    name: str  # Override in subclass: 'dw4', 'adp', etc.

    def __init__(self, config: 'SystemConfig'):
        """
        Args:
            config: System configuration (DW4SystemConfig, ADPSystemConfig, etc.)
        """
        self.config = config
        self._cache_dir: Optional[Path] = None

    @property
    def cache_dir(self) -> Path:
        """Get cache directory for this system."""
        if self._cache_dir is None:
            from ..utils import get_system_cache_dir
            self._cache_dir = get_system_cache_dir(self.name)
        return self._cache_dir

    @cache_dir.setter
    def cache_dir(self, path: Path):
        """Override cache directory."""
        self._cache_dir = Path(path)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def get_energy_fn(self, soft_core: bool = False) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Get energy function for this system.

        Args:
            soft_core: Use soft-core potential to avoid gradient explosion

        Returns:
            energy_fn: Function [batch, dim] -> [batch] energies
        """
        pass

    @abstractmethod
    def run_sampling(self, device: str = 'cuda') -> SamplingResult:
        """
        Run REMD at T_target + direct sampling at T_prior.

        This is the main entry point for data generation.
        Implementations should:
        1. Run REMD at T_target to get x_0
        2. Sample directly at T_prior to get x_1 (NO gradual heating)
        3. Create and fit normalizer on x_0
        4. Return SamplingResult

        Args:
            device: Device for computation

        Returns:
            SamplingResult with x_0, x_1, normalizer, and metadata
        """
        pass

    @abstractmethod
    def remove_com(self, x: torch.Tensor) -> torch.Tensor:
        """
        Remove center of mass from samples.

        For Cartesian systems: subtract mean position per particle
        For IC systems: identity (no COM removal needed)

        Args:
            x: [batch, dim] samples

        Returns:
            x with COM removed
        """
        pass

    def get_remove_com_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Get remove_com as a callable function.

        Returns:
            Function that removes COM from samples
        """
        return self.remove_com

    @abstractmethod
    def create_normalizer(self, x_0: torch.Tensor) -> Any:
        """
        Create normalizer appropriate for this system.

        Args:
            x_0: Target samples to fit normalizer on

        Returns:
            Fitted normalizer (PerDimensionNormalizer)
        """
        pass

    @abstractmethod
    def _sample_at_temperature(
        self,
        T: float,
        n_samples: int,
        device: str,
    ) -> torch.Tensor:
        """
        Sample at a given temperature.

        Used internally for prior sampling at T_prior.

        Args:
            T: Temperature
            n_samples: Number of samples
            device: Device for computation

        Returns:
            samples: [n_samples, dim]
        """
        pass

    def run_heating(
        self,
        x_0: torch.Tensor,
        device: str = 'cuda',
    ) -> torch.Tensor:
        """
        Generate prior samples.

        Default: Sample directly at T_prior (NO gradual heating).
        Subclasses can override for special cases.

        Args:
            x_0: Target samples (for reference, e.g., count)
            device: Device for computation

        Returns:
            x_1: Prior samples at T_prior
        """
        return self._sample_at_temperature(
            T=self.config.T_prior,
            n_samples=len(x_0),
            device=device,
        )

    def wrap_energy_with_denorm(
        self,
        energy_fn: Callable,
        normalizer: Any,
        device: str,
        *,
        clip_norm: Optional[float] = 3.0,
    ) -> Callable:
        """
        Wrap energy function to handle normalized inputs.

        Args:
            energy_fn: Original energy function
            normalizer: Normalizer to use for denormalization
            device: Device for normalizer
            clip_norm: Clamp range for normalized inputs (kw-only). Default 3.0
                (matches legacy hardcoded behavior). RWTB passes None to
                disable clipping so importance weights are unbiased on
                out-of-distribution endpoints.

        Returns:
            Wrapped energy function that accepts normalized inputs
        """
        normalizer_device = normalizer.to(device)

        def wrapped(x_norm: torch.Tensor) -> torch.Tensor:
            if clip_norm is not None:
                x_norm = torch.clamp(x_norm, -float(clip_norm), float(clip_norm))
            x = normalizer_device.denormalize(x_norm)
            return energy_fn(x)

        return wrapped

    def load_gt_samples(self) -> Optional[torch.Tensor]:
        """
        Load ground truth samples if available.

        Default: Return None. Subclasses can override.

        Returns:
            GT samples or None
        """
        return None

    def load_gt_energies(
        self,
        energy_fn: Optional[Callable] = None,
    ) -> Optional[torch.Tensor]:
        """
        Load or compute GT energies.

        Args:
            energy_fn: Energy function (if need to compute from samples)

        Returns:
            GT energies or None
        """
        gt_samples = self.load_gt_samples()
        if gt_samples is None:
            return None

        if energy_fn is None:
            energy_fn = self.get_energy_fn()

        with torch.no_grad():
            return energy_fn(gt_samples)
