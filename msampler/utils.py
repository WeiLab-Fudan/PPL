"""
Utility Functions
=================

Common utilities for the molecular sampling pipeline.

Includes:
- seed_everything: Set all random seeds for reproducibility
- REMDCache: Cache REMD sampling results based on config hash
"""

import os
import random
import hashlib
import json
from datetime import timedelta
from pathlib import Path
from typing import Dict, Any, Callable, Optional, Union
from dataclasses import asdict

import torch
import numpy as np


def deterministic_subset_indices(
    population_size: int,
    sample_size: int,
    *,
    seed: int,
    stream: int = 0,
) -> torch.Tensor:
    """Return a CPU permutation prefix independent of process-local RNG state."""
    population_size = int(population_size)
    sample_size = int(sample_size)
    if population_size < 0 or sample_size < 0 or sample_size > population_size:
        raise ValueError(
            f"Invalid subset size {sample_size} for population {population_size}"
        )
    generator = torch.Generator(device='cpu')
    generator.manual_seed(int(seed) + 1_000_003 * int(stream))
    return torch.randperm(population_size, generator=generator)[:sample_size]


def tensor_content_sha256(value: torch.Tensor) -> str:
    """Hash a complete tensor including shape and dtype."""
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode('utf-8'))
    digest.update(str(tensor.dtype).encode('utf-8'))
    digest.update(memoryview(tensor.numpy()))
    return digest.hexdigest()


def teacher_ot_cache_metadata(
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    *,
    seed: int,
    normalizer: Any = None,
) -> Dict[str, Any]:
    """Build a content-addressed cache identity for global OT pairing."""
    if len(x_0) != len(x_1):
        raise ValueError(
            f"OT pairing requires equal sample counts, got {len(x_0)} and {len(x_1)}"
        )
    normalizer_metadata: Dict[str, Any]
    if normalizer is None:
        normalizer_metadata = {'type': 'none'}
    else:
        normalizer_metadata = {
            'type': type(normalizer).__name__,
            'mean_sha256': tensor_content_sha256(
                torch.as_tensor(normalizer.mean).reshape(-1)
            ),
            'std_sha256': tensor_content_sha256(
                torch.as_tensor(normalizer.std).reshape(-1)
            ),
        }
    metadata: Dict[str, Any] = {
        'schema_version': 2,
        'seed': int(seed),
        'n_samples': int(len(x_0)),
        'x_0_shape': list(x_0.shape),
        'x_1_shape': list(x_1.shape),
        'x_0_sha256': tensor_content_sha256(x_0),
        'x_1_sha256': tensor_content_sha256(x_1),
        'normalizer': normalizer_metadata,
    }
    canonical = json.dumps(metadata, sort_keys=True, separators=(',', ':'))
    metadata['cache_key'] = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return metadata


def seed_everything(seed: int = 42) -> None:
    """
    Set all random seeds for reproducibility.

    Sets seeds for:
    - Python random module
    - NumPy random
    - PyTorch CPU/CUDA
    - CUDNN deterministic mode

    Args:
        seed: Random seed value (default: 42)
    """
    # Python random
    random.seed(seed)

    # Environment variable (for some libraries)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU

        # CUDNN deterministic (may reduce performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_config_hash(config_dict: Dict[str, Any]) -> str:
    """
    Compute a hash string from config dictionary.

    Args:
        config_dict: Dictionary of config parameters

    Returns:
        8-character hash string
    """
    # Sort keys for consistent ordering
    config_str = json.dumps(config_dict, sort_keys=True)
    hash_obj = hashlib.md5(config_str.encode())
    return hash_obj.hexdigest()[:8]


class REMDCache:
    """
    Cache for REMD sampling results.

    Caches results based on config hash. If the same config is requested,
    loads from cache instead of re-running the expensive REMD sampling.

    Usage:
        cache = REMDCache(buffer_dir)

        # Check if cached
        if cache.exists(config):
            data = cache.load(config)
        else:
            data = run_remd(...)
            cache.save(config, data)
    """

    def __init__(self, buffer_dir: Union[str, Path]):
        """
        Initialize cache.

        Args:
            buffer_dir: Directory for cache files
        """
        self.buffer_dir = Path(buffer_dir)
        self.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.buffer_dir / 'remd_samples.pt'
        self.meta_file = self.buffer_dir / 'remd_cache_meta.json'

    def _get_cache_params(self, config) -> Dict[str, Any]:
        """Extract cacheable parameters from config."""
        system = config.system

        # All sampling knobs that change the data distribution must be included
        params = {
            'system_name': system.name,
            'seed': config.seed,
            'T_target': system.T_target,
            'T_prior': system.T_prior,
            'n_replicas': system.n_replicas,
            'n_iterations': system.n_iterations,
            'dim': system.dim,
            'n_steps_per_iter': system.n_steps_per_iter,
            'remd_dt': system.remd_dt,
            'burn_in_fraction': system.burn_in_fraction,
        }

        # System-specific parameters
        if system.name == 'dw4':
            params.update({
                'dw_a': system.dw_a,
                'dw_b': system.dw_b,
                'dw_offset': system.dw_offset,
                # Prior sampler settings (affect x_1 distribution) - bump when logic changes.
                'prior_sampler': 'langevin_cartesian_v2',
                'prior_hiT_steps': 2000,
                'prior_hiT_dt': 0.001,
                'prior_hiT_grad_clip': 1000.0,
                'prior_remove_com_each_step': True,
            })
        elif system.name == 'adp':
            params.update({
                'coord_mode': system.coord_mode,
                # ``config.seed`` predates the explicit OpenMM seeding path and
                # is retained above for cache-key compatibility.  Record the
                # seed actually passed to OpenMM separately so formal ADP
                # caches cannot claim deterministic sampling when it was None.
                'sampling_seed': getattr(system, 'sampling_seed', None),
            })
            if getattr(system, 'burn_in_iterations', None) is not None:
                params['burn_in_iterations'] = int(system.burn_in_iterations)

        return params

    def get_hash(self, config) -> str:
        """Get hash for config."""
        params = self._get_cache_params(config)
        return compute_config_hash(params)

    def exists(self, config) -> bool:
        """
        Check if valid cache exists for config.

        Args:
            config: TrainConfig object

        Returns:
            True if cache exists and matches config
        """
        if not self.cache_file.exists() or not self.meta_file.exists():
            return False

        # Load meta and check hash
        try:
            with open(self.meta_file, 'r') as f:
                meta = json.load(f)

            current_hash = self.get_hash(config)
            cached_hash = meta.get('config_hash')

            if current_hash == cached_hash:
                print(f"[Cache] Found valid cache (hash={current_hash})")
                return True
            else:
                print(f"[Cache] Hash mismatch: cached={cached_hash}, current={current_hash}")
                return False

        except (json.JSONDecodeError, KeyError) as e:
            print(f"[Cache] Meta file invalid: {e}")
            return False

    def load(self, config) -> Dict[str, Any]:
        """
        Load cached REMD results.

        Args:
            config: TrainConfig object

        Returns:
            Cached data dictionary
        """
        print(f"[Cache] Loading from {self.cache_file}")
        data = torch.load(self.cache_file, weights_only=False)
        return data

    def save(self, config, data: Dict[str, Any]) -> None:
        """
        Save REMD results to cache.

        Args:
            config: TrainConfig object
            data: Data dictionary to cache
        """
        # Save data
        torch.save(data, self.cache_file)

        # Save meta with hash
        params = self._get_cache_params(config)
        config_hash = compute_config_hash(params)

        meta = {
            'config_hash': config_hash,
            'params': params,
        }

        with open(self.meta_file, 'w') as f:
            json.dump(meta, f, indent=2)

        print(f"[Cache] Saved to {self.cache_file} (hash={config_hash})")

    def invalidate(self) -> None:
        """Remove cache files."""
        if self.cache_file.exists():
            self.cache_file.unlink()
        if self.meta_file.exists():
            self.meta_file.unlink()
        print("[Cache] Cache invalidated")

    # ============================================================
    # OT Indices Caching
    # ============================================================

    @property
    def ot_indices_path(self) -> Path:
        """Path to OT indices cache file."""
        return self.buffer_dir / 'ot_indices.pt'

    def has_ot_indices(
        self,
        normalizer_hash: str = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Check if valid OT indices exist.

        Args:
            normalizer_hash: Optional hash to validate against

        Returns:
            True if valid OT indices exist
        """
        if not self.ot_indices_path.exists():
            return False

        if normalizer_hash is not None:
            try:
                data = torch.load(self.ot_indices_path, weights_only=False)
                cached_hash = data.get('normalizer_hash')
                if cached_hash != normalizer_hash:
                    print(f"[OT Cache] Hash mismatch: cached={cached_hash}, current={normalizer_hash}")
                    return False
            except Exception as e:
                print(f"[OT Cache] Load failed: {e}")
                return False
        if metadata is not None:
            try:
                data = torch.load(self.ot_indices_path, weights_only=False)
                if data.get('metadata') != metadata:
                    print("[OT Cache] Content metadata mismatch")
                    return False
            except Exception as e:
                print(f"[OT Cache] Metadata load failed: {e}")
                return False

        return True

    def load_ot_indices(
        self,
        expected_metadata: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """
        Load cached OT indices.

        Returns:
            indices: [N] tensor of OT pairing indices
        """
        print(f"[OT Cache] Loading from {self.ot_indices_path}")
        data = torch.load(self.ot_indices_path, weights_only=False)
        if expected_metadata is not None and data.get('metadata') != expected_metadata:
            raise RuntimeError("OT cache metadata does not match the frozen FM subset")
        return data['indices']

    def save_ot_indices(
        self,
        indices: torch.Tensor,
        normalizer_hash: str = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save OT indices to cache.

        Args:
            indices: [N] tensor of OT pairing indices
            normalizer_hash: Hash of normalizer used for OT computation
        """
        data = {
            'indices': indices.cpu(),
            'method': 'emd',
            'normalizer_hash': normalizer_hash,
            'metadata': metadata,
        }
        temporary = self.ot_indices_path.with_name(
            f'.{self.ot_indices_path.name}.{os.getpid()}.tmp'
        )
        torch.save(data, temporary)
        os.replace(temporary, self.ot_indices_path)
        print(f"[OT Cache] Saved to {self.ot_indices_path}")


# ============================================================
# Cache Directory Management
# ============================================================

def get_cache_dir() -> Path:
    """
    Get the root cache directory.

    Priority:
    1. MSAMPLER_CACHE_DIR environment variable
    2. .cache/ in project root (detected via pyproject.toml)
    3. Fallback to ~/.cache/msampler/

    Returns:
        Path to cache directory (created if needed)
    """
    # 1. Environment variable
    if env_dir := os.environ.get('MSAMPLER_CACHE_DIR'):
        cache = Path(env_dir)
        cache.mkdir(parents=True, exist_ok=True)
        return cache

    # 2. Find project root by looking for pyproject.toml
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / 'pyproject.toml').exists():
            cache = parent / '.cache'
            cache.mkdir(exist_ok=True)
            return cache

    # 3. Fallback to home directory
    fallback = Path.home() / '.cache' / 'msampler'
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_system_cache_dir(system_name: str) -> Path:
    """
    Get cache directory for a specific system.

    Creates directory structure:
        .cache/{system_name}/

    Args:
        system_name: System identifier ('dw4', 'adp', etc.)

    Returns:
        Path to system-specific cache directory
    """
    cache = get_cache_dir() / system_name
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def get_package_root() -> Path:
    """
    Get the msampler package root directory.

    Returns:
        Path to msampler/ directory
    """
    return Path(__file__).parent


def get_project_root() -> Path:
    """
    Get the project root directory (parent of msampler/).

    Returns:
        Path to project root (where data/, scripts/, etc. are located)
    """
    return get_package_root().parent


def download_if_missing(url: str, dest: Path, description: str = "file") -> Path:
    """
    Download a file if it doesn't exist locally.

    Args:
        url: URL to download from
        dest: Destination path
        description: Description for progress message

    Returns:
        Path to the file (downloaded or existing)
    """
    if dest.exists():
        return dest

    print(f"Downloading {description} to {dest}...")
    dest.parent.mkdir(parents=True, exist_ok=True)

    import urllib.request
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"Downloaded {description}")
    except Exception as e:
        raise RuntimeError(f"Failed to download {description} from {url}: {e}")

    return dest


def validate_egnn_checkpoint(
    state_dict: dict,
    config: dict,
    checkpoint_path: str = None
) -> None:
    """
    Validate EGNN checkpoint: config must match state_dict dimensions.

    Raises RuntimeError if mismatch detected. We do NOT auto-adapt because
    the logging system records config values for reproducibility.

    Args:
        state_dict: Model state dict from checkpoint
        config: Config dict from checkpoint (ckpt.get('config', {}))
        checkpoint_path: Optional path for error message
    """
    # Check if this is an EGNN checkpoint
    hidden_dim_key = 'egnn.egnn.gcl_0.node_mlp.0.bias'
    if hidden_dim_key not in state_dict:
        return  # Not EGNN, skip validation

    # Extract dimensions
    actual_hidden_dim = state_dict[hidden_dim_key].shape[0]
    system_cfg = config.get('system', {})
    config_hidden_dim = system_cfg.get('hidden_dim', 64)

    # Validate
    if actual_hidden_dim != config_hidden_dim:
        path_info = f"\n  Checkpoint: {checkpoint_path}" if checkpoint_path else ""
        raise RuntimeError(
            f"EGNN checkpoint config mismatch!\n"
            f"  config.system.hidden_dim = {config_hidden_dim}\n"
            f"  state_dict actual hidden_dim = {actual_hidden_dim}{path_info}\n"
            f"\n"
            f"Why this error?\n"
            f"  We do NOT auto-adapt to mismatched configs because the logging system\n"
            f"  records config values for reproducibility. Auto-adaptation would cause\n"
            f"  logged configs to mismatch actual model architecture, breaking\n"
            f"  experiment tracking and reproducibility.\n"
            f"\n"
            f"Fix: Re-train the model with correct config, or manually patch the\n"
            f"     checkpoint's config dict to match the actual state_dict dimensions."
        )


def run_main_process_step(
    accelerator: Any,
    operation: Callable[[], Any],
    *,
    context: str,
) -> Any:
    """Run a rank-zero-only operation without stranding distributed workers.

    Every rank calls this helper. Rank zero executes ``operation`` and
    broadcasts any serialized error on a dedicated CPU Gloo control group
    with a seven-day timeout so slow serial setup does not trip NCCL watchdogs.
    """
    world_size = int(accelerator.num_processes)
    control_group = None
    if world_size > 1:
        if not (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            raise RuntimeError(
                f"{context}: distributed launch has no initialized process group"
            )
        if int(torch.distributed.get_world_size()) != world_size:
            raise RuntimeError(
                f"{context}: Accelerator world size disagrees with torch.distributed"
            )
        distributed_rank = int(torch.distributed.get_rank())
        if bool(accelerator.is_main_process) != (distributed_rank == 0):
            raise RuntimeError(
                f"{context}: Accelerator main-process identity disagrees with rank {distributed_rank}"
            )
        control_group = torch.distributed.new_group(
            backend='gloo',
            timeout=timedelta(days=7),
        )

    result = None
    error: Optional[str] = None
    try:
        if bool(accelerator.is_main_process):
            try:
                result = operation()
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"

        if world_size > 1:
            message = [error]
            try:
                torch.distributed.broadcast_object_list(
                    message,
                    src=0,
                    group=control_group,
                    device=torch.device('cpu'),
                )
            except BaseException as exc:
                detail = f"; rank-zero operation error was {error}" if error is not None else ""
                raise RuntimeError(
                    f"{context}: failed broadcasting rank-zero completion ({exc}){detail}"
                ) from exc
            if message[0] is not None:
                raise RuntimeError(f"{context}: rank zero failed with {message[0]}")
    finally:
        if control_group is not None:
            torch.distributed.destroy_process_group(control_group)

    return result
