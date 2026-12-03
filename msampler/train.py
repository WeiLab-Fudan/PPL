#!/usr/bin/env python
"""
Unified Training Entry Point
=============================

Single entry point for all training stages:
- remd: REMD sampling (generate target + prior data)
- teacher: OT-FM teacher training
- student: TB student fine-tuning
- rwtb: Reference-Weighted Trajectory Balance fine-tuning
- all: Full pipeline (remd -> teacher -> rwtb)
- eval: Evaluation only

Uses Hugging Face Accelerate for automatic single/multi-GPU support.

Run directory structure:
    runs/
    └── YYYYMMDD_HHMMSS_xxxxxx_dw4/     # <timestamp>_<short_uuid>_<system>
        ├── config.json                  # full config
        ├── teacher/
        │   ├── config.json              # stage config
        │   ├── teacher_best.pt
        │   └── teacher_final.pt
        └── rwtb/
            ├── config.json
            ├── rwtb_best.pt
            └── rwtb_final.pt

Usage:
    # Single GPU
    python -m msampler.train --stage teacher --system.name dw4

    # Multi-GPU with accelerate
    accelerate launch -m msampler.train --stage teacher --system.name dw4
"""
from pathlib import Path
from typing import Optional, Any
import os
import tempfile
import hashlib
import warnings

import tyro
import torch
import numpy as np
from accelerate import Accelerator

from msampler.configs import TrainConfig
from msampler.configs.dw4 import get_dw4_config
from msampler.configs.adp import get_adp_config
from msampler.networks import VelocityNet
from msampler.networks.egnn import EGNNVelocityNet
from msampler.energy_units import (
    reduced_energy_denominator,
    resolve_prior_temperature,
)
from msampler.systems import COMING_SOON_SYSTEMS, get_system
from msampler.trainers import (
    TeacherTrainer,
    StudentTrainer,
    RWTBTrainer,
    StandardNormal,
    HighTempProposal,
    HighTempBoltzmannBase,
)
from msampler.trainers.base import create_run_dir, config_to_dict
from msampler.utils import (
    REMDCache,
    deterministic_subset_indices,
    get_project_root,
    run_main_process_step,
    seed_everything,
    teacher_ot_cache_metadata,
    validate_egnn_checkpoint,
)


# ---------------------------------------------------------------------------
# RWTB helpers (mirror the reference implementation)
# ---------------------------------------------------------------------------

def get_configured_system(config: TrainConfig):
    """Construct a system whose cache follows the explicit run configuration."""

    system = get_system(config.system)
    system.cache_dir = config.data.buffer_dir
    return system


def file_sha256(path: Optional[Path]) -> Optional[str]:
    """SHA-256 of a file. Used to fingerprint reference ckpt + normalizer in
    the RWTB reference buffer's metadata so stale buffers can be rejected."""
    if path is None or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tensor_fingerprint(tensor: Optional[torch.Tensor], n_values: int = 1024) -> Optional[str]:
    """Lightweight fingerprint for proposal pools without hashing huge tensors."""
    if tensor is None:
        return None

    t_cpu = tensor.detach().cpu().contiguous()
    flat = t_cpu.reshape(-1)
    if flat.numel() <= 2 * n_values:
        sample = flat
    else:
        sample = torch.cat([flat[:n_values], flat[-n_values:]], dim=0)

    h = hashlib.sha256()
    h.update(str(tuple(t_cpu.shape)).encode())
    h.update(str(t_cpu.dtype).encode())
    h.update(sample.contiguous().numpy().tobytes())
    return h.hexdigest()


def make_reduced_energy_fn(
    raw_energy_fn,
    config: TrainConfig,
    temperature_override: Optional[float] = None,
):
    """Wrap a raw energy function so callers see dimensionless reduced energy."""
    if temperature_override is not None:
        temperature = float(temperature_override)
    else:
        temperature = float(
            getattr(config.system, 'temperature_kelvin', config.system.T_target)
            if config.rwtb.energy_units == 'kj_per_mol'
            else config.system.T_target
        )
    denominator = reduced_energy_denominator(config, temperature)
    return lambda x: raw_energy_fn(x) / denominator


def _maybe_init_adp_reference_frame(system, config: TrainConfig, data: dict) -> bool:
    """Initialize ADP IC reference frame from cached Cartesian frames when present."""
    if config.system.name != 'adp' or not isinstance(data, dict):
        return False
    xyz = data.get('x_0_xyz')
    if xyz is None or not hasattr(system, 'initialize_reference_frame_from_xyz'):
        return False
    system.initialize_reference_frame_from_xyz(xyz[:1])
    return True


def infer_rwtb_proposal_type(config: TrainConfig, data: dict) -> str:
    """Resolve `config.rwtb.proposal_type='auto'` to a concrete proposal name.

    Currently released systems (`dw4`, `adp`) default to `high_temp_boltzmann`,
    using the REMD `x_1` high-temperature pool with `-E / T_prior` density.
    """
    requested = config.rwtb.proposal_type
    if requested != 'auto':
        return requested
    return 'high_temp_boltzmann'


def load_velocity_model_from_checkpoint(
    checkpoint_path: Path,
    config: TrainConfig,
    device: str,
):
    """Reconstruct a velocity model from a saved checkpoint.

    For EGNN checkpoints, the saved hyperparams in `config.system` are validated
    against the state_dict via `validate_egnn_checkpoint`.
    Returns (model, checkpoint_dict, network_type).
    """
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
    state_dict = checkpoint['model_state_dict']
    checkpoint_config = checkpoint.get('config', {}) or {}
    system_config = checkpoint_config.get('system', {}) or {}
    network_type = system_config.get('network')

    if not network_type:
        if any('egnn' in key or key.startswith('gcl_layers') for key in state_dict):
            network_type = 'egnn'
        else:
            network_type = 'mlp'

    if network_type == 'egnn':
        dim = system_config.get('dim', config.system.dim)
        n_particles = system_config.get('n_particles', config.system.n_particles)
        spatial_dim = system_config.get('spatial_dim', config.system.spatial_dim)

        # Mirror upstream the reference RWTB implementation :
        # auto-detect EGNN dims from state_dict so checkpoints with hidden_dim /
        # time_emb_dim / n_layers / use_film that disagree with the live config
        # still load. Falls back to system_config / config.system when the
        # canonical embedding tensor is missing.
        embedding_key = 'egnn.egnn.embedding.weight'
        if embedding_key in state_dict:
            hidden_dim = int(state_dict[embedding_key].shape[0])
            time_emb_dim = int(state_dict[embedding_key].shape[1])
        else:
            hidden_dim = int(system_config.get('hidden_dim', config.system.hidden_dim))
            time_emb_dim = int(
                system_config.get('time_emb_dim', getattr(config.system, 'time_emb_dim', 32))
            )
        n_layers = sum(
            1 for key in state_dict.keys()
            if key.startswith('egnn.egnn.gcl_') and key.endswith('edge_mlp.0.weight')
        ) or int(system_config.get('n_layers', config.system.n_layers))
        use_film = any(key.startswith('time_mlp.') for key in state_dict)

        # Substitute the inferred hyperparams into the validation copy so a
        # disagreeing in-memory config does not abort the load.
        checkpoint_config = dict(checkpoint_config)
        system_config_for_validation = dict(system_config)
        system_config_for_validation.update({
            'hidden_dim': hidden_dim,
            'n_layers': int(n_layers),
            'time_emb_dim': time_emb_dim,
        })
        checkpoint_config['system'] = system_config_for_validation
        validate_egnn_checkpoint(state_dict, checkpoint_config, str(checkpoint_path))
        model = EGNNVelocityNet(
            dim=dim,
            n_particles=n_particles,
            spatial_dim=spatial_dim,
            hidden_dim=hidden_dim,
            n_layers=int(n_layers),
            time_emb_dim=time_emb_dim,
            use_film=use_film,
        ).to(device)
    else:
        input_weight = state_dict['input_proj.weight']
        hidden_dim = input_weight.shape[0]
        dim = input_weight.shape[1]
        n_layers = sum(
            1 for key in state_dict.keys()
            if 'blocks' in key and 'linear1.weight' in key
        )
        time_emb_dim = state_dict['time_mlp.1.weight'].shape[1]
        model = VelocityNet(
            dim=dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            time_emb_dim=time_emb_dim,
        ).to(device)

    model.load_state_dict(state_dict)
    return model, checkpoint, network_type


def run_stage_remd(config: TrainConfig):
    """
    Run REMD sampling + high-T prior sampling using system abstraction.

    Generates:
    - x_0: Target samples at T_target
    - x_1: Prior samples at T_prior (direct sampling, NOT gradual heating)
    - normalizer: Per-dimension normalization parameters

    Caching:
    - Results are cached based on config hash
    - If config matches, skips expensive REMD sampling
    """
    print("\n" + "=" * 60)
    print("Stage: REMD Sampling + Prior")
    print("=" * 60)

    # Check cache
    cache = REMDCache(config.data.buffer_dir)
    if cache.exists(config):
        print("[Cache] Using cached REMD samples")
        data = cache.load(config)

        # Also load normalizer (generic loader handles Isotropic/PerDimension)
        normalizer_path = config.data.buffer_dir / 'normalizer.json'
        if normalizer_path.exists():
            from msampler.geometry.normalizer import load_normalizer
            normalizer = load_normalizer(normalizer_path, device='cpu')
        else:
            normalizer = None

        return {
            'x_0': data['x_0'],
            'x_1': data['x_1'],
            'normalizer': normalizer,
            'energies_target': data.get('energies_target'),
            'energies_prior': data.get('energies_prior'),
        }

    # Create system from config
    system = get_configured_system(config)
    print(f"System: {system.name}")
    print(f"Cache dir: {system.cache_dir}")

    # Run sampling via system abstraction
    result = system.run_sampling(device=config.device)

    print(f"  x_0: {result.x_0.shape}")
    print(f"  x_1: {result.x_1.shape}")

    # Save normalizer
    normalizer_path = config.data.buffer_dir / 'normalizer.json'
    if hasattr(result.normalizer, 'save'):
        result.normalizer.save(normalizer_path)
        print(f"  Saved normalizer to {normalizer_path}")

    # Print stats
    x_0_norm = result.normalizer.normalize(result.x_0)
    x_1_norm = result.normalizer.normalize(result.x_1)
    print(f"  x_0: mean={result.x_0.mean():.4f}, std={result.x_0.std():.4f}")
    print(f"  x_0_norm: mean={x_0_norm.mean():.4f}, std={x_0_norm.std():.4f}")
    print(f"  x_1: mean={result.x_1.mean():.4f}, std={result.x_1.std():.4f}")
    print(f"  x_1_norm: mean={x_1_norm.mean():.4f}, std={x_1_norm.std():.4f}")

    # Prepare save data
    T_target = config.system.T_target
    T_prior = config.system.T_prior

    save_data = {
        'x_0': result.x_0,
        'x_1': result.x_1,
        'energies_target': result.energies_target,
        'energies_prior': result.energies_prior,
        'T_target': T_target,
        'T_prior': T_prior,
        'coord_mode': result.metadata.get('coord_mode', 'cartesian'),
        'normalizer_path': str(normalizer_path),
    }

    # Add XYZ if available (for ADP)
    if 'x_0_xyz' in result.metadata:
        save_data['x_0_xyz'] = result.metadata['x_0_xyz']
        save_data['x_1_xyz'] = result.metadata['x_1_xyz']

    # Add x_1_pool if available (for download mode with Harmonic Prior)
    if 'x_1_pool' in result.metadata:
        save_data['x_1_pool'] = result.metadata['x_1_pool']
        print(f"  x_1_pool: {result.metadata['x_1_pool'].shape}")

    # Save with cache metadata
    cache.save(config, save_data)

    return {
        'x_0': result.x_0,
        'x_1': result.x_1,
        'normalizer': result.normalizer,
        'energies_target': result.energies_target,
        'energies_prior': result.energies_prior,
    }


def select_paired_fm_view(
    x_0: torch.Tensor,
    x_1: torch.Tensor,
    config: TrainConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the deterministic matched endpoint view requested by the config."""

    if len(x_0) != len(x_1):
        raise ValueError(
            f"Paired proxy requires equal x_0/x_1 counts, got "
            f"{len(x_0)} and {len(x_1)}"
        )
    paired_limit = min(int(config.system.n_samples), len(x_0))
    if paired_limit == len(x_0):
        return x_0, x_1
    indices = deterministic_subset_indices(
        len(x_0),
        paired_limit,
        seed=config.seed,
        stream=2,
    ).to(x_0.device)
    return x_0[indices], x_1[indices]


def run_stage_teacher(config: TrainConfig, run_dir: Path = None, accelerator: Optional[Accelerator] = None):
    """
    Train OT-FM teacher model.

    Uses system abstraction for energy function and denormalization.
    Supports sin/cos torsion encoding for ADP (79D instead of 60D).
    Uses Accelerate for automatic single/multi-GPU support.

    Args:
        config: Training configuration
        run_dir: Optional run directory (auto-created if None)
        accelerator: Optional Accelerator instance (created if None)
    """
    # Create accelerator if not provided
    if accelerator is None:
        accelerator = Accelerator()

    # Convenience aliases
    device = accelerator.device
    is_main = accelerator.is_main_process

    if is_main:
        print("\n" + "=" * 60)
        print("Stage: Teacher Training (OT-FM)")
        print("=" * 60)
        print(f"Device: {device}")
        print(f"Num processes: {accelerator.num_processes}")
        if accelerator.num_processes > 1:
            print(f"Distributed type: {accelerator.distributed_type}")

    # Create system from config
    system = get_configured_system(config)

    # Check if using sin/cos torsion encoding (ADP-specific)
    use_sincos = config.system.use_sincos_torsion
    if use_sincos:
        from msampler.geometry import TorsionEncoder, EncodedICNormalizer
        torsion_encoder = TorsionEncoder()
        print(f"Using sin/cos torsion encoding: 60D raw IC → 79D encoded IC")

    # Load data from remd_samples.pt
    remd_path = config.data.buffer_dir / 'remd_samples.pt'

    if remd_path.exists():
        data_path = remd_path
    else:
        print(f"No samples found at {remd_path}")
        print("Running REMD first...")
        run_stage_remd(config)
        data_path = remd_path

    data = torch.load(data_path, weights_only=False)
    if _maybe_init_adp_reference_frame(system, config, data):
        print("Initialized ADP IC reference frame from cached Cartesian structures")

    # Check for format: REMD (samples, samples_prior), paired (x_0, x_1), or old (trajectories)
    if 'samples' in data:
        # New REMD format with large-scale prior pool
        x_0_all = data['samples']  # [6.75M, D] - all target samples
        x_1_pool = data.get('samples_prior', None)  # [10M, D] - all prior samples (optional)
        coord_mode = 'cartesian'  # REMD is always Cartesian
        T_target = data.get('temperatures', [1.0])[0]
        T_prior = data.get('temperatures', [10.0])[-1]

        print(f"REMD format detected:")
        print(f"  Target samples: {len(x_0_all)}")
        if x_1_pool is not None:
            print(f"  Prior pool: {len(x_1_pool)}")

        # CRITICAL: Transfer to GPU immediately to avoid CPU memory copies
        x_0_all = x_0_all.to(device)
        if x_1_pool is not None:
            x_1_pool = x_1_pool.to(device)

        # Subsample FM training data (50k for better coverage than 10k)
        n_fm_samples = min(50000, len(x_0_all))  # Use 50k or all if less
        print(f"Subsampling {n_fm_samples} samples for FM training...")

        idx_subsample = deterministic_subset_indices(
            len(x_0_all),
            n_fm_samples,
            seed=config.seed,
            stream=0,
        ).to(device)
        x_0 = x_0_all[idx_subsample]  # [50k, D]

        if x_1_pool is not None:
            prior_indices = deterministic_subset_indices(
                len(x_1_pool),
                n_fm_samples,
                seed=config.seed,
                stream=1,
            ).to(device)
            x_1 = x_1_pool[prior_indices]  # [50k, D]
            x_1_pool_full = x_1_pool
            print(f"  Full prior pool reserved for TB: {len(x_1_pool_full)}")
        else:
            # No prior pool - generate perturbed samples as prior
            # For LJ systems, pure Gaussian causes energy explosion due to particle overlaps
            # Use conditional flow matching approach: prior = target + noise * scale
            noise_scale = getattr(config.system, 'prior_noise_scale', 0.5)
            print(f"  No prior pool - generating perturbed prior with noise_scale={noise_scale}")
            remove_com_fn = system.get_remove_com_fn()
            noise_generator = torch.Generator(device='cpu')
            noise_generator.manual_seed(int(config.seed) + 2_000_006)
            noise = torch.randn(
                tuple(x_0.shape),
                generator=noise_generator,
                dtype=x_0.dtype,
                device='cpu',
            ).to(device)
            x_1 = x_0 + noise * noise_scale
            if remove_com_fn is not None:
                x_1 = remove_com_fn(x_1)
            x_1_pool_full = None

        print(f"  FM training pairs: {len(x_0)} x_0, {len(x_1)} x_1")

    elif 'x_0' in data and 'x_1' in data:
        # Paired format (from download mode or REMD)
        x_0 = data['x_0'].to(device)
        x_1 = data['x_1'].to(device)
        pool_size = len(x_0)
        x_0, x_1 = select_paired_fm_view(x_0, x_1, config)
        if len(x_0) < pool_size:
            print(
                f"  Deterministic paired FM view: {len(x_0)}/"
                f"{pool_size} proxy endpoints"
            )
        coord_mode = data.get('coord_mode', 'cartesian')
        T_target = data.get('T_target', config.system.T_target)
        T_prior = data.get('T_prior', config.system.T_prior)

        # Check for x_1_pool (from download mode with Harmonic Prior)
        if 'x_1_pool' in data:
            x_1_pool_full = data['x_1_pool'].to(device)
            print(f"  Prior pool loaded: {len(x_1_pool_full)} samples")
        else:
            x_1_pool_full = None
    elif 'trajectories' in data:
        # Old format (heating trajectories)
        trajectories = data['trajectories'].to(device)
        x_0 = trajectories[:, 0]
        x_1 = trajectories[:, -1]
        x_1_pool_full = None
        coord_mode = data.get('coord_mode', 'cartesian')
        T_target = data.get('T_start', 300.0)
        T_prior = data.get('T_end', 3000.0)
    else:
        raise ValueError(f"Unknown data format in {data_path}")

    print(f"Loaded {len(x_0)} samples")
    print(f"  Coordinate mode: {coord_mode}")
    print(f"  T_target: {T_target}, T_prior: {T_prior}")
    print(f"  x_0 shape: {x_0.shape}, x_1 shape: {x_1.shape}")

    # Apply sin/cos encoding if enabled
    if use_sincos:
        print("Encoding torsions with sin/cos...")
        x_0_raw = x_0  # Keep raw for energy computation
        x_1_raw = x_1
        x_0 = torsion_encoder.encode(x_0)
        x_1 = torsion_encoder.encode(x_1)
        print(f"  x_0 encoded: {x_0.shape}, x_1 encoded: {x_1.shape}")

    # Load or create normalizer
    if use_sincos:
        # Use EncodedICNormalizer for sin/cos mode
        normalizer_path = config.data.buffer_dir / 'normalizer_encoded.json'
        # All DDP ranks reach this point with the same encoded endpoint pool.
        # Only rank zero may create the shared JSON; publishing via os.replace
        # prevents another rank (or a resumed reader) from observing a partial
        # file.  Every rank loads the identical published artifact afterwards.
        def materialize_encoded_normalizer() -> None:
            if normalizer_path.exists():
                return
            fitted_normalizer = EncodedICNormalizer(device='cpu')
            fitted_normalizer.fit(x_0)
            normalizer_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{normalizer_path.name}.",
                suffix=".tmp",
                dir=normalizer_path.parent,
            )
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            try:
                fitted_normalizer.save(temporary_path)
                os.replace(temporary_path, normalizer_path)
            finally:
                temporary_path.unlink(missing_ok=True)
            print(f"Fitted and saved encoded normalizer to {normalizer_path}")

        run_main_process_step(
            accelerator,
            materialize_encoded_normalizer,
            context="encoded normalizer materialization",
        )
        normalizer = EncodedICNormalizer.load(normalizer_path, device='cpu')
        if is_main and normalizer_path.exists():
            print(f"Loaded encoded normalizer from {normalizer_path}")

        # Normalize data
        x_0_norm = normalizer.normalize(x_0)
        x_1_norm = normalizer.normalize(x_1)
        print(f"  x_0 raw: mean={x_0.mean():.4f}, std={x_0.std():.4f}")
        print(f"  x_0 norm: mean={x_0_norm.mean():.4f}, std={x_0_norm.std():.4f}")
        print(f"  x_1 raw: mean={x_1.mean():.4f}, std={x_1.std():.4f}")
        print(f"  x_1 norm: mean={x_1_norm.mean():.4f}, std={x_1_norm.std():.4f}")
    else:
        # Use generic normalizer loader (handles Isotropic/PerDimension)
        normalizer_path = config.data.buffer_dir / 'normalizer.json'
        if normalizer_path.exists():
            from msampler.geometry.normalizer import load_normalizer
            normalizer = load_normalizer(normalizer_path, device='cpu')
            print(f"Loaded normalizer from {normalizer_path}")

            # Normalize data
            x_0_norm = normalizer.normalize(x_0)
            x_1_norm = normalizer.normalize(x_1)
            print(f"  x_0 raw: mean={x_0.mean():.4f}, std={x_0.std():.4f}")
            print(f"  x_0 norm: mean={x_0_norm.mean():.4f}, std={x_0_norm.std():.4f}")
            print(f"  x_1 raw: mean={x_1.mean():.4f}, std={x_1.std():.4f}")
            print(f"  x_1 norm: mean={x_1_norm.mean():.4f}, std={x_1_norm.std():.4f}")
        else:
            print("Warning: No normalizer found, using raw data")
            normalizer = None
            x_0_norm = x_0
            x_1_norm = x_1

    # Get energy function from system
    energy_fn = system.get_energy_fn()

    # Wrap energy with denormalization using system abstraction
    if normalizer is not None:
        if use_sincos:
            # For sin/cos mode, need to decode back to raw IC before energy
            energy_fn_for_eval = system.wrap_energy_with_sincos(
                energy_fn, normalizer, torsion_encoder, device
            )
        else:
            energy_fn_for_eval = system.wrap_energy_with_denorm(energy_fn, normalizer, device)
    else:
        energy_fn_for_eval = energy_fn

    # Compute sample energies for reference (on raw data)
    with torch.no_grad():
        if use_sincos:
            E_0_sample = energy_fn(x_0_raw[:100].to(device)).mean().item()
            E_1_sample = energy_fn(x_1_raw[:100].to(device)).mean().item()
        else:
            E_0_sample = energy_fn(x_0[:100].to(device)).mean().item()
            E_1_sample = energy_fn(x_1[:100].to(device)).mean().item()
    print(f"  x_0 energy (raw): {E_0_sample:.2f} kT")
    print(f"  x_1 energy (raw): {E_1_sample:.2f} kT")

    # Load GT energies for evaluation
    gt_energies = None
    gt_path = config.data.gt_path
    if gt_path is not None and gt_path.exists():
        if gt_path.suffix == '.npy':
            print(f"Loading GT from {gt_path}...")
            gt_samples = np.load(gt_path)
            gt_samples = torch.from_numpy(gt_samples).float()

            # Flatten if needed
            if gt_samples.ndim == 3:
                gt_samples = gt_samples.reshape(gt_samples.shape[0], -1)
            n_gt = min(10000, len(gt_samples))
            with torch.no_grad():
                gt_energies = energy_fn(gt_samples[:n_gt].to(device)).cpu()
            print(f"  GT Energy: {gt_energies.mean():.2f} ± {gt_energies.std():.2f} kT")
        else:
            gt_data = torch.load(gt_path, weights_only=False)
            gt_energies = gt_data.get('energies')
            if gt_energies is None:
                gt_energies = gt_data.get('energies_target')
                if gt_energies is not None:
                    print("  Using cached energies_target as GT energies")
            if gt_energies is None:
                # Fall back to computing energies from target samples
                x_0_for_gt = x_0_raw if use_sincos else x_0
                n_gt = min(10000, len(x_0_for_gt))
                with torch.no_grad():
                    gt_energies = energy_fn(x_0_for_gt[:n_gt].to(device)).cpu()
                print(f"  GT Energy (from x_0): {gt_energies.mean():.2f} ± {gt_energies.std():.2f} kT")
    else:
        # Use target energies as pseudo-GT
        # NOTE: REMD stores energies in kJ/mol, convert to kT
        gt_energies_raw = data.get('energies_target')
        if gt_energies_raw is not None:
            kB_kJmolK = 8.314462618e-3  # kJ/(mol*K)
            T = config.system.T_target
            kT = kB_kJmolK * T  # kJ/mol
            gt_energies = gt_energies_raw / kT  # Convert to kT units
            print(f"  Using REMD target as GT: {gt_energies.mean():.2f} ± {gt_energies.std():.2f} kT")

    # Create model based on config.system.network
    network_type = getattr(config.system, 'network', 'mlp')
    if network_type == 'egnn':
        model = EGNNVelocityNet(
            dim=config.system.dim,
            n_particles=config.system.n_particles,
            spatial_dim=config.system.spatial_dim,
            hidden_dim=getattr(config.system, 'hidden_dim', 64),
            n_layers=getattr(config.system, 'n_layers', 4),
        ).to(device)
        print(f"Using EGNN network (SE(3) equivariant)")
    else:
        model = VelocityNet.from_config(config).to(device)
        print(f"Using VelocityNet (MLP)")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create run directory if not provided
    if run_dir is None:
        run_dir = create_run_dir(Path('runs'), config.system.name, config.run_name)

    # For IC systems, ODE integration can drift outside bgflow's valid IC domain after denormalization.
    # Projecting back to the domain each step stabilizes evaluation and avoids catastrophic energies.
    post_step_fn = None
    if normalizer is not None and config.system.geometry == 'internal':
        if use_sincos:
            # For sin/cos mode: project sin/cos back to unit circle
            def post_step_fn(x_norm: torch.Tensor) -> torch.Tensor:
                x_denorm = normalizer.denormalize(torch.clamp(x_norm, -6.0, 6.0))
                # Project sin/cos to unit circle (normalize the vector)
                n_bonds, n_angles = 21, 20
                torsion_start = n_bonds + n_angles
                sin_t = x_denorm[:, torsion_start:torsion_start + 19]
                cos_t = x_denorm[:, torsion_start + 19:]
                norm = torch.sqrt(sin_t**2 + cos_t**2 + 1e-8)
                sin_t_proj = sin_t / norm
                cos_t_proj = cos_t / norm
                x_proj = torch.cat([x_denorm[:, :torsion_start], sin_t_proj, cos_t_proj], dim=-1)
                return normalizer.normalize(x_proj)
        else:
            from msampler.geometry import project_bgflow_ic_60d

            def post_step_fn(x_norm: torch.Tensor) -> torch.Tensor:
                x_raw = normalizer.denormalize(torch.clamp(x_norm, -6.0, 6.0))
                x_raw = project_bgflow_ic_60d(x_raw, normalize_angles=True)
                x_norm = normalizer.normalize(x_raw)
                return torch.clamp(x_norm, -6.0, 6.0)
    elif normalizer is not None and config.system.geometry == 'euclidean':
        # For Euclidean systems in normalized space, clamp to avoid trajectory drift far
        # outside the training distribution (helps TB stability).
        clip_norm = config.teacher.clip_norm
        if clip_norm is not None:
            clip_norm = float(clip_norm)

            def post_step_fn(x_norm: torch.Tensor) -> torch.Tensor:
                return torch.clamp(x_norm, -clip_norm, clip_norm)

    # Create compute_xyz_fn for clash detection (ADP IC mode only)
    compute_xyz_fn = None
    if config.system.geometry == 'internal':
        # Get IC geometry from system
        ic_geometry = system.ic_geometry if hasattr(system, 'ic_geometry') else None
        if ic_geometry is not None:
            if use_sincos:
                def compute_xyz_fn(x_norm: torch.Tensor) -> torch.Tensor:
                    """Convert normalized 79D sin/cos IC to XYZ."""
                    x_encoded = normalizer.denormalize(torch.clamp(x_norm, -3.0, 3.0))
                    x_raw = torsion_encoder.decode(x_encoded)
                    xyz, _ = ic_geometry.ic_to_cartesian(x_raw)
                    return xyz
            else:
                def compute_xyz_fn(x_norm: torch.Tensor) -> torch.Tensor:
                    """Convert normalized 60D IC to XYZ."""
                    x_raw = normalizer.denormalize(torch.clamp(x_norm, -3.0, 3.0))
                    xyz, _ = ic_geometry.ic_to_cartesian(x_raw)
                    return xyz

    # ============================================================
    # OT Indices: Precompute or Load from Cache
    # ============================================================
    ot_indices = None
    if config.teacher.use_ot:
        cache = REMDCache(config.data.buffer_dir)
        ot_metadata = teacher_ot_cache_metadata(
            x_0_norm,
            x_1_norm,
            seed=config.seed,
            normalizer=normalizer,
        )
        ot_key = ot_metadata["cache_key"]
        if accelerator.num_processes > 1:
            if not (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                raise RuntimeError("Multi-GPU OT setup requires initialized torch.distributed")
            rank_keys = [None] * accelerator.num_processes
            torch.distributed.all_gather_object(rank_keys, ot_key)
            if len(set(rank_keys)) != 1:
                raise RuntimeError(
                    "FM training subsets differ across ranks; refusing unsafe OT cache reuse"
                )

        def prepare_ot_cache() -> None:
            if not cache.has_ot_indices(ot_key, metadata=ot_metadata):
                print("[OT] Computing global OT pairing once on rank zero...")
                from msampler.ode.pairing import compute_global_ot_pairing

                ot_indices_main = compute_global_ot_pairing(x_0_norm, x_1_norm)
                cache.save_ot_indices(
                    ot_indices_main,
                    ot_key,
                    metadata=ot_metadata,
                )
                print("[OT] OT indices saved to cache.")

        run_main_process_step(
            accelerator,
            prepare_ot_cache,
            context="teacher global OT cache materialization",
        )
        print("[OT] Loading frozen global pairing...")
        ot_indices = cache.load_ot_indices(expected_metadata=ot_metadata).to(device)

    # Multi-GPU wrapper via accelerator (handles DDP automatically).  Keep
    # DDP's default find_unused_parameters=False so a genuinely disconnected
    # trainable branch still fails loudly.  EGNNVelocityNet marks only its
    # architecture-proven feature-only output parameters non-trainable before
    # this prepare call.
    ddp_model = None
    if accelerator.num_processes > 1:
        ddp_model = accelerator.prepare(model)
        if is_main:
            print(f"Using {accelerator.num_processes} GPUs ({accelerator.distributed_type})")

    # Create trainer with normalized data
    trainer = TeacherTrainer(
        config=config,
        model=model,
        energy_fn=energy_fn_for_eval,
        x_0=x_0_norm,
        x_1=x_1_norm,
        device=device,
        gt_energies=gt_energies,
        run_dir=run_dir,
        remove_com_fn=system.remove_com,  # From system abstraction
        post_step_fn=post_step_fn,
        compute_xyz_fn=compute_xyz_fn,  # For clash detection
        ot_indices=ot_indices,  # Precomputed OT pairing
        ddp_model=ddp_model,  # DDP-wrapped model (via accelerator)
        rank=accelerator.process_index,  # Process rank from accelerator
        world_size=accelerator.num_processes,  # Total processes from accelerator
    )

    # Train
    trainer.train()

    return model, run_dir


def select_off_policy_x0(
    data: dict,
    system: Any,
    config: TrainConfig,
) -> torch.Tensor:
    """
    Select x0 samples for off-policy TB.

    Prefers REMD x0 when available; falls back to GT samples if configured.
    """
    source = getattr(config.student, 'off_policy_x0_source', 'auto')
    x0 = None

    if source in ('auto', 'remd'):
        if 'samples' in data:
            x0 = data['samples']
        elif 'x_0' in data:
            x0 = data['x_0']
        elif 'trajectories' in data:
            x0 = data['trajectories'][:, 0]

    if x0 is None and source in ('auto', 'gt'):
        gt_path = config.data.gt_path
        if gt_path is not None and gt_path.exists():
            if gt_path.suffix == '.npy':
                x0 = torch.from_numpy(np.load(gt_path)).float()
            else:
                gt_data = torch.load(gt_path, weights_only=False)
                if 'samples' in gt_data:
                    x0 = gt_data['samples']
                elif 'x_0' in gt_data:
                    x0 = gt_data['x_0']
                else:
                    raise RuntimeError(
                        f"GT file {gt_path} missing 'samples' or 'x_0' for off-policy TB."
                    )
        else:
            x0 = system.load_gt_samples()

    if x0 is None:
        raise RuntimeError(
            "Off-policy TB requires x0 samples. "
            "Run REMD to populate x0 or provide GT samples."
        )

    if x0.ndim == 3:
        x0 = x0.reshape(x0.shape[0], -1)

    x0 = system.remove_com(x0)

    return x0


def run_stage_student(
    config: TrainConfig,
    run_dir: Path = None,
    accelerator: Optional[Accelerator] = None,
):
    """
    Train TB student model (fine-tune from teacher).

    Uses system abstraction for energy function and denormalization.
    """
    print("\n" + "=" * 60)
    print("Stage: Student Training (TB)")
    print("=" * 60)

    if accelerator is None:
        mixed_precision = 'fp16' if getattr(config.student, 'use_fp16', False) else 'no'
        accelerator = Accelerator(mixed_precision=mixed_precision)

    device = accelerator.device

    # Create system from config
    system = get_configured_system(config)

    # Load teacher
    teacher_path = config.data.teacher_path
    if teacher_path is None or not teacher_path.exists():
        # Try to find teacher in run_dir
        if run_dir is not None:
            teacher_path = run_dir / 'teacher' / 'teacher_best.pt'
        else:
            teacher_path = config.data.model_dir / 'teacher_best.pt'

    if not teacher_path.exists():
        print(f"Teacher model not found at {teacher_path}")
        print("Please train teacher first or specify --data.teacher-path")
        return None, run_dir

    print(f"Loading teacher from {teacher_path}")
    teacher_data = torch.load(teacher_path, weights_only=False)

    # Guardrail: a very early checkpoint can look "valid" but be effectively untrained.
    teacher_epoch = teacher_data.get("epoch", None)
    if teacher_epoch is not None:
        try:
            teacher_epoch = int(teacher_epoch)
            if teacher_epoch < 10:
                print(
                    f"Warning: teacher checkpoint is very early (epoch={teacher_epoch}). "
                    "If TB loss/energies explode, retrain teacher and/or point --data.teacher-path "
                    "to a fully trained run checkpoint."
                )
        except Exception:
            pass

    # Auto-detect model architecture from checkpoint
    state_dict = teacher_data['model_state_dict']

    # Detect network type from checkpoint config or state_dict keys
    teacher_config = teacher_data.get('config', {})
    teacher_system = teacher_config.get('system', {})
    network_type = teacher_system.get('network', None)

    # Fallback: detect from state_dict keys
    if network_type is None:
        if 'egnn.gcl_layers.0.edge_mlp.0.weight' in state_dict:
            network_type = 'egnn'
        else:
            network_type = 'mlp'

    print(f"Detected network type: {network_type}")

    if network_type == 'egnn':
        # Extract EGNN architecture from config or use defaults
        dim = teacher_system.get('dim', config.system.dim)
        n_particles = teacher_system.get('n_particles', config.system.n_particles)
        spatial_dim = teacher_system.get('spatial_dim', config.system.spatial_dim)
        hidden_dim = teacher_system.get('hidden_dim', 64)
        n_layers = teacher_system.get('n_layers', 4)

        print(f"EGNN: dim={dim}, n_particles={n_particles}, spatial_dim={spatial_dim}, hidden={hidden_dim}, layers={n_layers}")

        # Validate teacher checkpoint config matches state_dict (raises RuntimeError on mismatch)
        validate_egnn_checkpoint(state_dict, teacher_config, str(teacher_path))

        # Create teacher and student with EGNN
        teacher = EGNNVelocityNet(
            dim=dim, n_particles=n_particles, spatial_dim=spatial_dim,
            hidden_dim=hidden_dim, n_layers=n_layers,
        ).to(device)
        teacher.load_state_dict(state_dict)
        teacher.eval()

        student = EGNNVelocityNet(
            dim=dim, n_particles=n_particles, spatial_dim=spatial_dim,
            hidden_dim=hidden_dim, n_layers=n_layers,
        ).to(device)
        student.load_state_dict(state_dict)
    else:
        # VelocityNet: detect architecture from state_dict
        input_weight = state_dict['input_proj.weight']
        dim = input_weight.shape[1]
        hidden_dim = input_weight.shape[0]
        n_layers = sum(1 for k in state_dict.keys() if 'blocks' in k and 'linear1.weight' in k)
        time_emb_dim = state_dict['time_mlp.1.weight'].shape[1]

        print(f"VelocityNet: dim={dim}, hidden={hidden_dim}, layers={n_layers}, time_emb={time_emb_dim}")

        teacher = VelocityNet(dim=dim, hidden_dim=hidden_dim, n_layers=n_layers, time_emb_dim=time_emb_dim).to(device)
        teacher.load_state_dict(state_dict)
        teacher.eval()

        student = VelocityNet(dim=dim, hidden_dim=hidden_dim, n_layers=n_layers, time_emb_dim=time_emb_dim).to(device)
        student.load_state_dict(state_dict)

    print(f"Teacher best E: {teacher_data.get('best_E_mean', 'N/A')}")
    print(f"Student initialized from teacher")

    # IMPORTANT: Update config to match actual model architecture from teacher
    # This ensures checkpoint saves correct hidden_dim/n_layers/network for eval loading
    config.system.hidden_dim = hidden_dim
    config.system.n_layers = n_layers
    config.system.network = network_type  # Critical: save correct network type for eval

    # Load prior samples from remd_samples.pt
    remd_path = config.data.buffer_dir / 'remd_samples.pt'
    if not remd_path.exists():
        print(f"REMD samples not found at {remd_path}")
        print("Please run REMD first")
        return None, run_dir

    data = torch.load(remd_path, weights_only=False)

    off_policy_enabled = getattr(config.student, 'off_policy_enabled', False)
    x_0 = None
    if off_policy_enabled:
        x_0 = select_off_policy_x0(data, system, config)
        print(f"Loaded {len(x_0)} off-policy x0 samples")

    # Check for format: REMD (samples, samples_prior), paired (x_0, x_1), or old format
    if 'samples_prior' in data:
        # New REMD format with large-scale prior pool
        x_1 = data['samples_prior']  # [10M, D] - full prior pool for TB
        coord_mode = 'cartesian'
        T_target = data.get('temperatures', [1.0])[0]
        T_prior = data.get('temperatures', [10.0])[-1]
        x_1_pool = x_1  # Use full prior pool for online TB
    elif 'x_0' in data and 'x_1' in data:
        # Paired format
        x_1 = data['x_1']  # Prior samples
        coord_mode = data.get('coord_mode', 'cartesian')
        T_target = data.get('T_target', config.system.T_target)
        T_prior = data.get('T_prior', config.system.T_prior)
        # Load larger prior pool for TB online (if available)
        x_1_pool = data.get('x_1_pool', None)
    else:
        raise ValueError(f"Expected REMD or paired format in {remd_path}")

    print(f"Loaded {len(x_1)} prior samples")
    if x_1_pool is not None:
        print(f"  Prior pool for TB online: {len(x_1_pool)}")
    print(f"  Coordinate mode: {coord_mode}")
    print(f"  T_target: {T_target}, T_prior: {T_prior}")

    # Auto-detect sin/cos mode from model dimension
    use_sincos = (dim == 79)
    torsion_encoder = None

    if use_sincos:
        print("Detected sin/cos mode (79D)")
        from msampler.geometry.internal_coords import TorsionEncoder
        torsion_encoder = TorsionEncoder()

        # Encode prior samples from 60D to 79D
        x_1 = torsion_encoder.encode(x_1)
        print(f"  x_1 encoded: {x_1.shape}")

        if x_0 is not None:
            x_0 = torsion_encoder.encode(x_0)
            print(f"  x_0 encoded: {x_0.shape}")

        # Load encoded normalizer
        normalizer_path = config.data.buffer_dir / 'normalizer_encoded.json'
        if normalizer_path.exists():
            from msampler.geometry.normalizer import EncodedICNormalizer
            normalizer = EncodedICNormalizer.load(normalizer_path, device='cpu')
            print(f"Loaded encoded normalizer from {normalizer_path}")
        else:
            raise FileNotFoundError(
                f"Encoded normalizer not found at {normalizer_path}. "
                "Please run teacher training first."
            )

        # Normalize prior samples
        x_1_norm = normalizer.normalize(x_1)
        print(f"  x_1 raw: mean={x_1.mean():.4f}, std={x_1.std():.4f}")
        print(f"  x_1 norm: mean={x_1_norm.mean():.4f}, std={x_1_norm.std():.4f}")

        x_0_norm = None
        if x_0 is not None:
            x_0_norm = normalizer.normalize(x_0)
            print(f"  x_0 raw: mean={x_0.mean():.4f}, std={x_0.std():.4f}")
            print(f"  x_0 norm: mean={x_0_norm.mean():.4f}, std={x_0_norm.std():.4f}")
    else:
        # Load normalizer for raw IC (60D) or Cartesian (supports isotropic/per-dimension)
        normalizer_path = config.data.buffer_dir / 'normalizer.json'
        if normalizer_path.exists():
            from msampler.geometry.normalizer import load_normalizer
            normalizer = load_normalizer(normalizer_path, device='cpu')
            print(f"Loaded normalizer from {normalizer_path}")

            # Normalize prior samples
            x_1_norm = normalizer.normalize(x_1)
            print(f"  x_1 raw: mean={x_1.mean():.4f}, std={x_1.std():.4f}")
            print(f"  x_1 norm: mean={x_1_norm.mean():.4f}, std={x_1_norm.std():.4f}")

            x_0_norm = None
            if x_0 is not None:
                x_0_norm = normalizer.normalize(x_0)
                print(f"  x_0 raw: mean={x_0.mean():.4f}, std={x_0.std():.4f}")
                print(f"  x_0 norm: mean={x_0_norm.mean():.4f}, std={x_0_norm.std():.4f}")
        else:
            print("Warning: No normalizer found, using raw data")
            normalizer = None
            x_1_norm = x_1
            x_0_norm = x_0

    # Get energy function from system
    energy_fn = system.get_energy_fn()

    # Wrap energy with denormalization using system abstraction
    if normalizer is not None:
        if use_sincos:
            # For sin/cos mode, need to decode back to raw IC before energy
            energy_fn_for_eval = system.wrap_energy_with_sincos(
                energy_fn, normalizer, torsion_encoder, device
            )
        else:
            energy_fn_for_eval = system.wrap_energy_with_denorm(energy_fn, normalizer, device)
    else:
        energy_fn_for_eval = energy_fn

    # Load GT energies for evaluation
    # NOTE: Cartesian systems (e.g., DW4) use reduced units - energies already in kT
    #       IC systems (e.g., ADP) use OpenMM - energies in kJ/mol, need conversion
    gt_energies = None
    raw_energies = data.get('energies_target')
    if raw_energies is not None:
        coord_mode = data.get('coord_mode', 'cartesian')
        if coord_mode == 'internal':
            # IC systems: convert kJ/mol to kT
            kB_kJmolK = 8.314462618e-3  # kJ/(mol*K)
            T = config.system.temperature
            kT = kB_kJmolK * T  # kJ/mol
            gt_energies = raw_energies / kT
        else:
            # Cartesian systems: already in reduced units (kT)
            gt_energies = raw_energies
        print(f"  REMD Energy (as GT): {gt_energies.mean():.2f} ± {gt_energies.std():.2f} kT")

    # Override with explicit GT path if provided
    gt_path = config.data.gt_path
    if gt_path is not None and gt_path.exists():
        if gt_path.suffix == '.npy':
            print(f"Loading GT from {gt_path}...")
            gt_samples = np.load(gt_path)
            gt_samples = torch.from_numpy(gt_samples).float()

            # Flatten if needed
            if gt_samples.ndim == 3:
                gt_samples = gt_samples.reshape(gt_samples.shape[0], -1)
            n_gt = min(10000, len(gt_samples))
            with torch.no_grad():
                gt_energies = energy_fn(gt_samples[:n_gt].to(device)).cpu()
            print(f"  GT Energy: {gt_energies.mean():.2f} ± {gt_energies.std():.2f} kT")
        else:
            gt_data = torch.load(gt_path, weights_only=False)
            gt_energies = gt_data.get('energies', gt_energies)

    # Create run directory if not provided
    if run_dir is None:
        run_dir = create_run_dir(Path('runs'), config.system.name, config.run_name)

    # Create trainer with normalized prior samples
    # Pass remove_com_fn from system
    clip_norm = config.student.clip_norm
    if clip_norm is not None:
        clip_norm = float(clip_norm)

        def remove_com_and_clip(x: torch.Tensor) -> torch.Tensor:
            x = system.remove_com(x)
            return torch.clamp(x, -clip_norm, clip_norm)

        remove_com_fn = remove_com_and_clip
    else:
        remove_com_fn = system.remove_com

    trainer = StudentTrainer(
        config=config,
        student=student,
        teacher=teacher,
        energy_fn=energy_fn_for_eval,
        prior_samples=x_1_norm,
        off_policy_samples=x_0_norm,
        off_policy_ratio=config.student.off_policy_ratio if off_policy_enabled else 0.0,
        device=device,
        accelerator=accelerator,  # For FP16 mixed precision
        gt_energies=gt_energies,
        run_dir=run_dir,
        remove_com_fn=remove_com_fn,  # From system abstraction (+ optional clip)
        normalizer=normalizer,
        online=config.student.online,
        system_type=coord_mode,  # 'cartesian' or 'ic'
        n_particles=config.system.n_particles,
        spatial_dim=config.system.spatial_dim,
    )

    # Train
    trainer.train()

    return student, run_dir


def run_stage_rwtb(
    config: TrainConfig,
    run_dir: Path = None,
    accelerator: Optional[Accelerator] = None,
    return_trainer: bool = False,
):
    """Phase II RWTB training.

    Builds the frozen reference map from a Phase-I FM teacher checkpoint,
    constructs the physical high-temperature proposal (or standard normal
    proposal), wires the energy function with reduced units, and hands
    everything to `RWTBTrainer.train()`.

    Compared with the legacy student trainer, RWTB does NOT integrate a
    student trajectory through the teacher's backward divergence; it trains a
    standalone CNF whose density is computed via signed CNF logdet, and uses
    self-normalized importance weights for the endpoint residual.
    """
    if accelerator is None:
        mixed_precision = 'fp16' if getattr(config.rwtb, 'use_fp16', False) else 'no'
        accelerator = Accelerator(mixed_precision=mixed_precision)

    device = accelerator.device
    system = get_configured_system(config)

    reference_path = config.data.teacher_path
    if reference_path is None or not reference_path.exists():
        if run_dir is not None:
            reference_path = run_dir / 'teacher' / 'teacher_best.pt'
        else:
            reference_path = config.data.model_dir / 'teacher_best.pt'

    if not reference_path.exists():
        raise FileNotFoundError(
            f"RWTB requires a Phase-I reference checkpoint at {reference_path}"
        )

    reference_model, reference_ckpt, network_type = load_velocity_model_from_checkpoint(
        reference_path, config, device
    )
    reference_model.eval()

    if getattr(config.rwtb, 'init_from_reference', True):
        model, _, _ = load_velocity_model_from_checkpoint(reference_path, config, device)
    else:
        if network_type == 'egnn':
            system_cfg = reference_ckpt.get('config', {}).get('system', {})
            model = EGNNVelocityNet(
                dim=system_cfg.get('dim', config.system.dim),
                n_particles=system_cfg.get('n_particles', config.system.n_particles),
                spatial_dim=system_cfg.get('spatial_dim', config.system.spatial_dim),
                hidden_dim=system_cfg.get('hidden_dim', config.system.hidden_dim),
                n_layers=system_cfg.get('n_layers', config.system.n_layers),
            ).to(device)
        else:
            state_dict = reference_ckpt['model_state_dict']
            input_weight = state_dict['input_proj.weight']
            model = VelocityNet(
                dim=input_weight.shape[1],
                hidden_dim=input_weight.shape[0],
                n_layers=sum(
                    1 for key in state_dict.keys()
                    if 'blocks' in key and 'linear1.weight' in key
                ),
                time_emb_dim=state_dict['time_mlp.1.weight'].shape[1],
            ).to(device)

    if network_type == 'egnn':
        model_dim = config.system.dim
    else:
        model_dim = next(model.parameters()).shape[1]
        if hasattr(model, 'input_proj'):
            model_dim = model.input_proj.weight.shape[1]

    remd_path = config.data.buffer_dir / 'remd_samples.pt'
    requested_proposal = config.rwtb.proposal_type
    needs_buffer = requested_proposal != 'standard_normal'
    if needs_buffer:
        if not remd_path.exists():
            run_stage_remd(config)
        data = torch.load(remd_path, weights_only=False)
        if _maybe_init_adp_reference_frame(system, config, data):
            print("Initialized ADP IC reference frame from cached Cartesian structures")

        if 'samples_prior' in data:
            proposal_samples = data['samples_prior']
        elif 'x_1_pool' in data:
            proposal_samples = data['x_1_pool']
        elif 'x_1' in data:
            proposal_samples = data['x_1']
        else:
            raise ValueError("RWTB proposal needs samples_prior, x_1_pool, or x_1")
    else:
        data = {}
        proposal_samples = None

    if isinstance(data, dict):
        if 'temperatures' in data:
            target_T = float(data['temperatures'][0])
        else:
            target_T = float(data.get('T_target', config.system.T_target))
    else:
        target_T = float(config.system.T_target)

    proposal_type = infer_rwtb_proposal_type(config, data)
    if proposal_type == 'high_temp':
        proposal_type = 'high_temp_boltzmann'

    use_sincos = (model_dim == 79)
    torsion_encoder = None
    normalizer = None
    if use_sincos:
        from msampler.geometry.internal_coords import TorsionEncoder
        from msampler.geometry.normalizer import EncodedICNormalizer

        torsion_encoder = TorsionEncoder()
        normalizer_path = config.data.buffer_dir / 'normalizer_encoded.json'
        if not normalizer_path.exists():
            raise FileNotFoundError(f"Encoded normalizer not found at {normalizer_path}")
        normalizer = EncodedICNormalizer.load(normalizer_path, device='cpu')
        if proposal_samples is not None:
            proposal_samples = torsion_encoder.encode(proposal_samples)
            proposal_samples = normalizer.normalize(proposal_samples)
    else:
        normalizer_path = config.data.buffer_dir / 'normalizer.json'
        if normalizer_path.exists():
            from msampler.geometry.normalizer import load_normalizer
            normalizer = load_normalizer(normalizer_path, device='cpu')
            if proposal_samples is not None:
                proposal_samples = normalizer.normalize(proposal_samples)

    energy_fn = system.get_energy_fn()
    if normalizer is not None:
        if use_sincos:
            energy_fn_for_rwtb = system.wrap_energy_with_sincos(
                energy_fn, normalizer, torsion_encoder, device, clip_norm=None
            )
        else:
            energy_fn_for_rwtb = system.wrap_energy_with_denorm(
                energy_fn, normalizer, device, clip_norm=None
            )
    else:
        energy_fn_for_rwtb = energy_fn
    reduced_energy_fn = make_reduced_energy_fn(
        energy_fn_for_rwtb,
        config,
        temperature_override=target_T,
    )

    T_prior = resolve_prior_temperature(config, data)

    proposal_std_meta = None
    if proposal_type == 'high_temp_boltzmann':
        proposal = HighTempProposal(
            samples=proposal_samples,
            energy_fn=energy_fn_for_rwtb,
            T_prior=T_prior,
            device=device,
            energy_denominator=reduced_energy_denominator(config, float(T_prior)),
        )
    elif proposal_type == 'standard_normal':
        proposal = StandardNormal(dim=model_dim, device=device)
    else:
        raise ValueError(f"Unknown RWTB proposal_type: {proposal_type}")

    if config.rwtb.final_base_type == 'standard_normal':
        base_dist = StandardNormal(dim=model_dim, device=device)
    elif config.rwtb.final_base_type == 'high_temp_boltzmann':
        if proposal_samples is None:
            raise ValueError(
                "final_base_type='high_temp_boltzmann' requires x_1 proposal samples."
            )
        if proposal_type not in {'high_temp_boltzmann', 'high_temp'}:
            warnings.warn(
                "Using high_temp_boltzmann final base with a different reference proposal "
                f"({proposal_type!r}); ensure both densities are intended.",
                RuntimeWarning,
                stacklevel=2,
            )
        base_dist = HighTempBoltzmannBase(
            samples=proposal_samples,
            energy_fn=energy_fn_for_rwtb,
            T_prior=T_prior,
            device=device,
            energy_denominator=reduced_energy_denominator(config, float(T_prior)),
        )
    else:
        raise ValueError(f"Unknown RWTB final_base_type: {config.rwtb.final_base_type}")

    if config.rwtb.com_handling == 'projected':
        remove_com_fn = system.remove_com
    elif config.rwtb.com_handling == 'none':
        remove_com_fn = None
    else:
        raise ValueError(f"Unknown RWTB com_handling: {config.rwtb.com_handling}")

    gt_energies = None

    if run_dir is None:
        run_dir = create_run_dir(Path('runs'), config.system.name, config.run_name)

    config_dict = config_to_dict(config)
    buffer_meta = {
        'reference_path': str(reference_path),
        'reference_ckpt_sha256': file_sha256(reference_path),
        'normalizer_path': str(normalizer_path) if 'normalizer_path' in locals() and normalizer_path.exists() else None,
        'normalizer_sha256': file_sha256(normalizer_path) if 'normalizer_path' in locals() else None,
        'system': config.system.name,
        'proposal_type': proposal_type,
        'proposal_std': proposal_std_meta,
        'proposal_samples_shape': tuple(proposal_samples.shape) if proposal_samples is not None else None,
        'proposal_samples_fingerprint': tensor_fingerprint(proposal_samples),
        'energy_units': config.rwtb.energy_units,
        'com_handling': config.rwtb.com_handling,
        'T_target': float(target_T),
        'T_prior': float(T_prior),
        'reference_n_ode_steps': int(config.rwtb.reference_n_ode_steps),
        'divergence_n_samples': int(config.rwtb.divergence_n_samples),
        'model_dim': int(model_dim),
        'system_config': config_dict.get('system', {}),
        'rwtb_config_for_buffer': {
            'proposal_type': proposal_type,
            'proposal_std': proposal_std_meta,
            'energy_units': config.rwtb.energy_units,
            'com_handling': config.rwtb.com_handling,
            'reference_n_ode_steps': int(config.rwtb.reference_n_ode_steps),
            'divergence_n_samples': int(config.rwtb.divergence_n_samples),
            'logw_clip': config.rwtb.logw_clip,
        },
    }

    trainer = RWTBTrainer(
        config=config,
        model=model,
        reference_model=reference_model,
        proposal=proposal,
        energy_fn=reduced_energy_fn,
        base_dist=base_dist,
        device=device,
        normalizer=normalizer,
        remove_com_fn=remove_com_fn,
        run_dir=run_dir,
        accelerator=accelerator,
        gt_energies=gt_energies,
        buffer_meta=buffer_meta,
    )
    trainer.train()
    if return_trainer:
        return model, run_dir, trainer
    return model, run_dir


def run_stage_eval(config: TrainConfig):
    """Evaluate trained model."""
    print("\n" + "=" * 60)
    print("Stage: Evaluation")
    print("=" * 60)
    print("Not implemented yet - coming in next phase")
    # TODO: Implement evaluation


def run_stage_all(config: TrainConfig):
    """Run full pipeline: proxy data -> FM teacher -> RWTB final CNF."""
    print("\n" + "=" * 60)
    print("Full Pipeline")
    print("=" * 60)

    # Create shared run directory for all stages
    run_dir = create_run_dir(Path('runs'), config.system.name, config.run_name)
    print(f"Run directory: {run_dir}")

    # 1. Proxy data (REMD target + high-temperature prior + normalization)
    run_stage_remd(config)

    # 2. Teacher: Flow-Matching reference map R_theta
    _, run_dir = run_stage_teacher(config, run_dir=run_dir)

    # 3. RWTB: final CNF G_phi via Reference-Weighted Trajectory Balance
    run_stage_rwtb(config, run_dir=run_dir)

    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print(f"All outputs saved to: {run_dir}")
    print("=" * 60)


def main(config: TrainConfig):
    """Main entry point."""
    # Ensure directories exist
    config.ensure_dirs()

    # Create accelerator for automatic single/multi-GPU handling
    if config.stage == 'student' and config.student.use_fp16:
        mixed_precision = 'fp16'
    elif config.stage == 'rwtb' and getattr(config.rwtb, 'use_fp16', False):
        mixed_precision = 'fp16'
    else:
        mixed_precision = 'no'
    accelerator = Accelerator(mixed_precision=mixed_precision)
    is_main = accelerator.is_main_process

    # Set random seeds for reproducibility (different per process for data diversity)
    seed_everything(config.seed + accelerator.process_index)
    if is_main:
        print(f"Random seed set to {config.seed} (+ process offset)")

    if is_main:
        print("=" * 60)
        print("Physical Prior Lifted (PPL) Boltzmann Sampler")
        print("=" * 60)
        print(f"System: {config.system.name}")
        print(f"Stage: {config.stage}")
        print(f"Device: {accelerator.device}")
        print(f"Mixed precision: {accelerator.mixed_precision}")
        if accelerator.num_processes > 1:
            print(f"Distributed: {accelerator.num_processes} GPUs ({accelerator.distributed_type})")
        print("=" * 60)

    # Dispatch to stage
    if config.stage == 'remd':
        run_stage_remd(config)
    elif config.stage == 'teacher':
        run_stage_teacher(config, accelerator=accelerator)
    elif config.stage == 'student':
        run_stage_student(config, accelerator=accelerator)
    elif config.stage == 'rwtb':
        run_stage_rwtb(config, accelerator=accelerator)
    elif config.stage == 'eval':
        run_stage_eval(config)
    elif config.stage == 'all':
        run_stage_all(config)
    else:
        raise ValueError(f"Unknown stage: {config.stage}")


def main_cli():
    """CLI entry point for msampler-train command."""
    import sys

    # Detect system name from CLI args
    system_name = 'dw4'  # default
    for i, arg in enumerate(sys.argv[1:], start=1):
        if arg == '--system.name' and i + 1 < len(sys.argv):
            system_name = sys.argv[i + 1].lower()
            break
        if arg.startswith('--system.name='):
            system_name = arg.split('=', 1)[1].lower()
            break

    if system_name in COMING_SOON_SYSTEMS:
        raise NotImplementedError(
            f"Code release for '{system_name}' is coming soon. "
            "Currently released benchmarks: dw4, adp."
        )

    # System config factory mapping
    config_factories = {
        'dw4': get_dw4_config,
        'adp': get_adp_config,
    }
    if system_name not in config_factories:
        available = ', '.join(config_factories.keys())
        raise ValueError(f"Unknown system: {system_name}. Available: {available}")

    default_config = config_factories[system_name]()

    # Parse CLI with tyro
    config = tyro.cli(TrainConfig, default=default_config)
    main(config)


if __name__ == "__main__":
    main_cli()
