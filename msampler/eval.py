#!/usr/bin/env python
"""
Unified Evaluation Interface
==============================

Reproducible, configurable evaluation for molecular sampling models.

Supports two evaluation modes:
- **classic**: Cartesian systems (DW4) using geometric W2 + energy W2
- **ic**: IC-encoded systems (ADP) using KL + sliced W2

CLI Usage:
    # Classic systems (DW4)
    msampler-eval --system dw4 --samples .cache/dw4/remd_samples.pt
    msampler-eval --system dw4 --checkpoint runs/xxx/rwtb/rwtb_best.pt

    # IC systems (ADP)
    msampler-eval --system adp --checkpoint runs/xxx/rwtb/rwtb_best.pt

Metrics:
- Classic: geometric_w2 (Hungarian + Kabsch), energy_w2
- IC: KL divergence on dihedrals, W2 on (φ,ψ) joint, energy stats
"""
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple, Iterable
import tyro
import torch
import numpy as np


# Classic systems use geometric W2, IC systems use KL/sliced W2
CLASSIC_SYSTEMS = {'dw4'}
IC_SYSTEMS = {'adp'}
COMING_SOON_SYSTEMS = {'lj13', 'lj55', 'chignolin'}

# Standard evaluation protocol (ASBS/DEM convention):
# - Generate n_samples (default 2000) via ODE inference
# - Subsample n_eval (default 2000) for metric computation
# - Compare against n_eval (2000) GT samples
# - Compute geometric W2 (Hungarian + Kabsch) and energy W2
DEFAULT_N_SAMPLES = 2000   # Number of samples to generate (ASBS: eval_batch_size=2000)
DEFAULT_N_EVAL = 2000      # Number of samples for W2 computation


# ============================================================
# Configuration
# ============================================================

@dataclass
class EvalConfig:
    """Evaluation configuration."""

    # Input sources (one of these required)
    checkpoint: Optional[Path] = None
    """Path to model checkpoint (.pt file with model_state_dict)."""

    samples: Optional[Path] = None
    """Path to raw samples (.pt or .npy file). Alternative to checkpoint."""

    # System and GT
    system: str = 'dw4'
    """System: 'dw4' (classic) or 'adp' (ic). Coming soon: 'lj13', 'lj55', 'chignolin'."""

    gt_path: Optional[Path] = None
    """Custom GT path. If None, auto-detect from data/{system}/gt/."""

    # Sampling parameters (classic systems)
    # Standard protocol: generate 2000, use all for W2 computation (ASBS parity)
    n_samples: int = 2000
    """Number of samples to generate via ODE inference (ASBS: 2000)."""

    n_eval: int = 2000
    """Number of samples for W2 metric computation (subsampled from n_samples and GT)."""

    n_repeats: int = 3
    """Number of evaluation repeats for mean±std computation."""

    n_ode_steps: int = 1000
    """Number of ODE integration steps (ASBS: nfe=1000)."""

    # Metric sample sizes (ASBS alignment knobs)
    n_gt_samples: int = 10000
    """Number of GT samples to use (subsampled if GT dataset is larger)."""

    n_kl_samples: Optional[int] = None
    """Number of model samples used for KL (default: n_samples)."""

    n_kl_gt_samples: int = 0
    """Number of GT samples used for KL (0 = use n_gt_samples; -1 = use all available)."""

    n_w2_samples: Optional[int] = None
    """Number of model samples used for W2 (default: n_samples)."""

    n_w2_gt_samples: int = 0
    """Number of GT samples used for W2 (0 = use n_gt_samples)."""

    kl_bins: int = 200
    """Number of histogram bins for KL."""

    w2_n_projections: int = 100
    """Number of random projections for sliced W2."""

    asbs_align: bool = False
    """If True, set defaults to KL=10M, W2=10k, and skip energy/rejection."""

    compute_energy_stats: bool = True
    """If True, compute energy statistics."""

    seed: int = 42
    """Random seed for reproducibility."""

    # Rejection parameters (IC systems only)
    use_rejection: bool = True
    """Enable clash rejection (ADP only)."""

    clash_threshold: float = 0.1
    """Clash threshold in nm."""

    max_resample_attempts: int = 5
    """Max attempts to resample clashing structures."""

    # Output control
    save_samples: bool = False
    """Save generated samples to file."""

    output_dir: Optional[Path] = None
    """Output directory (default: checkpoint_dir/eval/)."""

    # Device
    device: str = 'cuda'
    """Device for evaluation."""


# ============================================================
# Classic System Evaluation (DW4)
# ============================================================

# System-specific parameters
SYSTEM_PARAMS = {
    'dw4': {'n_particles': 4, 'spatial_dim': 2, 'gt_file': 'test_split_DW4.npy'},
}


def run_eval_classic(config: EvalConfig) -> Dict[str, Any]:
    """
    Run evaluation for classic Cartesian systems (DW4).

    Computes:
    - geometric_w2: Hungarian + Kabsch alignment W2
    - energy_w2: 1D Wasserstein on energy distributions
    - interatomic_w2: W2 on interatomic distance distributions
    - Energy statistics (mean, std, etc.)
    """
    from msampler.metrics import compute_geometric_w2, compute_energy_w2, compute_interatomic_w2
    from msampler.systems import get_system
    from msampler.utils import seed_everything, get_project_root, get_system_cache_dir
    from msampler.configs.dw4 import DW4SystemConfig

    seed_everything(config.seed)

    system_name = config.system.lower()
    if system_name in COMING_SOON_SYSTEMS:
        raise NotImplementedError(
            f"Code release for '{system_name}' is coming soon. "
            "Currently released benchmarks: dw4, adp."
        )
    if system_name not in SYSTEM_PARAMS:
        raise ValueError(f"Unknown classic system: {system_name}. Supported: {list(SYSTEM_PARAMS.keys())}")

    params = SYSTEM_PARAMS[system_name]
    n_particles = params['n_particles']
    spatial_dim = params['spatial_dim']
    dim = n_particles * spatial_dim

    print("=" * 60)
    print(f"Classic Evaluation: {system_name.upper()}")
    print("=" * 60)
    print(f"System: {system_name} ({n_particles} particles, {spatial_dim}D)")
    print(f"Dimension: {dim}")
    print(f"Seed: {config.seed}")
    print()

    device = config.device if torch.cuda.is_available() else 'cpu'

    system_config_map = {
        'dw4': DW4SystemConfig,
    }
    system_config = system_config_map[system_name]()
    system = get_system(system_config)

    # ============================================================
    # Load GT samples
    # ============================================================
    gt_path = config.gt_path or (get_project_root() / 'data' / system_name / 'gt' / params['gt_file'])

    print(f"Loading GT from: {gt_path}")
    if not gt_path.exists():
        raise FileNotFoundError(f"GT file not found: {gt_path}\nRun: bash data/{system_name}/download.sh")

    if gt_path.suffix == '.npy':
        gt_samples = torch.from_numpy(np.load(gt_path)).float()
    else:
        gt_data = torch.load(gt_path, weights_only=False)
        if isinstance(gt_data, dict):
            gt_samples = gt_data.get('samples', gt_data.get('x_0', gt_data.get('x')))
        else:
            gt_samples = gt_data
        gt_samples = gt_samples.float()

    # Flatten if needed
    if gt_samples.dim() == 3:
        gt_samples = gt_samples.reshape(gt_samples.shape[0], -1)

    # Remove COM from GT samples (ASBS convention: pre-center GT for fair comparison)
    from msampler.sampling.heating import remove_com
    gt_samples = remove_com(gt_samples, n_particles, spatial_dim)
    com_status = "(COM removed)"

    print(f"GT samples: {gt_samples.shape} {com_status}")

    # ============================================================
    # Load evaluation samples
    # ============================================================
    if config.samples is not None:
        # Load raw samples from file
        print(f"\nLoading samples from: {config.samples}")
        if config.samples.suffix == '.npy':
            eval_samples = torch.from_numpy(np.load(config.samples)).float()
        else:
            sample_data = torch.load(config.samples, weights_only=False)
            if isinstance(sample_data, dict):
                # Try common keys: x_0 (target), samples, x
                eval_samples = sample_data.get('x_0', sample_data.get('samples', sample_data.get('x')))
                if eval_samples is None:
                    raise ValueError(f"Cannot find samples in {config.samples}. Keys: {list(sample_data.keys())}")
            else:
                eval_samples = sample_data
            eval_samples = eval_samples.float()

        if eval_samples.dim() == 3:
            eval_samples = eval_samples.reshape(eval_samples.shape[0], -1)

        print(f"Loaded samples: {eval_samples.shape}")

    elif config.checkpoint is not None:
        # Generate samples from model
        print(f"\nLoading model from: {config.checkpoint}")
        model, ckpt = load_model(config.checkpoint, device)

        # Load normalizer (isotropic or per-dimension)
        cache_dir = get_system_cache_dir(system_name)
        from msampler.geometry.normalizer import load_normalizer
        normalizer_path = cache_dir / 'normalizer.json'
        if normalizer_path.exists():
            normalizer = load_normalizer(normalizer_path, device=device)
        else:
            normalizer = None
            print("Warning: No normalizer found, using raw samples")

        from msampler.ode.integrators import integrate_ode
        from msampler.sampling.heating import remove_com

        # Pick base distribution for x_init. Mirrors upstream
        # the reference RWTB implementation : RWTB
        # checkpoints carry `final_base_type` explicitly; non-RWTB
        # checkpoints (teacher/student) keep the historical REMD-pool
        # behavior so existing eval scripts stay reproducible.
        is_rwtb = ckpt.get('stage') == 'rwtb'
        ckpt_config = ckpt.get('config') or {}
        rwtb_cfg = ckpt_config.get('rwtb', {}) if isinstance(ckpt_config, dict) else {}
        final_base_type = rwtb_cfg.get('final_base_type', 'standard_normal') if is_rwtb else None

        if is_rwtb and final_base_type == 'standard_normal':
            n_gen = config.n_samples
            # `dim` is set by the system block earlier in the eval pipeline.
            x_init = torch.randn(n_gen, dim, device=device)
            print(f"RWTB ckpt with final_base_type=standard_normal: drawing {n_gen} eps from N(0,I)")
        else:
            remd_path = cache_dir / 'remd_samples.pt'
            if not remd_path.exists():
                raise FileNotFoundError(f"REMD samples not found: {remd_path}\nRun REMD first.")
            remd_data = torch.load(remd_path, weights_only=False)
            if is_rwtb and final_base_type in ('high_temp_boltzmann', 'harmonic'):
                # Both htboltz and harmonic draw x_init from cache x_1_pool;
                # they differ only in the training-time log_prob (Boltzmann -E/T
                # vs harmonic-prior latent density). At eval time we just need
                # x_init from the right distribution, which is identical here.
                prior_samples = remd_data.get(
                    'samples_prior', remd_data.get('x_1_pool', remd_data.get('x_1'))
                )
                if prior_samples is None:
                    raise ValueError(f"Cannot find prior samples (x_1_pool/x_1) in {remd_path}.")
                prior_samples = prior_samples.to(device)
                n_gen = min(config.n_samples, len(prior_samples))
                idx = torch.randperm(len(prior_samples))[:n_gen]
                x_init = prior_samples[idx]
                if normalizer is not None:
                    x_init = normalizer.normalize(x_init)
                print(
                    f"RWTB ckpt with final_base_type={final_base_type}: "
                    f"drawing {n_gen} eps from x_1 pool"
                )
            elif is_rwtb:
                raise ValueError(
                    f"Unsupported RWTB final_base_type in checkpoint: {final_base_type}"
                )
            else:
                # Teacher/student checkpoints: keep historical behavior.
                prior_samples = remd_data['x_1'].to(device)
                n_gen = min(config.n_samples, len(prior_samples))
                idx = torch.randperm(len(prior_samples))[:n_gen]
                x_init = prior_samples[idx]
                if normalizer is not None:
                    x_init = normalizer.normalize(x_init)

        # Generate samples via ODE
        # Standard protocol: generate n_samples (10000), later subsample n_eval (2000) for W2
        print(f"Generating {n_gen} samples via ODE ({config.n_ode_steps} steps)...")

        remove_com_fn = lambda x: remove_com(x, n_particles, spatial_dim)

        with torch.no_grad():
            x_final = integrate_ode(
                model, x_init, n_steps=config.n_ode_steps,
                t_start=1.0, t_end=0.0,
                remove_com_fn=remove_com_fn
            )

        if normalizer is not None:
            eval_samples = normalizer.denormalize(x_final).cpu()
        else:
            eval_samples = x_final.cpu()

        print(f"Generated samples: {eval_samples.shape}")

    else:
        raise ValueError("Must provide either --checkpoint or --samples")

    # ============================================================
    # Setup energy function
    # ============================================================
    energy_fn = system.get_energy_fn(soft_core=False)

    # ============================================================
    # Evaluation Protocol
    # Standard: generate n_samples (2000), subsample n_eval (2000), repeat n_repeats (3) times
    # ============================================================
    n_eval = min(config.n_eval, len(eval_samples), len(gt_samples))
    print(f"\n[Evaluation Protocol]")
    print(f"  Generated samples: {len(eval_samples)}")
    print(f"  GT samples: {len(gt_samples)}")
    print(f"  Eval samples per repeat: {n_eval}")
    print(f"  Number of repeats: {config.n_repeats}")

    # ============================================================
    # Energy statistics (computed on first subsample for reference)
    # ============================================================
    idx_eval_ref = torch.randperm(len(eval_samples))[:n_eval]
    idx_gt_ref = torch.randperm(len(gt_samples))[:n_eval]
    eval_subset_ref = eval_samples[idx_eval_ref].to(device)
    gt_subset_ref = gt_samples[idx_gt_ref].to(device)

    print("\nComputing energy statistics...")
    with torch.no_grad():
        eval_energies_ref = energy_fn(eval_subset_ref)
        gt_energies_ref = energy_fn(gt_subset_ref)

    results: Dict[str, Any] = {
        'system': system_name,
        'n_samples': len(eval_samples),
        'n_eval': n_eval,
        'n_repeats': config.n_repeats,
    }

    # Energy statistics
    print("\n--- Energy Statistics ---")
    results['E_mean'] = eval_energies_ref.mean().item()
    results['E_std'] = eval_energies_ref.std().item()
    results['E_median'] = eval_energies_ref.median().item()
    results['GT_E_mean'] = gt_energies_ref.mean().item()
    results['GT_E_std'] = gt_energies_ref.std().item()
    results['GT_E_median'] = gt_energies_ref.median().item()

    print(f"Eval: E = {results['E_mean']:.4f} ± {results['E_std']:.4f} (median: {results['E_median']:.4f})")
    print(f"GT:   E = {results['GT_E_mean']:.4f} ± {results['GT_E_std']:.4f} (median: {results['GT_E_median']:.4f})")

    # ============================================================
    # Compute W2 metrics (n_repeats times for mean±std)
    # Standard protocol: repeat evaluation with different random subsamples
    # ============================================================
    print(f"\n--- W2 Metrics ({config.n_repeats} repeats) ---")

    geometric_w2_list = []
    energy_w2_list = []
    interatomic_w2_list = []

    for repeat_idx in range(config.n_repeats):
        # Random subsample for this repeat
        idx_eval = torch.randperm(len(eval_samples))[:n_eval]
        idx_gt = torch.randperm(len(gt_samples))[:n_eval]

        eval_subset = eval_samples[idx_eval].to(device)
        gt_subset = gt_samples[idx_gt].to(device)

        # Compute energies for this subsample
        with torch.no_grad():
            eval_energies = energy_fn(eval_subset)
            gt_energies = energy_fn(gt_subset)

        # Energy W2
        energy_w2 = compute_energy_w2(eval_energies, gt_energies)
        energy_w2_list.append(energy_w2)

        # Interatomic W2
        interatomic_w2 = compute_interatomic_w2(
            eval_subset.cpu(), gt_subset.cpu(),
            n_particles=n_particles,
            spatial_dim=spatial_dim,
        )
        interatomic_w2_list.append(interatomic_w2)

        print(f"  Repeat {repeat_idx + 1}/{config.n_repeats}: computing metrics...")

        geometric_w2 = compute_geometric_w2(
            eval_subset.cpu(), gt_subset.cpu(),
            n_particles=n_particles,
            spatial_dim=spatial_dim,
        )
        geometric_w2_list.append(geometric_w2)
        print(f"    Energy W2: {energy_w2:.4f}, Interatomic W2: {interatomic_w2:.4f}, Geometric W2: {geometric_w2:.4f}")

    # Compute mean and std
    eng_w2_mean = np.mean(energy_w2_list)
    eng_w2_std = np.std(energy_w2_list)
    int_w2_mean = np.mean(interatomic_w2_list)
    int_w2_std = np.std(interatomic_w2_list)

    results['energy_w2_mean'] = eng_w2_mean
    results['energy_w2_std'] = eng_w2_std
    results['energy_w2_values'] = energy_w2_list
    results['interatomic_w2_mean'] = int_w2_mean
    results['interatomic_w2_std'] = int_w2_std
    results['interatomic_w2_values'] = interatomic_w2_list

    print(f"\nEnergy W2:      {eng_w2_mean:.4f} ± {eng_w2_std:.4f}")
    print(f"Interatomic W2: {int_w2_mean:.4f} ± {int_w2_std:.4f}")

    geo_w2_mean = np.mean(geometric_w2_list)
    geo_w2_std = np.std(geometric_w2_list)
    results['geometric_w2_mean'] = geo_w2_mean
    results['geometric_w2_std'] = geo_w2_std
    results['geometric_w2_values'] = geometric_w2_list
    print(f"Geometric W2:   {geo_w2_mean:.4f} ± {geo_w2_std:.4f}")

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"System: {system_name.upper()}")
    print(f"Generated: {len(eval_samples)}, Eval: {n_eval} x {config.n_repeats} repeats")
    print("-" * 60)
    print(f"{'Metric':<20} {'Mean':>10} {'± Std':>10}")
    print("-" * 60)
    print(f"{'Energy W2':<20} {eng_w2_mean:>10.4f} {f'± {eng_w2_std:.4f}':>10}")
    print(f"{'Interatomic W2':<20} {int_w2_mean:>10.4f} {f'± {int_w2_std:.4f}':>10}")
    print(f"{'Geometric W2':<20} {geo_w2_mean:>10.4f} {f'± {geo_w2_std:.4f}':>10}")
    print("-" * 60)
    print(f"{'E_mean (eval)':<20} {results['E_mean']:>10.4f}")
    print(f"{'E_mean (GT)':<20} {results['GT_E_mean']:>10.4f}")
    print("=" * 60)

    # Save results
    if config.output_dir is not None:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        with open(config.output_dir / 'metrics.json', 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nMetrics saved to {config.output_dir / 'metrics.json'}")

    return results


# ============================================================
# ADP Dihedral Computation
# ============================================================

DIHEDRAL_INDICES = {
    'phi': [4, 6, 8, 14],       # φ: C-N-CA-C (backbone)
    'psi': [6, 8, 14, 16],      # ψ: N-CA-C-N (backbone)
    'gamma1': [6, 8, 10, 11],   # γ₁: sidechain
    'gamma2': [5, 4, 1, 0],     # γ₂: N-terminal
    'gamma3': [14, 16, 18, 19], # γ₃: C-terminal
}


def compute_dihedral(xyz: torch.Tensor, indices: list) -> torch.Tensor:
    """Compute dihedral angle from 4 atom positions."""
    p0 = xyz[:, indices[0]]
    p1 = xyz[:, indices[1]]
    p2 = xyz[:, indices[2]]
    p3 = xyz[:, indices[3]]

    b1 = p1 - p0
    b2 = p2 - p1
    b3 = p3 - p2

    n1 = torch.cross(b1, b2, dim=-1)
    n2 = torch.cross(b2, b3, dim=-1)

    n1 = n1 / (torch.norm(n1, dim=-1, keepdim=True) + 1e-8)
    n2 = n2 / (torch.norm(n2, dim=-1, keepdim=True) + 1e-8)

    b2_unit = b2 / (torch.norm(b2, dim=-1, keepdim=True) + 1e-8)
    m1 = torch.cross(n1, b2_unit, dim=-1)

    x = (n1 * n2).sum(dim=-1)
    y = (m1 * n2).sum(dim=-1)

    return torch.atan2(y, x)


def compute_5_dihedrals(xyz: torch.Tensor) -> torch.Tensor:
    """Compute 5 dihedral angles for ADP. Returns [batch, 5] in radians."""
    if xyz.dim() == 2 and xyz.shape[-1] == 66:
        xyz = xyz.reshape(-1, 22, 3)

    dihedrals = []
    for name in ['phi', 'psi', 'gamma1', 'gamma2', 'gamma3']:
        angle = compute_dihedral(xyz, DIHEDRAL_INDICES[name])
        dihedrals.append(angle)

    return torch.stack(dihedrals, dim=-1)


def compute_kl_divergence(gen_angles: np.ndarray, gt_angles: np.ndarray, n_bins: int = 200) -> np.ndarray:
    """Compute KL divergence between angle distributions. Returns [5] KL values."""
    n_angles = gen_angles.shape[-1]
    kl_values = []
    bin_edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    eps = 1e-10

    for i in range(n_angles):
        gen_hist, _ = np.histogram(gen_angles[:, i], bins=bin_edges, density=True)
        gt_hist, _ = np.histogram(gt_angles[:, i], bins=bin_edges, density=True)

        gen_hist = gen_hist + eps
        gt_hist = gt_hist + eps
        gen_hist = gen_hist / gen_hist.sum()
        gt_hist = gt_hist / gt_hist.sum()

        kl = np.sum(gen_hist * np.log(gen_hist / gt_hist))
        kl_values.append(kl)

    return np.array(kl_values)


def _wasserstein2_1d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Empirical 1D Wasserstein-2 distance for uniform weights.

    Uses the closed form for 1D OT:
        W2^2 = E[(F_x^{-1}(u) - F_y^{-1}(u))^2]

    When lengths differ, interpolates quantiles to a shared grid.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = np.sort(x)
    y = np.sort(y)

    if len(x) == 0 or len(y) == 0:
        return float("nan")

    if len(x) == len(y):
        return float(np.sqrt(np.mean((x - y) ** 2)))

    m = max(len(x), len(y))
    u = np.linspace(0.0, 1.0, m, endpoint=True)
    ux = np.linspace(0.0, 1.0, len(x), endpoint=True)
    uy = np.linspace(0.0, 1.0, len(y), endpoint=True)
    xq = np.interp(u, ux, x)
    yq = np.interp(u, uy, y)
    return float(np.sqrt(np.mean((xq - yq) ** 2)))


def compute_w2_2d(
    gen_angles: np.ndarray,
    gt_angles: np.ndarray,
    *,
    n_projections: int = 100,
    seed: Optional[int] = None,
) -> float:
    """
    Compute sliced Wasserstein-2 distance for (φ, ψ) joint distribution.

    Notes:
    - φ/ψ are periodic angles on a torus; to respect periodicity, we embed
      (φ,ψ) -> (sin φ, cos φ, sin ψ, cos ψ) and compute sliced W2 in R^4.
    """
    gen_angles = np.asarray(gen_angles, dtype=np.float64)
    gt_angles = np.asarray(gt_angles, dtype=np.float64)

    gen_embed = np.stack(
        [
            np.sin(gen_angles[:, 0]),
            np.cos(gen_angles[:, 0]),
            np.sin(gen_angles[:, 1]),
            np.cos(gen_angles[:, 1]),
        ],
        axis=1,
    )
    gt_embed = np.stack(
        [
            np.sin(gt_angles[:, 0]),
            np.cos(gt_angles[:, 0]),
            np.sin(gt_angles[:, 1]),
            np.cos(gt_angles[:, 1]),
        ],
        axis=1,
    )

    rng = np.random.default_rng(seed)
    w2_sum = 0.0
    for _ in range(int(n_projections)):
        direction = rng.normal(size=(4,))
        direction = direction / (np.linalg.norm(direction) + 1e-12)
        gen_proj = gen_embed @ direction
        gt_proj = gt_embed @ direction
        w2_sum += _wasserstein2_1d(gen_proj, gt_proj)
    return w2_sum / float(n_projections)


def _angles_to_bin_indices(angles: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Map angles in [-pi, pi] to integer bin indices in [0, n_bins-1]."""
    scaled = (angles + torch.pi) * (float(n_bins) / (2.0 * float(torch.pi)))
    idx = torch.floor(scaled).to(torch.int64)
    return torch.clamp(idx, 0, int(n_bins) - 1)


def _kl_from_histograms(hist_p: np.ndarray, hist_q: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """KL(P||Q) for per-angle histograms. Inputs shape: [5, bins] count arrays."""
    p = hist_p.astype(np.float64) + eps
    q = hist_q.astype(np.float64) + eps
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    return (p * np.log(p / q)).sum(axis=1)


def _iter_gt_xyz_chunks(
    gt_xyz_all: np.ndarray,
    *,
    indices: Optional[np.ndarray],
    chunk_size: int,
) -> Iterable[np.ndarray]:
    if indices is None:
        for start in range(0, len(gt_xyz_all), chunk_size):
            yield np.asarray(gt_xyz_all[start:start + chunk_size], dtype=np.float32)
        return

    for start in range(0, len(indices), chunk_size):
        idx = indices[start:start + chunk_size]
        yield np.asarray(gt_xyz_all[idx], dtype=np.float32)


def build_gt_histograms_and_w2_subset(
    gt_xyz_all: np.ndarray,
    *,
    n_kl: int,
    n_w2: int,
    n_bins: int,
    seed: int,
    chunk_size: int = 50_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build GT per-angle histograms (for KL) and a phi/psi subset (for W2).

    Returns:
        hist_gt: [5, n_bins] counts
        gt_phi_psi: [n_w2, 2] angles (phi, psi)
    """
    n_total = int(len(gt_xyz_all))
    rng = np.random.default_rng(int(seed))

    n_kl = int(n_kl)
    n_w2 = int(n_w2)
    if n_w2 <= 0:
        raise ValueError(f"n_w2 must be positive, got n_w2={n_w2}")

    # KL: if requested >= available, just use full dataset (no benefit from repetition for histogram).
    kl_indices = None
    if n_kl <= 0 or n_kl >= n_total:
        n_kl = n_total
        kl_indices = None
    elif n_kl < n_total:
        kl_indices = rng.choice(n_total, size=n_kl, replace=False)

    # W2: random subset (with replacement if needed).
    w2_indices = (
        rng.choice(n_total, size=min(n_w2, n_total), replace=False)
        if n_w2 <= n_total
        else rng.choice(n_total, size=n_w2, replace=True)
    )

    hist_gt = np.zeros((5, int(n_bins)), dtype=np.float64)
    bin_edges = np.linspace(-np.pi, np.pi, int(n_bins) + 1)
    for xyz_chunk in _iter_gt_xyz_chunks(gt_xyz_all, indices=kl_indices, chunk_size=chunk_size):
        xyz = torch.from_numpy(xyz_chunk)  # CPU
        with torch.no_grad():
            ang = compute_5_dihedrals(xyz).cpu().numpy()  # [C,5]
        for i in range(5):
            c, _ = np.histogram(ang[:, i], bins=bin_edges, density=False)
            hist_gt[i] += c

    xyz_w2 = torch.from_numpy(np.asarray(gt_xyz_all[w2_indices], dtype=np.float32))
    with torch.no_grad():
        ang_w2 = compute_5_dihedrals(xyz_w2).cpu().numpy()
    gt_phi_psi = ang_w2[:, :2]

    return hist_gt, gt_phi_psi


# ============================================================
# Model Loading
# ============================================================

def load_model(checkpoint_path: Path, device: str = 'cuda') -> Tuple[Any, dict]:
    """Load model from checkpoint, auto-detecting architecture (VelocityNet or EGNN)."""
    from msampler.networks import VelocityNet
    from msampler.networks.egnn import EGNNVelocityNet
    from msampler.utils import validate_egnn_checkpoint

    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    state_dict = ckpt['model_state_dict']

    # Check config for network type
    config_dict = ckpt.get('config', {})
    system_cfg = config_dict.get('system', {})
    network_type = system_cfg.get('network', None)

    # Detect model architecture
    if any('egnn' in k for k in state_dict.keys()):
        # EGNN model
        if 'config' not in ckpt:
            raise ValueError(f"EGNN checkpoint missing config: {checkpoint_path}")

        config_dict = ckpt['config']
        teacher_cfg = config_dict.get('teacher', {})
        system_cfg = config_dict.get('system', {})
        n_particles = config_dict.get('n_particles', system_cfg.get('n_particles'))
        spatial_dim = config_dict.get('spatial_dim', system_cfg.get('spatial_dim'))
        dim = n_particles * spatial_dim

        # Auto-detect arch from state_dict: RWTB checkpoints inherit the teacher's
        # actual architecture while saving the live system config defaults.
        import re as _re
        hidden_dim = int(state_dict['egnn.egnn.embedding.weight'].shape[0])
        gcl_indices = {
            int(m.group(1)) for k in state_dict
            for m in [_re.match(r"^egnn\.egnn\.gcl_(\d+)\.", k)] if m
        }
        n_layers = len(gcl_indices) if gcl_indices else system_cfg.get('n_layers', 4)
        validate_egnn_checkpoint(state_dict, config_dict, str(checkpoint_path))

        model = EGNNVelocityNet(
            dim=dim,
            n_particles=n_particles,
            spatial_dim=spatial_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
        ).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        cfg_n = system_cfg.get('n_layers', 4)
        adj = "" if n_layers == cfg_n else f" [auto-detected; saved config had {cfg_n}]"
        print(f"EGNN loaded: dim={dim}, n_particles={n_particles}, spatial_dim={spatial_dim}, hidden={hidden_dim}, layers={n_layers}{adj}")

    else:
        # VelocityNet model
        input_weight = state_dict['input_proj.weight']
        dim = input_weight.shape[1]
        hidden_dim = input_weight.shape[0]
        n_layers = sum(1 for k in state_dict.keys() if 'blocks' in k and 'linear1.weight' in k)
        time_emb_dim = state_dict['time_mlp.1.weight'].shape[1]

        model = VelocityNet(dim=dim, hidden_dim=hidden_dim, n_layers=n_layers, time_emb_dim=time_emb_dim).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        print(f"VelocityNet loaded: dim={dim}, hidden={hidden_dim}, layers={n_layers}, time_emb={time_emb_dim}")

    return model, ckpt


# ============================================================
# Sample Generation with Rejection
# ============================================================

def generate_samples_adp(
    model,
    prior_samples: Optional[torch.Tensor],
    normalizer,
    torsion_encoder,
    ic_geometry,
    n_samples: int,
    n_steps: int,
    device: str,
    use_rejection: bool = True,
    clash_threshold: float = 0.1,
    max_attempts: int = 5,
    use_standard_normal_base: bool = False,
    model_dim: int = 60,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Generate ADP samples with optional clash rejection.

    Returns:
        xyz: [n_samples, 22, 3] Cartesian coordinates
        energies: [n_samples] energies in kT
        stats: dict with generation statistics
    """
    from msampler.ode.integrators import integrate_ode
    from msampler.geometry import detect_clashes
    from msampler.configs.adp import OpenMMEnergyIC

    # Energy function
    energy_fn = OpenMMEnergyIC(ic_geometry=ic_geometry, temperature=300.0, implicit_solvent=True, device=device)

    use_sincos = (torsion_encoder is not None) and (prior_samples is None or prior_samples.shape[-1] == 60)

    def generate_batch(n_batch):
        if use_standard_normal_base:
            x_init = torch.randn(n_batch, model_dim, device=device)
        else:
            if prior_samples is None:
                raise ValueError("prior_samples is required unless use_standard_normal_base=True")
            # Sample from prior
            idx = torch.randperm(len(prior_samples))[:n_batch]
            x_init = prior_samples[idx].to(device)

            # Encode if using sin/cos
            if use_sincos:
                x_init = torsion_encoder.encode(x_init)

            # Normalize
            x_init = normalizer.normalize(x_init)

        # ODE integration
        with torch.no_grad():
            x_final = integrate_ode(model, x_init, n_steps=n_steps, t_start=1.0, t_end=0.0, remove_com_fn=lambda x: x)

        # Decode
        x_denorm = normalizer.denormalize(torch.clamp(x_final, -3.0, 3.0))
        if use_sincos:
            x_raw = torsion_encoder.decode(x_denorm)
        else:
            x_raw = x_denorm

        # Convert to XYZ
        xyz, _ = ic_geometry.ic_to_cartesian(x_raw)

        # Compute energy
        energies = energy_fn(x_raw)

        return xyz, energies

    # Generate initial batch
    xyz_all, energies_all = generate_batch(n_samples)

    stats = {'n_generated': n_samples, 'n_rejected': 0, 'n_attempts': 1}

    if use_rejection:
        # Check for clashes
        min_dists, is_clash = detect_clashes(xyz_all, threshold=clash_threshold)
        n_clash = is_clash.sum().item()

        if n_clash > 0:
            valid_mask = ~is_clash
            xyz_valid = xyz_all[valid_mask]
            energies_valid = energies_all[valid_mask]

            n_need = n_samples - len(xyz_valid)
            stats['n_rejected'] = n_clash

            # Resample until we have enough
            for attempt in range(max_attempts):
                if n_need <= 0:
                    break

                stats['n_attempts'] += 1
                xyz_extra, energies_extra = generate_batch(n_need * 2)
                _, is_clash_extra = detect_clashes(xyz_extra, threshold=clash_threshold)

                valid_extra = ~is_clash_extra
                xyz_valid = torch.cat([xyz_valid, xyz_extra[valid_extra]], dim=0)
                energies_valid = torch.cat([energies_valid, energies_extra[valid_extra]], dim=0)

                stats['n_rejected'] += is_clash_extra.sum().item()
                stats['n_generated'] += len(xyz_extra)
                n_need = n_samples - len(xyz_valid)

            # Trim to n_samples
            xyz_all = xyz_valid[:n_samples]
            energies_all = energies_valid[:n_samples]
            stats['n_final'] = len(xyz_all)

    return xyz_all.cpu(), energies_all.cpu(), stats


def stream_model_histograms_and_w2_subset(
    *,
    model: torch.nn.Module,
    prior_samples_raw: Optional[torch.Tensor],
    normalizer,
    torsion_encoder,
    ic_geometry,
    n_kl: int,
    n_w2: int,
    n_steps: int,
    n_bins: int,
    device: str,
    seed: int,
    batch_size: int = 4096,
    use_standard_normal_base: bool = False,
    model_dim: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stream model samples to compute KL histograms (5 angles) without storing all samples.

    Returns:
        hist_model: [5, n_bins] histogram counts
        gen_phi_psi: [n_w2, 2] (phi, psi) samples for W2
    """
    n_kl = int(n_kl)
    n_w2 = int(n_w2)
    if n_kl <= 0 or n_w2 <= 0:
        raise ValueError(f"n_kl and n_w2 must be positive, got n_kl={n_kl}, n_w2={n_w2}")

    from msampler.ode.integrators import integrate_ode

    model.eval()

    if not use_standard_normal_base:
        if prior_samples_raw is None:
            raise ValueError("prior_samples_raw is required unless use_standard_normal_base=True")
        prior_samples_raw = prior_samples_raw.to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    hist_model = np.zeros((5, int(n_bins)), dtype=np.float64)
    phi_psi_buf = np.empty((n_w2, 2), dtype=np.float64)
    phi_psi_filled = 0

    n_done = 0
    report_every = max(100_000, int(batch_size) * 10)

    with torch.no_grad():
        while n_done < n_kl:
            n_b = min(int(batch_size), n_kl - n_done)
            if use_standard_normal_base:
                x_init = torch.randn(n_b, model_dim, generator=gen, device=device)
            else:
                idx = torch.randint(
                    low=0,
                    high=int(len(prior_samples_raw)),
                    size=(n_b,),
                    generator=gen,
                    device=device,
                )
                x_init = prior_samples_raw[idx]

                if torsion_encoder is not None:
                    x_init = torsion_encoder.encode(x_init)

                x_init = normalizer.normalize(x_init)
            x_final = integrate_ode(
                model,
                x_init,
                n_steps=int(n_steps),
                t_start=1.0,
                t_end=0.0,
                remove_com_fn=lambda x: x,
            )

            x_denorm = normalizer.denormalize(torch.clamp(x_final, -3.0, 3.0))
            if torsion_encoder is not None:
                x_raw = torsion_encoder.decode(x_denorm)
            else:
                x_raw = x_denorm

            xyz, _ = ic_geometry.ic_to_cartesian(x_raw)
            angles = compute_5_dihedrals(xyz)  # [B,5] on device

            for i in range(5):
                bin_idx = _angles_to_bin_indices(angles[:, i], int(n_bins))
                counts = torch.bincount(bin_idx, minlength=int(n_bins)).to(torch.float64).cpu().numpy()
                hist_model[i] += counts

            if phi_psi_filled < n_w2:
                take = min(n_w2 - phi_psi_filled, n_b)
                phi_psi_buf[phi_psi_filled:phi_psi_filled + take] = angles[:take, :2].detach().cpu().numpy()
                phi_psi_filled += take

            n_done += n_b
            if n_done % report_every == 0 or n_done == n_kl:
                print(f"  KL streaming: {n_done}/{n_kl}")

    return hist_model, phi_psi_buf[:phi_psi_filled]


# ============================================================
# Main Evaluation
# ============================================================

def run_eval_adp(config: EvalConfig) -> Dict[str, Any]:
    """Run ADP evaluation with all metrics."""
    from msampler.geometry.internal_coords import InternalCoordinateGeometry, TorsionEncoder
    from msampler.geometry.normalizer import EncodedICNormalizer, PerDimensionNormalizer
    from msampler.geometry import detect_clashes
    from msampler.utils import seed_everything, get_system_cache_dir, get_project_root

    # Set seed
    seed_everything(config.seed)

    print("=" * 60)
    print("ADP Evaluation")
    print("=" * 60)
    print(f"Checkpoint: {config.checkpoint}")
    print(f"Energy samples: {config.n_samples}, Steps: {config.n_ode_steps}")
    print(f"Rejection: {config.use_rejection}, Threshold: {config.clash_threshold}nm")
    print(f"Seed: {config.seed}")
    print()

    device = config.device

    if config.asbs_align:
        config.n_kl_samples = 10_000_000
        config.n_w2_samples = 10_000
        config.n_kl_gt_samples = -1  # Use full GT (hist).
        config.n_w2_gt_samples = 10_000
        config.compute_energy_stats = False
        config.use_rejection = False
        print("[ASBS Align] KL=10,000,000 samples, W2=10,000 samples; skip energy/rejection.")

    # Load model
    model, ckpt = load_model(config.checkpoint, device)
    model_dim = ckpt['model_state_dict']['input_proj.weight'].shape[1]
    use_sincos = (model_dim == 79)
    rwtb_cfg = ckpt.get('config', {}).get('rwtb', {})
    use_standard_normal_base = (rwtb_cfg.get('final_base_type') == 'standard_normal')
    print(f"Model dimension: {model_dim} ({'sin/cos' if use_sincos else 'raw IC'})")
    if use_standard_normal_base:
        print("Base distribution: standard_normal (N(0, I) in normalized IC space)")

    # Find cache dir & project root
    cache_dir = get_system_cache_dir('adp')
    project_root = get_project_root()

    # Load REMD cache if needed (or when present for prior samples / GT fallback)
    remd_path = cache_dir / 'remd_samples.pt'
    data = torch.load(remd_path, weights_only=False) if remd_path.exists() else {}
    if use_standard_normal_base:
        prior_samples = None
    else:
        if not data:
            raise FileNotFoundError(
                f"ADP REMD cache not found at {remd_path}; run `python -m msampler.train --system.name adp --stage remd` first."
            )
        prior_samples = data.get('samples_prior', data.get('x_1_pool', data.get('x_1')))
        if prior_samples is None:
            raise KeyError("remd_samples.pt missing prior samples ('samples_prior', 'x_1_pool', or 'x_1').")

    # Load GT XYZ
    gt_candidates = []
    if config.gt_path is not None:
        gt_candidates.append(config.gt_path)
    gt_candidates.extend([
        project_root / 'data/adp/gt/Ala2TSF300.npy',
        project_root / 'data/adp/gt/adp_coords.pt',
        cache_dir / 'Ala2TSF300.npy',
    ])
    gt_xyz_path = next((p for p in gt_candidates if p.exists()), None)
    if gt_xyz_path is not None:
        if gt_xyz_path.suffix == '.pt':
            loaded_gt = torch.load(gt_xyz_path, weights_only=False)
            if isinstance(loaded_gt, dict):
                loaded_gt = loaded_gt.get('xyz', loaded_gt.get('coords', loaded_gt.get('x_0_xyz')))
            gt_xyz_all = loaded_gt.detach().cpu().numpy()
        else:
            gt_xyz_all = np.load(gt_xyz_path, mmap_mode='r')
    elif 'x_0_xyz' in data:
        gt_xyz_all = data['x_0_xyz'].reshape(-1, 22, 3).cpu().numpy()
    else:
        raise FileNotFoundError(
            "ADP ground truth not found. Provide --gt-path, place Ala2TSF300.npy under data/adp/gt/, "
            "or run `--stage remd` first."
        )

    if gt_xyz_all.ndim == 2 and gt_xyz_all.shape[-1] == 66:
        gt_xyz_all = gt_xyz_all.reshape(-1, 22, 3)

    print(f"GT samples available: {len(gt_xyz_all)}")

    # Setup geometry
    ic_geometry = InternalCoordinateGeometry(device=device)
    gt0 = torch.from_numpy(np.asarray(gt_xyz_all[0:1], dtype=np.float32).copy()).to(device)
    ic_geometry.cartesian_to_ic(gt0)

    # Load normalizer
    norm_filename = 'normalizer_encoded.json' if use_sincos else 'normalizer.json'
    norm_path = next(
        (
            p for p in (
                cache_dir / norm_filename,
                config.checkpoint.parent / norm_filename,
                config.checkpoint.parent.parent / norm_filename,
            )
            if p.exists()
        ),
        cache_dir / norm_filename,
    )
    torsion_encoder = None
    if use_sincos:
        normalizer = EncodedICNormalizer.load(norm_path, device=device)
        torsion_encoder = TorsionEncoder(n_bonds=21, n_angles=20, n_torsions=19)
    else:
        normalizer = PerDimensionNormalizer.load(norm_path, device=device)

    results: Dict[str, Any] = {}

    # ============================================================
    # Energy/Clash (optional, computed on n_samples)
    # ============================================================
    if config.compute_energy_stats:
        print(f"\nGenerating {config.n_samples} samples for energy/clash stats...")
        xyz, energies, gen_stats = generate_samples_adp(
            model=model,
            prior_samples=prior_samples,
            normalizer=normalizer,
            torsion_encoder=torsion_encoder,
            ic_geometry=ic_geometry,
            n_samples=config.n_samples,
            n_steps=config.n_ode_steps,
            device=device,
            use_rejection=config.use_rejection,
            clash_threshold=config.clash_threshold,
            max_attempts=config.max_resample_attempts,
            use_standard_normal_base=use_standard_normal_base,
            model_dim=model_dim,
        )

        n_valid = len(xyz)
        print(f"Generated: {gen_stats['n_generated']}, Rejected: {gen_stats.get('n_rejected', 0)}, Final: {n_valid}")
        results.update({'n_samples': n_valid, **gen_stats})

        print("\n--- Energy Statistics ---")
        results['E_median'] = energies.median().item()
        results['E_mean'] = energies.mean().item()
        results['E_std'] = energies.std().item()
        results['E_p95'] = energies.quantile(0.95).item()
        results['E_p99'] = energies.quantile(0.99).item()
        results['E_max'] = energies.max().item()
        results['n_E_gt_100'] = (energies > 100).sum().item()
        results['n_E_gt_1e4'] = (energies > 1e4).sum().item()

        print(f"E_median: {results['E_median']:.2f} kT")
        print(f"E_mean:   {results['E_mean']:.2f} ± {results['E_std']:.2f} kT")
        print(f"E_p99:    {results['E_p99']:.2f} kT")
        print(f"Outliers: E>100: {results['n_E_gt_100']}, E>1e4: {results['n_E_gt_1e4']}")

        print("\n--- Clash Statistics ---")
        min_dists, is_clash = detect_clashes(xyz, threshold=config.clash_threshold)
        results['min_dist_min'] = min_dists.min().item()
        results['min_dist_median'] = min_dists.median().item()
        results['n_clash_final'] = is_clash.sum().item()
        results['clash_ratio'] = results['n_clash_final'] / max(1, n_valid)

        print(f"min_dist: min={results['min_dist_min']:.3f}nm, median={results['min_dist_median']:.3f}nm")
        print(f"n_clash:  {results['n_clash_final']}/{n_valid} ({results['clash_ratio']*100:.1f}%)")

    # ============================================================
    # KL / W2 (streaming; supports large sample sizes)
    # ============================================================
    n_kl_samples = int(config.n_kl_samples or config.n_samples)
    n_w2_samples = int(config.n_w2_samples or config.n_samples)
    if int(config.n_kl_gt_samples) == -1:
        n_kl_gt = 0  # sentinel: use all
    elif int(config.n_kl_gt_samples) == 0:
        n_kl_gt = int(config.n_gt_samples)
    else:
        n_kl_gt = int(config.n_kl_gt_samples)
    n_w2_gt = int(config.n_w2_gt_samples) if int(config.n_w2_gt_samples) != 0 else int(config.n_gt_samples)

    print("\n--- Metric Budgets ---")
    kl_gt_used = len(gt_xyz_all) if n_kl_gt == 0 else n_kl_gt
    print(f"KL: model={n_kl_samples}, GT={kl_gt_used}, bins={config.kl_bins}")
    print(f"W2: model={n_w2_samples}, GT={n_w2_gt}, projections={config.w2_n_projections}")

    print("\nBuilding GT histograms / W2 subset...")
    hist_gt, gt_phi_psi = build_gt_histograms_and_w2_subset(
        gt_xyz_all,
        n_kl=n_kl_gt,
        n_w2=n_w2_gt,
        n_bins=int(config.kl_bins),
        seed=int(config.seed),
    )

    print("\nStreaming model histograms / W2 subset...")
    hist_model, gen_phi_psi = stream_model_histograms_and_w2_subset(
        model=model,
        prior_samples_raw=prior_samples.float() if prior_samples is not None else None,
        normalizer=normalizer,
        torsion_encoder=torsion_encoder if use_sincos else None,
        ic_geometry=ic_geometry,
        n_kl=n_kl_samples,
        n_w2=n_w2_samples,
        n_steps=int(config.n_ode_steps),
        n_bins=int(config.kl_bins),
        device=device,
        seed=int(config.seed),
        use_standard_normal_base=use_standard_normal_base,
        model_dim=model_dim,
    )

    print("\n--- Dihedral KL Divergence ---")
    kl_values = _kl_from_histograms(hist_model, hist_gt, eps=1e-10)
    dihedral_names = ['phi', 'psi', 'gamma1', 'gamma2', 'gamma3']

    for name, kl in zip(dihedral_names, kl_values):
        results[f'KL_{name}'] = kl
        print(f"KL({name}): {kl:.4f}")

    # W2 on (φ, ψ) joint
    print("\n--- Ramachandran W2 ---")
    w2 = compute_w2_2d(
        gen_phi_psi,
        gt_phi_psi,
        n_projections=int(config.w2_n_projections),
        seed=int(config.seed),
    )
    results['W2_phi_psi'] = w2
    print(f"W2(φ,ψ): {w2:.4f}")

    # GT comparison
    if config.compute_energy_stats and 'energies_target' in data:
        print("\n--- GT Comparison ---")
        kT = 8.314462618e-3 * 300.0
        gt_energies = data['energies_target'] / kT
        results['GT_E_median'] = gt_energies.median().item()
        results['E_gap'] = results['E_median'] - results['GT_E_median']
        print(f"GT E_median: {results['GT_E_median']:.2f} kT")
        print(f"Model E_median: {results['E_median']:.2f} kT")
        print(f"Gap: {results['E_gap']:.2f} kT")

    # ============================================================
    # Summary Table (ASBS paper format)
    # ============================================================

    print("\n" + "=" * 60)
    print("SUMMARY (ASBS Paper Format)")
    print("=" * 60)
    print(f"{'Metric':<15} {'ASBS (paper)':>12} {'Ours':>12}")
    print("-" * 40)
    print(f"{'KL(φ)':<15} {'0.02':>12} {results['KL_phi']:>12.4f}")
    print(f"{'KL(ψ)':<15} {'0.01':>12} {results['KL_psi']:>12.4f}")
    print(f"{'KL(γ1)':<15} {'0.03':>12} {results['KL_gamma1']:>12.4f}")
    print(f"{'KL(γ2)':<15} {'0.02':>12} {results['KL_gamma2']:>12.4f}")
    print(f"{'KL(γ3)':<15} {'0.02':>12} {results['KL_gamma3']:>12.4f}")
    print(f"{'W2(φ,ψ)':<15} {'0.25':>12} {results['W2_phi_psi']:>12.4f}")
    print("=" * 60)

    # Save results
    if config.output_dir is not None or config.save_samples:
        output_dir = config.output_dir or (config.checkpoint.parent.parent / 'eval')
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save metrics
        with open(output_dir / 'metrics.json', 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nMetrics saved to {output_dir / 'metrics.json'}")

        if config.save_samples:
            payload = {
                'hist_model': hist_model,
                'hist_gt': hist_gt,
                'gt_phi_psi': gt_phi_psi,
                'gen_phi_psi': gen_phi_psi,
            }
            if config.compute_energy_stats:
                payload.update({'xyz': xyz, 'energies': energies})
            torch.save(payload, output_dir / 'samples.pt')
            print(f"Samples saved to {output_dir / 'samples.pt'}")

    return results


# ============================================================
# CLI Entry Point
# ============================================================

def main():
    config = tyro.cli(EvalConfig)

    # Validate input
    if config.checkpoint is None and config.samples is None:
        raise ValueError("Must provide either --checkpoint or --samples")

    system = config.system.lower()

    if system in CLASSIC_SYSTEMS:
        run_eval_classic(config)
    elif system in IC_SYSTEMS:
        if config.samples is not None:
            raise ValueError(f"IC systems ({IC_SYSTEMS}) require --checkpoint, not --samples")
        run_eval_adp(config)
    elif system in COMING_SOON_SYSTEMS:
        raise NotImplementedError(
            f"Code release for '{system}' is coming soon. "
            "Currently released benchmarks: dw4, adp."
        )
    else:
        raise ValueError(f"Unknown system: {system}. Supported: {CLASSIC_SYSTEMS | IC_SYSTEMS}")


main_cli = main  # Alias for pyproject.toml entry point

if __name__ == '__main__':
    main()
