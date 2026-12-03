"""
Base Configuration Classes
===========================

Unified configuration system using dataclasses and tyro.

Usage:
    # CLI
    python train.py --stage teacher --system.name dw4

    # From YAML
    config = TrainConfig.from_yaml('configs/dw4.yaml')
"""
from dataclasses import dataclass, field
from typing import Literal, Optional, Dict, Tuple
from pathlib import Path
import yaml
import torch


@dataclass
class SystemConfig:
    """System-specific configuration."""

    name: Literal['dw4', 'adp'] = 'dw4'
    """System name: dw4 or adp (alanine-dipeptide)."""

    geometry: Literal['euclidean', 'torus', 'internal'] = 'euclidean'
    """Geometry type: euclidean for Cartesian, torus for periodic angles, internal for IC."""

    dim: int = 8
    """Total dimension of state space (n_particles * spatial_dim)."""

    n_particles: int = 4
    """Number of particles."""

    spatial_dim: int = 2
    """Spatial dimension per particle (2D or 3D)."""

    temperature: float = 1.0
    """Target temperature for Boltzmann sampling (reduced units or Kelvin)."""

    # Prior sampling settings
    T_target: float = 1.0
    """Target temperature for REMD sampling."""

    T_prior: float = 20.0
    """Prior temperature for high-T sampling (not involved in REMD exchange)."""

    # Normalization settings
    normalize_groups: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    """Dimension groups for normalization, e.g., {'bonds': (0, 21), 'angles': (21, 41)}."""

    # REMD parameters
    n_samples: int = 10000
    """Number of samples to generate."""

    n_replicas: int = 4
    """Number of REMD replicas."""

    n_iterations: int = 20000
    """Number of REMD iterations."""

    n_steps_per_iter: int = 50
    """Langevin steps per REMD iteration."""

    burn_in_fraction: float = 0.2
    """Fraction of samples to discard as burn-in."""

    burn_in_iterations: Optional[int] = None
    """Optional explicit REMD burn-in, used when a continued chain shares a prefix."""

    sampling_seed: Optional[int] = None
    """Optional explicit seed forwarded to external samplers such as OpenMM."""

    remd_dt: float = 0.005
    """Langevin integrator step size for REMD."""

    # --- DW4 parameters ---
    dw_a: float = 0.9
    """DW4 quartic coefficient."""

    dw_b: float = -4.0
    """DW4 quadratic coefficient."""

    dw_offset: float = 4.0
    """DW4 distance offset."""

    dw_c: float = 0.0
    """DW4 constant term. ASBS default: 0."""

    # --- LJ parameters (ASBS/DEM compatible) ---
    lj_epsilon: float = 1.0
    """LJ well depth epsilon."""

    lj_rm: float = 1.0
    """LJ well radius rm (minimum position). ASBS uses rm=1.0."""

    oscillator: bool = True
    """Enable oscillator term (harmonic trap). Required for T >= 0.25."""

    oscillator_scale: float = 1.0
    """Oscillator force constant. Matches ASBS default."""

    gt_source: str = 'download'
    """Ground truth source. 'download': use DEM GT, 'remd': run REMD sampling."""

    use_gt_init: bool = True
    """Use GT samples to initialize REMD when available."""

    # Prior configuration (for download mode)
    prior_type: Literal['harmonic', 'centered_gauss'] = 'harmonic'
    """Prior distribution type for download mode."""

    prior_mode: Literal['match_asbs', 'unit_normalized', 'custom'] = 'unit_normalized'
    """Prior scale mode:
    - 'match_asbs': Use ASBS scale (e.g. 2.0 for DW4)
    - 'unit_normalized': Scale so normalized std ≈ 1 (default, recommended)
    - 'custom': Use prior_scale value
    """

    prior_scale: Optional[float] = None
    """Custom prior scale (only used when prior_mode='custom')."""

    # --- Molecular system parameters (ADP) ---
    coord_mode: Literal['cartesian', 'internal'] = 'cartesian'
    """Coordinate mode: cartesian or internal (IC)."""

    use_sincos_torsion: bool = False
    """Use sin/cos encoding for torsion angles."""

    temperature_kelvin: float = 300.0
    """Physical temperature in Kelvin (for OpenMM systems)."""

    implicit_solvent: bool = True
    """Use implicit solvent (for OpenMM systems)."""

    # --- Network architecture (unified, no separate ModelConfig) ---
    network: Literal['mlp', 'egnn'] = 'mlp'
    """Network architecture: mlp or egnn."""

    hidden_dim: int = 256
    """Hidden dimension for network layers."""

    n_layers: int = 4
    """Number of residual blocks."""

    time_emb_dim: int = 64
    """Dimension of sinusoidal time embedding."""

    activation: Literal['silu', 'relu', 'tanh'] = 'silu'
    """Activation function."""


@dataclass
class TeacherConfig:
    """OT-FM teacher training configuration."""

    n_epochs: int = 2000
    """Number of training epochs."""

    batch_size: int = 4096
    """Training batch size."""

    lr: float = 1e-3
    """Learning rate."""

    weight_decay: float = 1e-5
    """Weight decay for optimizer."""

    use_ot: bool = True
    """Use optimal transport pairing (vs natural pairing)."""

    use_augmentation: bool = True
    """Apply SE(2)/SE(3) augmentation."""

    augment_prob: float = 0.5
    """Probability of applying augmentation."""

    n_ode_steps: int = 100
    """Number of ODE integration steps for inference."""

    eval_every: int = 100
    """Evaluate every N epochs."""

    n_eval_samples: int = 1000
    """Number of samples for evaluation."""

    clip_norm: Optional[float] = 6.0
    """Optional clamp range for normalized states during ODE integration (stability)."""

    # EMA settings
    use_ema: bool = True
    """Use Exponential Moving Average for evaluation and student initialization."""

    ema_decay: float = 0.999
    """EMA decay rate (max decay if warmup enabled). Higher = smoother averaging."""

    ema_warmup: bool = True
    """Enable EMA warmup (decay increases gradually from ~0.1 to max_decay)."""

    ema_warmup_steps: int = 10
    """EMA warmup parameter. Higher = slower warmup. At step=0 decay≈0.1, at step→∞ decay→max."""


@dataclass
class StudentConfig:
    """TB student fine-tuning configuration."""

    n_epochs: int = 500
    """Number of fine-tuning epochs."""

    batch_size: int = 256
    """Micro-batch size for each forward pass."""

    grad_accum_steps: int = 1
    """Gradient accumulation steps. Effective batch = batch_size * grad_accum_steps."""

    lr: float = 1e-4
    """Learning rate for student network."""

    lr_logZ: float = 1e-2
    """Learning rate for partition function logZ."""

    n_ode_steps: int = 50
    """Number of ODE steps (fewer for memory efficiency)."""

    eval_every: int = 50
    """Evaluate every N epochs."""

    n_eval_samples: int = 1000
    """Number of samples for evaluation."""

    save_every: Optional[int] = None
    """Save a checkpoint every N epochs (None to disable)."""

    debug_tb_terms: bool = False
    """If True, log TB term scales each epoch for debugging."""

    online: bool = False
    """If True, sample from N(0,I) and denormalize; if False, use fixed REMD prior samples."""

    off_policy_enabled: bool = False
    """Enable off-policy TB using x0 samples."""

    off_policy_ratio: float = 0.5
    """Fraction of off-policy loss in the mixed TB objective (0.0-1.0)."""

    off_policy_x0_source: Literal['auto', 'remd', 'gt'] = 'auto'
    """Source for x0 samples: auto (prefer REMD, fallback to GT), remd, or gt."""

    clip_norm: Optional[float] = 6.0
    """Optional clamp range for normalized states during ODE integration (stability)."""

    use_fp16: bool = False
    """Enable FP16 mixed precision training via Accelerate."""


@dataclass
class RWTBConfig:
    """Reference-Weighted Trajectory Balance (Phase II) configuration.

    A frozen Phase-I reference map produces weighted endpoints; a final CNF
    `p_phi(x)` is trained by minimizing the self-normalized weighted squared
    endpoint residual `(log p_phi(x) + E(x) + logZ)^2`.
    """

    n_epochs: int = 500
    """Number of RWTB training epochs."""

    batch_size: int = 256
    """Batch size for RWTB endpoint residual training."""

    lr: float = 1e-4
    """Learning rate for the final CNF/GFlowNet."""

    lr_logZ: float = 1e-2
    """Learning rate for trainable log partition estimate."""

    weight_decay: float = 1e-5
    """Weight decay for final CNF optimization."""

    n_ode_steps: int = 50
    """Number of ODE steps for final CNF density evaluation and sampling."""

    reference_n_ode_steps: int = 50
    """Number of ODE steps for frozen reference endpoint and logdet computation."""

    divergence_n_samples: int = 1
    """Number of Hutchinson samples for divergence estimation."""

    eval_every: int = 50
    """Evaluate every N epochs."""

    n_eval_samples: int = 1000
    """Number of final CNF samples for evaluation."""

    save_every: Optional[int] = None
    """Save a checkpoint every N epochs (None to disable)."""

    init_logZ: float = 0.0
    """Initial value for trainable logZ. Used as-is when
    init_logZ_from_reference=False; otherwise overridden by the weighted
    closed-form estimate before training starts."""

    init_logZ_from_reference: bool = True
    """Estimate logZ from the first reference batch via the closed-form
    weighted minimizer of RWTBLoss in the scalar logZ. Counters the
    init_logZ=0.0 footgun on systems with non-zero typical reduced energy
    (e.g. DW-4 needs logZ~28; default 0.0 produces NaN within ~6 epochs).
    Naming aligned with upstream the reference RWTB implementation
    ; msampler default differs (True vs upstream False) due
    to the documented NaN footgun on real systems."""

    init_from_reference: bool = True
    """Initialize the final CNF from the Phase-I reference checkpoint."""

    proposal_type: Literal[
        'auto',
        'high_temp',
        'high_temp_boltzmann',
        'standard_normal',
    ] = 'auto'
    """Reference proposal type for RWTB.

    'auto' resolves to 'high_temp_boltzmann', using the REMD x_1 pool with
    reduced energy -E / T_prior as the physical prior.
    """

    proposal_std: Optional[float] = None
    """Optional Gaussian proposal std (if using an analytic Gaussian proposal)."""

    final_base_type: Literal['standard_normal', 'high_temp_boltzmann'] = 'standard_normal'
    """Analytic base distribution for standalone final sampling.

    'standard_normal' pairs with an isotropic N(0, I) base distribution.
    'high_temp_boltzmann' samples from the same x_1 pool the proposal uses
    and evaluates `log p(z) = -E(z) / energy_denominator` (with any unknown
    partition function absorbed by trainable logZ)."""

    energy_units: Literal[
        'auto',
        'already_reduced',
        'reduced_at_target',
        'raw_over_temperature',
        'kj_per_mol',
    ] = 'auto'
    """How raw system energies are converted to dimensionless reduced energies.

    ``reduced_at_target`` means the energy callable returns
    ``U / (k_B T_target)``.  At another physical temperature ``T`` it must
    therefore be divided by ``T / T_target``.
    """

    com_handling: Literal['none', 'projected'] = 'none'
    """COM handling during RWTB ODEs; 'projected' is practical but breaks
    strict CNF density semantics."""

    logw_clip: Optional[float] = None
    """Optional symmetric clipping radius around max log-weight before
    exponentiation. Finite values bias the estimator (clipped weights); leave
    None for unbiased self-normalized weighting."""

    tail_weight: float = 0.0
    """Weight for model-sampled high-energy tail penalty; 0 disables it.
    Mirrors upstream the reference RWTB implementation ."""

    tail_energy_quantile: float = 0.995
    """Reference-buffer energy quantile used as tail threshold when
    tail_energy_cut is None."""

    tail_energy_cut: Optional[float] = None
    """Optional explicit reduced-energy threshold for tail penalty."""

    tail_batch_size: Optional[int] = None
    """Optional batch size for model-sampled tail control. Defaults to
    rwtb.batch_size when None."""

    tail_residual_weight: float = 0.0
    """Weight for late model-sampled positive-residual CVaR tail
    calibration; 0 disables it."""

    tail_residual_start_epoch: int = 0
    """Epoch index at which positive-residual CVaR tail calibration starts."""

    tail_residual_top_frac: float = 0.01
    """High-energy fraction of model samples used for positive-residual
    CVaR."""

    tail_residual_huber_delta: float = 10.0
    """Huber transition delta for positive residuals in tail calibration."""

    tail_residual_batch_size: Optional[int] = None
    """Optional model-sampled batch size for positive-residual CVaR.
    Defaults to rwtb.batch_size when None."""

    min_ess_frac_warn: float = 0.05
    """ESS fraction threshold recorded for low-weight-quality diagnostics."""

    use_reference_buffer: bool = True
    """Precompute and reuse frozen reference endpoints and weights."""

    reference_buffer_size: int = 100000
    """Number of weighted reference endpoints to keep in the RWTB buffer."""

    reference_buffer_path: Optional[Path] = None
    """Optional path for the precomputed RWTB reference buffer."""

    use_fp16: bool = False
    """Enable FP16 mixed precision training via Accelerate."""


@dataclass
class DataConfig:
    """Data paths and generation configuration."""

    buffer_dir: Path = field(default_factory=lambda: Path('buffers'))
    """Directory for data buffers."""

    model_dir: Path = field(default_factory=lambda: Path('models'))
    """Directory for saved models."""

    figure_dir: Path = field(default_factory=lambda: Path('figures'))
    """Directory for figures."""

    gt_path: Optional[Path] = None
    """Path to ground truth samples."""

    prior_path: Optional[Path] = None
    """Path to prior/heating trajectory data."""

    teacher_path: Optional[Path] = None
    """Path to trained teacher model (for student training)."""


@dataclass
class TrainConfig:
    """Master configuration combining all sub-configs."""

    system: SystemConfig = field(default_factory=SystemConfig)
    """System configuration (includes network architecture params)."""

    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    """Teacher training configuration."""

    student: StudentConfig = field(default_factory=StudentConfig)
    """Student fine-tuning configuration."""

    rwtb: RWTBConfig = field(default_factory=RWTBConfig)
    """Reference-reweighted TB (improved Phase II) configuration."""

    data: DataConfig = field(default_factory=DataConfig)
    """Data paths configuration."""

    # Global settings
    stage: Literal['remd', 'teacher', 'student', 'rwtb', 'all', 'eval'] = 'teacher'
    """Training stage to run."""

    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    """Device for training."""

    seed: int = 42
    """Random seed."""

    # Logging
    use_swanlab: bool = False
    """Enable swanlab logging. Off by default; opt in via --use-swanlab."""

    project_name: str = 'msampler'
    """SwanLab project name."""

    run_name: Optional[str] = None
    """SwanLab run name (auto-generated if None)."""

    @classmethod
    def from_yaml(cls, path: str) -> 'TrainConfig':
        """Load config from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)

        # Recursively convert nested dicts to dataclass instances
        def convert_nested(data_dict, target_cls):
            if data_dict is None:
                return target_cls()
            result = {}
            for field_name, field_type in target_cls.__dataclass_fields__.items():
                if field_name in data_dict:
                    value = data_dict[field_name]
                    # Handle nested dataclasses
                    if hasattr(field_type.type, '__dataclass_fields__'):
                        result[field_name] = convert_nested(value, field_type.type)
                    elif field_type.type == Path or (
                        hasattr(field_type.type, '__origin__') and
                        field_type.type.__origin__ is type(None)
                    ):
                        result[field_name] = Path(value) if value else None
                    else:
                        result[field_name] = value
            return target_cls(**result)

        return convert_nested(data, cls)

    def to_yaml(self, path: str):
        """Save config to YAML file."""
        import dataclasses

        def convert_to_dict(obj):
            if dataclasses.is_dataclass(obj):
                result = {}
                for f in dataclasses.fields(obj):
                    value = getattr(obj, f.name)
                    result[f.name] = convert_to_dict(value)
                return result
            elif isinstance(obj, Path):
                return str(obj)
            else:
                return obj

        data = convert_to_dict(self)
        with open(path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

    def ensure_dirs(self):
        """Create necessary directories."""
        self.data.buffer_dir.mkdir(parents=True, exist_ok=True)
        self.data.model_dir.mkdir(parents=True, exist_ok=True)
        self.data.figure_dir.mkdir(parents=True, exist_ok=True)
