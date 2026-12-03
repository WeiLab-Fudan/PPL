"""
Reference-Weighted Trajectory Balance (RWTB) Trainer.

Method summary:

  Phase I (frozen): reference map G_ref: z -> x trained by Flow Matching.
  Phase II (this trainer): final CNF G_phi trained via

      L(phi, logZ) = sum_i w_i * (log p_phi(x_i) + E(x_i) + logZ)^2 / sum_i w_i

  with x_i = G_ref(z_i) endpoints, log w_i = -E(x_i) + logdet_ref - log nu(z_i)
  self-normalized importance weights, and logZ a learnable scalar.
"""
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional
import json
import math
import os
import warnings

import torch
import torch.nn as nn
try:
    from accelerate import Accelerator
except ImportError:
    class Accelerator:
        def __init__(self, mixed_precision: str = 'no'):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.is_main_process = True
            self.process_index = 0
            self.num_processes = 1
            self.mixed_precision = mixed_precision

        def prepare(self, *objects):
            return objects if len(objects) > 1 else objects[0]

        def backward(self, loss):
            loss.backward()

        def unscale_gradients(self, optimizer=None):
            return None

        def wait_for_everyone(self):
            return None

        def unwrap_model(self, model):
            return model
from tqdm import tqdm

from .base import BaseTrainer
from ..ode.integrators import integrate_ode, integrate_ode_with_logdet
from ..utils import run_main_process_step


class StandardNormal:
    """Analytic standard-normal base distribution for standalone final sampling."""

    def __init__(self, dim: int, device: str = 'cuda'):
        self.dim = int(dim)
        self.device = torch.device(device)

    def sample(self, batch_size: int) -> torch.Tensor:
        return torch.randn(int(batch_size), self.dim, device=self.device)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        log_2pi = math.log(2.0 * math.pi)
        return -0.5 * (x.square() + log_2pi).sum(dim=-1)

    def log_prob_unnormalized(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_prob(x)


class HighTempProposal:
    """Empirical high-temperature Boltzmann proposal.

    Samples are drawn (with replacement) from a precomputed pool; the
    unnormalized log-density is evaluated as `-E(z) / energy_denominator`
    where `energy_denominator` is whatever divisor turns the raw energy into
    the reduced units used at temperature `T_prior`. The unknown proposal
    normalizer cancels under self-normalized weighting.
    """

    def __init__(
        self,
        samples: torch.Tensor,
        energy_fn: Callable[[torch.Tensor], torch.Tensor],
        T_prior: float,
        device: str = 'cuda',
        energy_denominator: Optional[float] = None,
    ):
        self.samples = samples.to(device)
        self.energy_fn = energy_fn
        self.T_prior = float(T_prior)
        self.energy_denominator = float(energy_denominator or T_prior)
        self.device = torch.device(device)
        self.n_samples = len(samples)

    def sample(self, batch_size: int) -> torch.Tensor:
        idx = torch.randint(0, self.n_samples, (int(batch_size),), device=self.device)
        return self.samples[idx]

    def log_prob_unnormalized(self, z: torch.Tensor) -> torch.Tensor:
        return -self.energy_fn(z) / self.energy_denominator


class HighTempBoltzmannBase(HighTempProposal):
    """Analytic high-temperature Boltzmann base for RWTB final sampling.

    Same x_1 pool + reduced-energy density as `HighTempProposal`, but
    `log_prob` returns the (unnormalized) reduced-energy log density
    directly. RWTB's trainable scalar logZ absorbs the unknown
    normalization constant.
    """

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return self.log_prob_unnormalized(z)


def _weight_statistics(log_weights: torch.Tensor) -> Dict[str, float]:
    """Return stable statistics for one vector of (possibly unnormalized) log weights.

    No observations are filtered.  A batch containing any non-finite log
    weight is explicitly assigned ESS/N=0; the remaining distributional
    statistics are undefined and therefore reported as NaN (D2 as +inf).
    """
    flat = log_weights.detach().reshape(-1).to(dtype=torch.float64)
    n = int(flat.numel())
    nonfinite_count = int((~torch.isfinite(flat)).sum().item())
    if n == 0 or nonfinite_count:
        return {
            'ess_frac': 0.0,
            'top1_weight_mass': float('nan'),
            'max_normalized_weight': float('nan'),
            'logw_std': float('nan'),
            'empirical_d2': float('inf'),
            'nonfinite_count': float(nonfinite_count),
        }

    # Center before every logsumexp calculation.  Besides being invariant to
    # additive constants, this avoids overflow in 2*log_weights for large
    # but finite inputs.
    shifted = flat - flat.max()
    log_sum_w = torch.logsumexp(shifted, dim=0)
    log_ess_frac = (
        2.0 * log_sum_w
        - torch.logsumexp(2.0 * shifted, dim=0)
        - math.log(n)
    )
    # ESS/N cannot exceed one.  Clamp only the tiny positive roundoff that
    # can occur for equal weights.
    log_ess_frac = torch.clamp(log_ess_frac, max=0.0)

    top_k = max(1, math.ceil(0.01 * n))
    top_log_weights = torch.topk(shifted, k=top_k, largest=True).values
    top1_mass = torch.exp(torch.logsumexp(top_log_weights, dim=0) - log_sum_w)
    max_weight = torch.exp(shifted.max() - log_sum_w)

    return {
        'ess_frac': float(torch.exp(log_ess_frac).item()),
        'top1_weight_mass': float(top1_mass.item()),
        'max_normalized_weight': float(max_weight.item()),
        'logw_std': float(flat.std(unbiased=False).item()),
        'empirical_d2': float((-log_ess_frac).item()),
        'nonfinite_count': 0.0,
    }


def importance_weight_diagnostics(
    log_omega: torch.Tensor,
    logw_clip: Optional[float] = None,
) -> Dict[str, float]:
    """Compute raw and actual-training importance-weight diagnostics.

    ``raw_*`` fields always describe the unmodified ``log_omega`` vector.
    ``train_*`` fields describe the weights after applying the same
    max-centering and optional lower clipping used by :class:`RWTBLoss`.
    All ESS calculations are performed with log-sum-exp arithmetic.

    The legacy ``ess_frac`` key remains an alias for ``train_ess_frac`` so
    existing logging and warning code continues to work.
    """
    raw = log_omega.detach().reshape(-1)
    raw_stats = _weight_statistics(raw)

    if raw.numel() and torch.isfinite(raw).all():
        train_log_weights = raw - raw.max()
        if logw_clip is not None:
            train_log_weights = torch.clamp(
                train_log_weights,
                min=-float(logw_clip),
                max=0.0,
            )
    else:
        # Keep every observation.  _weight_statistics will flag the entire
        # batch instead of silently dropping invalid entries.
        train_log_weights = raw
    train_stats = _weight_statistics(train_log_weights)

    diagnostics: Dict[str, float] = {}
    for name, value in raw_stats.items():
        diagnostics[f'raw_{name}'] = value
    for name, value in train_stats.items():
        diagnostics[f'train_{name}'] = value

    # Backwards-compatible and concise aliases.
    diagnostics.update({
        'ess_frac': diagnostics['train_ess_frac'],
        'logw_std': diagnostics['raw_logw_std'],
        'top1_weight_mass': diagnostics['raw_top1_weight_mass'],
        'max_normalized_weight': diagnostics['raw_max_normalized_weight'],
        'empirical_d2': diagnostics['raw_empirical_d2'],
    })
    return diagnostics


def unclipped_gradient_norm(parameters: Iterable[nn.Parameter]) -> torch.Tensor:
    """Compute the global L2 gradient norm without modifying gradients."""
    gradients = [
        parameter.grad.detach()
        for parameter in parameters
        if parameter.grad is not None
    ]
    if not gradients:
        return torch.tensor(0.0)

    device = gradients[0].device
    squared_norm = torch.zeros((), dtype=torch.float64, device=device)
    for gradient in gradients:
        values = gradient.coalesce().values() if gradient.is_sparse else gradient
        squared_norm = squared_norm + values.to(dtype=torch.float64).square().sum()
    return squared_norm.sqrt()


class RWTBLoss(nn.Module):
    """Self-normalized weighted endpoint residual loss with learnable logZ.

    Forward inputs:
        logp_phi_x  : [B] log p_phi(x_i) from the trainable CNF.
        E_target_x  : [B] reduced target energy at x_i.
        log_omega   : [B] reference log importance weights (frozen).

    Returns a dict with the loss + scalar diagnostics (residual stats, ESS,
    weight stats, logZ).
    """

    def __init__(self, init_logZ: float = 0.0, logw_clip: Optional[float] = None):
        super().__init__()
        self.logZ = nn.Parameter(torch.tensor(float(init_logZ)))
        self.logw_clip = logw_clip

    def forward(
        self,
        logp_phi_x: torch.Tensor,
        E_target_x: torch.Tensor,
        log_omega: torch.Tensor,
    ) -> dict:
        residual = logp_phi_x + E_target_x + self.logZ

        flat_log_omega = log_omega.reshape(-1)
        train_log_weights = flat_log_omega - flat_log_omega.max()
        if self.logw_clip is not None:
            train_log_weights = torch.clamp(
                train_log_weights,
                min=-float(self.logw_clip),
                max=0.0,
            )
        # log_softmax is the normalized log-weight equivalent of logsumexp.
        # It stays stable for arbitrarily shifted finite log weights.
        normalized_weights = torch.exp(
            train_log_weights - torch.logsumexp(train_log_weights, dim=0)
        ).detach()
        loss = (normalized_weights * residual.reshape(-1).square()).sum()

        weight_diagnostics = importance_weight_diagnostics(
            log_omega,
            logw_clip=self.logw_clip,
        )
        nonfinite_input_count = sum(
            int((~torch.isfinite(value.detach())).sum().item())
            for value in (logp_phi_x, E_target_x, log_omega, residual)
        )

        return {
            'loss': loss,
            'logZ': self.logZ.item(),
            'residual_mean': residual.detach().mean().item(),
            'residual_std': residual.detach().std(unbiased=False).item(),
            'logw_mean': log_omega.detach().mean().item(),
            'logp_mean': logp_phi_x.detach().mean().item(),
            'E_target_mean': E_target_x.detach().mean().item(),
            'nonfinite_input_count': float(nonfinite_input_count),
            'nonfinite_batch': float(nonfinite_input_count > 0),
            **weight_diagnostics,
        }


def compute_reference_batch(
    reference_model: nn.Module,
    proposal: Any,
    reduced_energy_fn: Callable[[torch.Tensor], torch.Tensor],
    n_steps: int,
    batch_size: int,
    remove_com_fn: Optional[Callable] = None,
    divergence_n_samples: int = 1,
) -> Dict[str, torch.Tensor]:
    """Generate one batch of (x, log_omega, ...) from the frozen reference map."""
    z = proposal.sample(batch_size)

    with torch.enable_grad():
        x_ref, logdet_ref = integrate_ode_with_logdet(
            reference_model,
            z,
            n_steps=n_steps,
            t_start=1.0,
            t_end=0.0,
            remove_com_fn=remove_com_fn,
            create_graph=False,
            divergence_n_samples=divergence_n_samples,
        )

    with torch.no_grad():
        E_x = reduced_energy_fn(x_ref)
        log_nu_z = proposal.log_prob_unnormalized(z)
        log_omega = -E_x + logdet_ref - log_nu_z

    return {
        'z': z.detach(),
        'x': x_ref.detach(),
        'E': E_x.detach(),
        'logdet_ref': logdet_ref.detach(),
        'log_omega': log_omega.detach(),
    }


class RWTBTrainer(BaseTrainer):
    """Phase II RWTB trainer.

    Trains a final CNF `model` to amortize the reweighted reference measure
    induced by the frozen Phase-I `reference_model`. Inference uses only the
    final CNF + analytic `base_dist`; the reference and weights are discarded
    after training.
    """

    def __init__(
        self,
        config: Any,
        model: nn.Module,
        reference_model: nn.Module,
        proposal: Any,
        energy_fn: Callable[[torch.Tensor], torch.Tensor],
        base_dist: Any,
        device: str = 'cuda',
        normalizer: Optional[Any] = None,
        remove_com_fn: Optional[Callable] = None,
        run_dir: Optional[Path] = None,
        accelerator: Optional[Accelerator] = None,
        gt_energies: Optional[torch.Tensor] = None,
        buffer_meta: Optional[Dict[str, Any]] = None,
    ):
        reference_model.eval()
        for param in reference_model.parameters():
            param.requires_grad_(False)

        self.reference_model = reference_model
        self.proposal = proposal
        self.energy_fn = energy_fn
        self.base_dist = base_dist
        self.normalizer = normalizer
        self.remove_com_fn = remove_com_fn
        self.accelerator = accelerator
        self.gt_energies = gt_energies.to(device) if gt_energies is not None else None
        self.reference_buffer = None
        self.buffer_meta = buffer_meta or {}
        self.init_meta: Dict[str, Any] = {}

        self.rwtb_loss = RWTBLoss(
            init_logZ=config.rwtb.init_logZ,
            logw_clip=config.rwtb.logw_clip,
        ).to(device)

        optimizer = torch.optim.AdamW(
            [
                {'params': model.parameters(), 'lr': config.rwtb.lr},
                {'params': [self.rwtb_loss.logZ], 'lr': config.rwtb.lr_logZ},
            ],
            weight_decay=config.rwtb.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.rwtb.n_epochs,
            eta_min=config.rwtb.lr * 0.1,
        )

        super().__init__(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            stage='rwtb',
            device=device,
            run_dir=run_dir,
            project_name=config.project_name,
            run_name=config.run_name or f"{config.system.name}_rwtb",
        )

        if self.accelerator is not None:
            # EGNNVelocityNet has already frozen the exact feature-only
            # parameters that cannot affect its coordinate velocity.  Retain
            # DDP's strict default rather than broadly hiding unused trainable
            # parameters with find_unused_parameters=True.
            self.model, self.rwtb_loss, self.optimizer, self.scheduler = self.accelerator.prepare(
                self.model, self.rwtb_loss, self.optimizer, self.scheduler
            )

    @property
    def is_main_process(self) -> bool:
        return self.accelerator is None or self.accelerator.is_main_process

    @property
    def loss_module(self) -> RWTBLoss:
        if self.accelerator is None:
            return self.rwtb_loss
        return self.accelerator.unwrap_model(self.rwtb_loss)

    def save_checkpoint(
        self,
        filename: str = 'checkpoint.pt',
        extra: Optional[Dict] = None,
    ) -> Path:
        """Save only on rank zero and strip distributed wrapper prefixes."""

        path = self.stage_dir / filename
        if not self.is_main_process:
            return path
        original_model = self.model
        if self.accelerator is not None:
            self.model = self.accelerator.unwrap_model(self.model)
        try:
            return super().save_checkpoint(filename, extra)
        finally:
            self.model = original_model

    def _distributed_any(self, flag: bool) -> bool:
        """Synchronize a failure flag so every DDP rank takes the same branch."""
        if not (
            self.accelerator is not None
            and self.accelerator.num_processes > 1
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            return bool(flag)
        parameter = next(self.model.parameters(), None)
        device = parameter.device if parameter is not None else torch.device(self.device)
        value = torch.tensor(int(bool(flag)), device=device, dtype=torch.int32)
        torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX)
        return bool(value.item())

    def _persist_rank_histories(self) -> Path:
        """Persist every rank's batch diagnostics for unbiased E4 summaries."""
        if not hasattr(self, 'stage_dir'):
            # Lightweight unit-test/downstream trainer shells may intentionally
            # bypass BaseTrainer.__init__ and therefore have no artifact root.
            return Path('history.all_ranks.json')
        rank = (
            int(self.accelerator.process_index)
            if self.accelerator is not None
            else int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
        )
        world_size = (
            int(self.accelerator.num_processes)
            if self.accelerator is not None
            else int(os.environ.get('WORLD_SIZE', '1'))
        )
        rank_path = self.stage_dir / f'history.rank_{rank}.json'
        temporary = rank_path.with_name(f'.{rank_path.name}.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(self.history, indent=2), encoding='utf-8')
        os.replace(temporary, rank_path)
        if self.accelerator is not None:
            self.accelerator.wait_for_everyone()

        combined_path = self.stage_dir / 'history.all_ranks.json'
        if self.is_main_process:
            histories: Dict[str, Any] = {}
            for process_rank in range(world_size):
                path = self.stage_dir / f'history.rank_{process_rank}.json'
                if not path.is_file():
                    raise FileNotFoundError(
                        f'Missing RWTB history for rank {process_rank}: {path}'
                    )
                histories[str(process_rank)] = json.loads(
                    path.read_text(encoding='utf-8')
                )
            combined = {
                'world_size': world_size,
                'histories': histories,
            }
            temporary = combined_path.with_name(
                f'.{combined_path.name}.{os.getpid()}.tmp'
            )
            temporary.write_text(json.dumps(combined, indent=2), encoding='utf-8')
            os.replace(temporary, combined_path)
        if self.accelerator is not None:
            self.accelerator.wait_for_everyone()
        return combined_path

    def _reference_buffer_path(self) -> Path:
        configured = self.config.rwtb.reference_buffer_path
        if configured is not None:
            return Path(configured)
        return Path(self.config.data.buffer_dir) / 'reference_rwtb_buffer.pt'

    def create_reference_buffer(self) -> Dict[str, torch.Tensor]:
        buffer_size = int(self.config.rwtb.reference_buffer_size)
        batch_size = int(self.config.rwtb.batch_size)
        n_batches = math.ceil(buffer_size / batch_size)

        chunks: Dict[str, list] = {
            'z': [],
            'x': [],
            'E': [],
            'logdet_ref': [],
            'log_omega': [],
        }

        self.reference_model.eval()
        for batch_idx in tqdm(range(n_batches), desc='reference-buffer', leave=False):
            current = min(batch_size, buffer_size - batch_idx * batch_size)
            ref = compute_reference_batch(
                reference_model=self.reference_model,
                proposal=self.proposal,
                reduced_energy_fn=self.energy_fn,
                n_steps=self.config.rwtb.reference_n_ode_steps,
                batch_size=current,
                remove_com_fn=self.remove_com_fn,
                divergence_n_samples=self.config.rwtb.divergence_n_samples,
            )
            for key in chunks:
                chunks[key].append(ref[key].detach().cpu())

        buffer = {key: torch.cat(value, dim=0) for key, value in chunks.items()}
        buffer['meta'] = dict(self.buffer_meta)
        path = self._reference_buffer_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
        torch.save(buffer, temporary)
        os.replace(temporary, path)
        return buffer

    def _buffer_meta_matches(self, buffer: Dict[str, Any]) -> bool:
        meta = buffer.get('meta')
        if not isinstance(meta, dict):
            return False
        if meta != self.buffer_meta:
            return False
        expected = int(self.config.rwtb.reference_buffer_size)
        required = ('z', 'x', 'E', 'logdet_ref', 'log_omega')
        for key in required:
            value = buffer.get(key)
            if not torch.is_tensor(value) or value.ndim == 0:
                return False
            if int(value.shape[0]) != expected:
                return False
        if buffer['z'].shape != buffer['x'].shape:
            return False
        if any(buffer[key].ndim != 1 for key in ('E', 'logdet_ref', 'log_omega')):
            return False
        return True

    def load_reference_buffer(self) -> Optional[Dict[str, torch.Tensor]]:
        if not self.config.rwtb.use_reference_buffer:
            return None
        path = self._reference_buffer_path()

        def load_or_create_on_main() -> Dict[str, torch.Tensor]:
            buffer = None
            if path.exists():
                try:
                    candidate = torch.load(path, weights_only=False, map_location='cpu')
                except Exception as exc:
                    warnings.warn(
                        f"Discarding unreadable RWTB reference buffer at {path}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                else:
                    if self._buffer_meta_matches(candidate):
                        buffer = candidate
            if buffer is None:
                buffer = self.create_reference_buffer()
            return buffer

        if self.accelerator is not None:
            buffer = run_main_process_step(
                self.accelerator,
                load_or_create_on_main,
                context="RWTB reference-buffer materialization",
            )
        elif self.is_main_process:
            buffer = load_or_create_on_main()
        else:
            buffer = None

        if buffer is None:
            if not path.exists():
                raise FileNotFoundError(
                    f"Rank-zero reference buffer was not materialized at {path}"
                )
            buffer = torch.load(path, weights_only=False, map_location='cpu')
            if not self._buffer_meta_matches(buffer):
                raise RuntimeError(
                    "Reference buffer metadata, fields, or size differs across ranks"
                )
        return buffer

    def sample_reference_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        if self.reference_buffer is None:
            ref = compute_reference_batch(
                reference_model=self.reference_model,
                proposal=self.proposal,
                reduced_energy_fn=self.energy_fn,
                n_steps=self.config.rwtb.reference_n_ode_steps,
                batch_size=batch_size,
                remove_com_fn=self.remove_com_fn,
                divergence_n_samples=self.config.rwtb.divergence_n_samples,
            )
            return ref

        n = len(self.reference_buffer['x'])
        idx = torch.randint(0, n, (int(batch_size),), device='cpu')
        return {
            key: value[idx].to(self.device)
            for key, value in self.reference_buffer.items()
            if torch.is_tensor(value)
        }

    def cnf_log_prob(self, x: torch.Tensor) -> torch.Tensor:
        eps, logdet_inv = integrate_ode_with_logdet(
            self.model,
            x,
            n_steps=self.config.rwtb.n_ode_steps,
            t_start=0.0,
            t_end=1.0,
            remove_com_fn=self.remove_com_fn,
            create_graph=True,
            divergence_n_samples=self.config.rwtb.divergence_n_samples,
        )
        return self.base_dist.log_prob(eps) + logdet_inv

    def sample(self, n_samples: int, n_steps: Optional[int] = None) -> torch.Tensor:
        n_steps = n_steps or self.config.rwtb.n_ode_steps
        self.model.eval()
        eps = self.base_dist.sample(n_samples)
        return integrate_ode(
            self.model,
            eps,
            n_steps=n_steps,
            t_start=1.0,
            t_end=0.0,
            remove_com_fn=self.remove_com_fn,
        )

    def sample_training_batch(self, n_samples: int, n_steps: Optional[int] = None) -> torch.Tensor:
        """Model-sampled batch for tail penalties (no eval-mode toggle).

        Mirrors upstream the reference RWTB implementation
        . The trainer stays in train mode so dropout/BN
        behave as during the residual-loss step.
        """
        n_steps = n_steps or self.config.rwtb.n_ode_steps
        eps = self.base_dist.sample(n_samples)
        return integrate_ode(
            self.model,
            eps,
            n_steps=n_steps,
            t_start=1.0,
            t_end=0.0,
            remove_com_fn=self.remove_com_fn,
        )

    def init_logZ_from_reference_batch(self, batch_size: int) -> dict:
        """Closed-form weighted init for the scalar logZ.

        For RWTBLoss = sum_i w_i (logp_i + E_i + logZ)^2 / sum_i w_i, the
        unique scalar minimizer in logZ alone is the negative weighted mean
        of the no-logZ residual:

            logZ* = -sum_i w_i * (logp_i + E_i) / sum_i w_i

        Ref's RWTBTrainer leaves logZ at config.rwtb.init_logZ (default 0.0),
        which on real systems produces a residual offset of magnitude tens of
        nats and drives NaN within a few epochs ().
        Recommended initialization (preferred over a fixed constant).

        Honors `config.rwtb.logw_clip` so the init matches the same biased
        loss the trainer actually optimizes.

        Public name aligned with upstream
        the reference RWTB implementation ;
        msampler returns a richer meta dict instead of a bare float so the
        result can be stitched into `buffer_meta` for reproducibility.
        """
        self.model.eval()
        ref = self.sample_reference_batch(batch_size)
        logp_init = self.cnf_log_prob(ref['x']).detach()
        with torch.no_grad():
            residual_no_logZ = logp_init + ref['E']
            log_omega = ref['log_omega']
            train_log_weights = log_omega - log_omega.max()
            if self.config.rwtb.logw_clip is not None:
                train_log_weights = torch.clamp(
                    train_log_weights,
                    min=-float(self.config.rwtb.logw_clip),
                    max=0.0,
                )
            normalized_weights = torch.exp(
                train_log_weights - torch.logsumexp(train_log_weights, dim=0)
            )
            estimate = -(normalized_weights * residual_no_logZ).sum()
            weight_diagnostics = importance_weight_diagnostics(
                log_omega,
                logw_clip=self.config.rwtb.logw_clip,
            )
            ess_frac = weight_diagnostics['train_ess_frac']
        self.loss_module.logZ.data.fill_(estimate.item())
        if (
            self.accelerator is not None
            and self.accelerator.num_processes > 1
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.broadcast(self.loss_module.logZ.data, src=0)
            estimate = self.loss_module.logZ.detach()
        meta = {
            'init_logZ_from_reference_estimate': float(estimate.item()),
            'init_logZ_from_reference_ess_frac': float(ess_frac),
            'init_logZ_from_reference_raw_ess_frac': float(
                weight_diagnostics['raw_ess_frac']
            ),
            'init_logZ_from_reference_batch_size': int(batch_size),
            'init_logZ_from_reference_logp_mean': float(logp_init.mean().item()),
            'init_logZ_from_reference_E_mean': float(ref['E'].mean().item()),
        }
        print(
            f"[RWTB init logZ from reference] estimate={meta['init_logZ_from_reference_estimate']:.4f} "
            f"(ess_frac={meta['init_logZ_from_reference_ess_frac']:.3f}, "
            f"logp_mean={meta['init_logZ_from_reference_logp_mean']:.3f}, "
            f"E_mean={meta['init_logZ_from_reference_E_mean']:.3f})"
        )
        return meta

    def _tail_energy_cut(self, ref: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Resolve the reduced-energy threshold for the model-sampled tail penalty.

        Prefers an explicit `tail_energy_cut`; otherwise uses the
        `tail_energy_quantile` of the reference buffer's energies (or the
        current ref batch when no buffer is loaded). Mirrors upstream
        the reference RWTB implementation .
        """
        configured = getattr(self.config.rwtb, 'tail_energy_cut', None)
        if configured is not None:
            return torch.tensor(float(configured), device=self.device)

        quantile = float(getattr(self.config.rwtb, 'tail_energy_quantile', 0.995))
        if self.reference_buffer is not None and 'E' in self.reference_buffer:
            energies = self.reference_buffer['E'].float().to(self.device)
        else:
            energies = ref['E'].detach().float().to(self.device)
        return torch.quantile(energies, quantile).detach()

    def positive_residual_cvar_loss(
        self,
        batch_size: int,
        top_frac: float,
        huber_delta: float,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """Late-training positive-residual CVaR penalty on high-energy model samples.

        Draws `batch_size` samples from `base_dist`, integrates the CNF with
        gradients (signed logdet), forms the residual `log p_phi(x) + E(x) +
        logZ.detach()`, selects the top-`top_frac` highest-energy samples,
        and applies a Huber-clipped ReLU on positive residuals. Mirrors
        upstream the reference RWTB implementation .
        """
        eps = self.base_dist.sample(batch_size)
        x_gen, logdet_sample = integrate_ode_with_logdet(
            self.model,
            eps,
            n_steps=self.config.rwtb.n_ode_steps,
            t_start=1.0,
            t_end=0.0,
            remove_com_fn=self.remove_com_fn,
            create_graph=True,
            divergence_n_samples=self.config.rwtb.divergence_n_samples,
        )
        logp_gen = self.base_dist.log_prob(eps) - logdet_sample
        E_gen = self.energy_fn(x_gen)
        residual = logp_gen + E_gen + self.loss_module.logZ.detach()

        k = max(1, int(float(top_frac) * int(batch_size)))
        idx = torch.topk(E_gen.detach(), k=k, largest=True).indices
        positive = torch.relu(residual[idx])
        delta = float(huber_delta)
        tail_loss = torch.where(
            positive <= delta,
            0.5 * positive.square(),
            delta * (positive - 0.5 * delta),
        ).mean()

        metrics = {
            'tail_residual_loss': tail_loss.detach().item(),
            'tail_residual_top_frac': float(top_frac),
            'tail_residual_E_mean': E_gen.detach().mean().item(),
            'tail_residual_E_max': E_gen.detach().max().item(),
            'tail_residual_selected_E_min': E_gen.detach()[idx].min().item(),
            'tail_residual_selected_E_mean': E_gen.detach()[idx].mean().item(),
            'tail_residual_selected_residual_mean': residual.detach()[idx].mean().item(),
            'tail_residual_selected_positive_mean': positive.detach().mean().item(),
            'tail_residual_positive_frac': (positive.detach() > 0).float().mean().item(),
        }
        return tail_loss, metrics

    def train(self, n_epochs: Optional[int] = None, eval_every: Optional[int] = None):
        n_epochs = n_epochs or self.config.rwtb.n_epochs
        eval_every = eval_every or self.config.rwtb.eval_every
        batch_size = self.config.rwtb.batch_size
        save_every = self.config.rwtb.save_every
        if not hasattr(self, 'init_meta'):
            # Some lightweight tests and downstream adapters construct a
            # trainer without calling the full initializer.
            self.init_meta = {}

        self.reference_buffer = self.load_reference_buffer()

        if getattr(self.config.rwtb, 'init_logZ_from_reference', False):
            init_meta = self.init_logZ_from_reference_batch(batch_size)
            # Initialization diagnostics describe this optimization run, not
            # the immutable reference buffer.  Mixing them into buffer_meta
            # makes an otherwise valid buffer fail its metadata check on
            # resume.
            self.init_meta = init_meta
            if self.logger:
                self.log(
                    {'init_logZ_from_reference': init_meta['init_logZ_from_reference_estimate']},
                    step=0,
                )

        best_E_mean = float('inf')

        for epoch in range(n_epochs):
            self.epoch = epoch
            self.model.train()

            ref = self.sample_reference_batch(batch_size)
            logp_phi_x = self.cnf_log_prob(ref['x'])
            loss_dict = self.rwtb_loss(
                logp_phi_x=logp_phi_x,
                E_target_x=ref['E'],
                log_omega=ref['log_omega'],
            )
            loss = loss_dict['loss']

            tail_weight = float(getattr(self.config.rwtb, 'tail_weight', 0.0) or 0.0)
            tail_metrics: Dict[str, float] = {}
            if tail_weight > 0.0:
                tail_batch_size = int(
                    getattr(self.config.rwtb, 'tail_batch_size', None) or batch_size
                )
                x_gen = self.sample_training_batch(tail_batch_size)
                E_gen = self.energy_fn(x_gen)
                E_cut = self._tail_energy_cut(ref)
                tail_excess = torch.relu(E_gen - E_cut)
                tail_loss = tail_excess.square().mean()
                loss = loss + tail_weight * tail_loss
                tail_metrics = {
                    'tail_loss': tail_loss.detach().item(),
                    'tail_weight': tail_weight,
                    'tail_E_cut': E_cut.detach().item(),
                    'tail_E_mean': E_gen.detach().mean().item(),
                    'tail_E_max': E_gen.detach().max().item(),
                    'tail_excess_frac': (tail_excess.detach() > 0).float().mean().item(),
                }

            tail_residual_weight = float(
                getattr(self.config.rwtb, 'tail_residual_weight', 0.0) or 0.0
            )
            tail_residual_start = int(
                getattr(self.config.rwtb, 'tail_residual_start_epoch', 0) or 0
            )
            if tail_residual_weight > 0.0 and epoch >= tail_residual_start:
                tail_residual_batch = int(
                    getattr(self.config.rwtb, 'tail_residual_batch_size', None) or batch_size
                )
                tail_residual_loss, tail_residual_metrics = self.positive_residual_cvar_loss(
                    batch_size=tail_residual_batch,
                    top_frac=float(getattr(self.config.rwtb, 'tail_residual_top_frac', 0.01)),
                    huber_delta=float(getattr(self.config.rwtb, 'tail_residual_huber_delta', 10.0)),
                )
                loss = loss + tail_residual_weight * tail_residual_loss
                tail_metrics.update({
                    'tail_residual_weight': tail_residual_weight,
                    **tail_residual_metrics,
                })

            self.optimizer.zero_grad()
            nonfinite_loss = not bool(torch.isfinite(loss.detach()).all().item())
            nonfinite_input = bool(loss_dict.get('nonfinite_batch', 0.0))
            pre_backward_nonfinite = self._distributed_any(
                nonfinite_loss or nonfinite_input
            )
            grad_norm_value = float('nan')
            nonfinite_gradient = False
            optimizer_step = False

            if not pre_backward_nonfinite:
                if self.accelerator is not None:
                    self.accelerator.backward(loss)
                    # Report the physical (unscaled) gradient norm under AMP.
                    # This is a no-op when mixed precision is disabled.
                    self.accelerator.unscale_gradients(self.optimizer)
                else:
                    loss.backward()

                optimizer_parameters = [
                    parameter
                    for group in self.optimizer.param_groups
                    for parameter in group['params']
                ]
                grad_norm = unclipped_gradient_norm(optimizer_parameters)
                grad_norm_value = float(grad_norm.detach().item())
                nonfinite_gradient = not math.isfinite(grad_norm_value)
                nonfinite_gradient = self._distributed_any(nonfinite_gradient)

                if not nonfinite_gradient:
                    # Preserve the historical optimization behavior: only
                    # model gradients are clipped, while the reported norm
                    # covers every optimized parameter (including logZ).
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.optimizer.step()
                    self.scheduler.step()
                    optimizer_step = True

            nonfinite_batch = pre_backward_nonfinite or nonfinite_gradient
            if nonfinite_batch:
                # The epoch remains in history with ESS/N=0 and explicit
                # failure flags; it is never filtered or converted into an
                # apparently successful optimizer update.
                loss_dict['raw_ess_frac'] = 0.0
                loss_dict['train_ess_frac'] = 0.0
                loss_dict['ess_frac'] = 0.0
                warnings.warn(
                    f"RWTB epoch {epoch} contains non-finite values; "
                    "recording ESS/N=0 and skipping the optimizer step.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            record = dict(loss_dict)
            record['loss'] = float(loss.detach().item())
            record['lr'] = self.optimizer.param_groups[0]['lr']
            record['unclipped_grad_norm'] = grad_norm_value
            record['grad_norm'] = grad_norm_value
            record['nonfinite_loss'] = float(nonfinite_loss)
            record['nonfinite_gradient'] = float(nonfinite_gradient)
            record['nonfinite_batch'] = float(nonfinite_batch)
            record['optimizer_step'] = float(optimizer_step)
            record.update(tail_metrics)
            if record['raw_ess_frac'] < self.config.rwtb.min_ess_frac_warn:
                record['low_ess'] = 1.0
            self.history.append(record)

            if self.logger:
                self.log(record, step=epoch)

            if (epoch + 1) % eval_every == 0:
                metrics = self.evaluate()
                if self.logger:
                    self.log(metrics, step=epoch)
                E_mean = metrics['E_mean']
                if E_mean < best_E_mean:
                    best_E_mean = E_mean
                    self.best_metric = E_mean
                    if self.is_main_process:
                        self.save_checkpoint(
                            'rwtb_best.pt',
                            extra={
                                'best_E_mean': best_E_mean,
                                'logZ': self.loss_module.logZ.item(),
                                'rwtb_init_meta': self.init_meta,
                            },
                        )

            if save_every is not None and save_every > 0 and (epoch + 1) % save_every == 0:
                if self.is_main_process:
                    self.save_checkpoint(
                        f"rwtb_epoch_{epoch + 1:04d}.pt",
                        extra={
                            'logZ': self.loss_module.logZ.item(),
                            'rwtb_init_meta': self.init_meta,
                        },
                    )

        history_path = self._persist_rank_histories()
        if self.is_main_process:
            self.save_checkpoint(
                'rwtb_final.pt',
                extra={
                    'logZ': self.loss_module.logZ.item(),
                    'rwtb_init_meta': self.init_meta,
                    'rank_history_path': str(history_path),
                },
            )
            self.finish('rwtb_final.pt')
        if self.accelerator is not None:
            self.accelerator.wait_for_everyone()

    def evaluate(
        self,
        n_samples: Optional[int] = None,
        n_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        n_samples = n_samples or self.config.rwtb.n_eval_samples
        n_steps = n_steps or self.config.rwtb.n_ode_steps

        with torch.no_grad():
            x_final = self.sample(n_samples, n_steps=n_steps)
            energies = self.energy_fn(x_final)

        metrics = {
            'E_median': energies.median().item(),
            'E_mean': energies.mean().item(),
            'E_std': energies.std().item(),
            'E_p25': energies.quantile(0.25).item(),
            'E_p75': energies.quantile(0.75).item(),
            'E_p95': energies.quantile(0.95).item(),
            'E_p99': energies.quantile(0.99).item(),
            'E_min': energies.min().item(),
            'E_max': energies.max().item(),
            'E_outliers': (energies > 1e6).sum().item(),
            'logZ': self.loss_module.logZ.item(),
        }

        if self.gt_energies is not None:
            metrics['E_gap'] = metrics['E_median'] - self.gt_energies.mean().item()

        return metrics
