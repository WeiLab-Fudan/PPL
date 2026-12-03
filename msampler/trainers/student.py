"""
TB Student Trainer
===================

Trajectory Balance fine-tuning for student model.

Training: Standard on-policy TB with variance loss.

Usage:
    trainer = StudentTrainer(config, student, teacher, energy_fn, device)
    trainer.train()
"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Callable, Optional, Dict, Any
from accelerate import Accelerator

from .base import BaseTrainer
from ..ode.integrators import (
    integrate_ode_with_divergence,
    compute_divergence_on_trajectory,
    integrate_ode,
    integrate_ode_trajectory,
)
from ..geometry import EuclideanGeometry


class TBLoss(nn.Module):
    """
    Standard Trajectory Balance Loss.

    Loss = Var(log_ratio)
    log_ratio = logZ - div_sum_F + div_sum_B + E(x_final)

    Where:
    - div_sum_F: Forward (Student) divergence integral
    - div_sum_B: Backward (Teacher) divergence integral
    - E(x_final): Energy at final point
    - logZ: Learnable log partition function
    """

    def __init__(self, init_logZ: float = 0.0):
        super().__init__()
        self.logZ = nn.Parameter(torch.tensor(init_logZ))

    def forward(
        self,
        div_sum_F: torch.Tensor,
        div_sum_B: torch.Tensor,
        E_final: torch.Tensor,
    ) -> dict:
        """
        Compute standard TB loss.

        Args:
            div_sum_F: [B] Student divergence integral
            div_sum_B: [B] Teacher divergence integral
            E_final: [B] Energy at final point

        Returns:
            dict with loss and metrics
        """
        log_ratio = self.logZ - div_sum_F + div_sum_B + E_final

        # Standard variance loss
        loss = log_ratio.var()

        return {
            'loss': loss,
            'logZ': self.logZ.item(),
            'log_ratio_mean': log_ratio.mean().item(),
            'log_ratio_std': log_ratio.std().item(),
            'div_F_mean': div_sum_F.mean().item(),
            'div_B_mean': div_sum_B.mean().item(),
            'E_mean': E_final.mean().item(),
        }


class StudentTrainer(BaseTrainer):
    """
    Standard TB Student Trainer.

    Uses on-policy training with variance loss, matching original DW4 implementation.
    Supports both offline (fixed prior samples) and online (sample from N(0,I)) modes.
    """

    def __init__(
        self,
        config: Any,
        student: nn.Module,
        teacher: nn.Module,
        energy_fn: Callable,
        prior_samples: torch.Tensor,
        off_policy_samples: Optional[torch.Tensor] = None,
        off_policy_ratio: float = 0.0,
        device: str = 'cuda',
        accelerator: Optional[Accelerator] = None,
        gt_energies: Optional[torch.Tensor] = None,
        init_logZ: Optional[float] = None,
        remove_com_fn: Optional[Callable] = None,
        normalizer: Optional[Any] = None,
        online: bool = False,
        system_type: str = 'cartesian',  # 'cartesian' or 'ic'
        n_particles: Optional[int] = None,  # For random rotation (Cartesian only)
        spatial_dim: Optional[int] = None,  # 2 or 3 for Cartesian systems
        **kwargs,
    ):
        """
        Args:
            config: TrainConfig
            student: Student VelocityNet (trainable)
            teacher: Teacher VelocityNet (frozen)
            energy_fn: energy function
            prior_samples: [N, dim] prior samples for TB
            off_policy_samples: optional [N, dim] x0 samples for off-policy TB
            off_policy_ratio: fraction of off-policy loss in mixed TB objective
            device: 'cuda' or 'cpu'
            gt_energies: [N] ground truth energies
            init_logZ: initial log partition function (auto-estimated if None)
            remove_com_fn: function to remove center of mass
            normalizer: optional normalizer for denormalization
            online: if True, use online sampling with replacement
            system_type: 'cartesian' (e.g., DW4) or 'ic' (e.g., ADP)
            n_particles: number of particles (for Cartesian random rotation)
            spatial_dim: 2 or 3 (for Cartesian random rotation)
            **kwargs: additional arguments
        """
        # Store remove_com_fn early for use in _estimate_logZ
        self._remove_com_fn = remove_com_fn

        # Store system info for random rotation (Cartesian only)
        self.system_type = system_type
        self.n_particles = n_particles
        self.spatial_dim = spatial_dim

        # Online sampling setup
        self.online = online
        self.normalizer = normalizer
        if online and normalizer is None:
            raise ValueError("normalizer required for online sampling mode")

        # Freeze teacher
        for param in teacher.parameters():
            param.requires_grad = False
        teacher.eval()

        # TB temperature alignment - must be set before _estimate_logZ
        self.T_target = config.system.T_target

        # Setup TBLoss with initial logZ
        if init_logZ is None:
            init_logZ = self._estimate_logZ(
                student, teacher, prior_samples, energy_fn,
                config.student.n_ode_steps, config.system.n_particles,
                config.system.spatial_dim, device,
            )

        self.tb_loss = TBLoss(init_logZ=init_logZ).to(device)

        # Setup optimizer with separate LR for logZ
        optimizer = torch.optim.AdamW([
            {'params': student.parameters(), 'lr': config.student.lr},
            {'params': [self.tb_loss.logZ], 'lr': config.student.lr_logZ},
        ], weight_decay=1e-5)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.student.n_epochs,
            eta_min=config.student.lr * 0.1,
        )

        super().__init__(
            model=student,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            stage='student',
            device=device,
            run_dir=kwargs.pop('run_dir', None),
            use_swanlab=config.use_swanlab,
            project_name=config.project_name,
            run_name=config.run_name or f"{config.system.name}_student",
            **kwargs,
        )

        self.teacher = teacher
        self.energy_fn = energy_fn
        self.prior_samples = prior_samples.to(device)
        self.off_policy_samples = off_policy_samples.to(device) if off_policy_samples is not None else None
        self.off_policy_ratio = float(off_policy_ratio)
        self.gt_energies = gt_energies.to(device) if gt_energies is not None else None
        self.geometry = EuclideanGeometry()

        # Store accelerator for FP16 mixed precision training
        self.accelerator = accelerator

        # Prepare model and optimizer with accelerator (handles FP16 autocast)
        if self.accelerator is not None:
            self.model, self.optimizer = self.accelerator.prepare(
                self.model, self.optimizer
            )
            print(f"FP16 mixed precision: {self.accelerator.mixed_precision}")

        self.n_samples = len(prior_samples)
        self.off_policy_n_samples = len(self.off_policy_samples) if self.off_policy_samples is not None else 0
        self.n_particles = config.system.n_particles
        self.spatial_dim = config.system.spatial_dim

        if not (0.0 <= self.off_policy_ratio <= 1.0):
            raise ValueError(f"off_policy_ratio must be in [0,1], got {self.off_policy_ratio}")
        if self.off_policy_ratio > 0.0 and self.off_policy_samples is None:
            raise ValueError("off_policy_ratio > 0 requires off_policy_samples")

        # Print energy scaling info if non-trivial
        if self.T_target != 1.0:
            print(f"TB energy scaling: E_kT = E / T_target = E / {self.T_target}")

        # COM removal: use provided function or fall back to default
        if self._remove_com_fn is None:
            # Legacy auto-detection: IC space doesn't need COM removal
            geometry_type = config.system.geometry
            if geometry_type == 'internal':
                self._remove_com_fn = lambda x: x  # Identity
            else:
                self._remove_com_fn = lambda x: self.geometry.remove_com(
                    x, self.n_particles, self.spatial_dim
                )

        print(f"TB Loss initialized with logZ = {init_logZ:.2f}")
        if self.online:
            print("  Online sampling: enabled (fresh N(0,I) samples each batch)")
        if self.off_policy_ratio > 0.0:
            print(f"  Off-policy TB: enabled (ratio={self.off_policy_ratio:.2f}, x0={self.off_policy_n_samples})")

    def sample_prior(self, batch_size: int) -> torch.Tensor:
        """
        Sample from prior distribution.

        If online=True: sample with replacement from prior_samples (allows larger effective pool)
        If online=False: sample without replacement from prior_samples

        For Cartesian systems in online mode, applies random rotation for infinite data augmentation.

        Args:
            batch_size: number of samples

        Returns:
            x_prior: [batch_size, dim] prior samples
        """
        if self.online:
            # Online: sample with replacement (can reuse samples, larger effective dataset)
            idx = torch.randint(0, self.n_samples, (batch_size,), device=self.device)
            prior_batch = self.prior_samples[idx]

            # CRITICAL: Apply random rotation for Cartesian systems only
            # Prevents memorization by creating infinite variations through rotation symmetry
            if self.system_type == 'cartesian' and self.n_particles is not None:
                from ..geometry.euclidean import random_rotation_se2, random_rotation_se3

                if self.spatial_dim == 2:
                    # 2D systems (e.g., DW4)
                    prior_batch = random_rotation_se2(prior_batch, n_particles=self.n_particles)
                elif self.spatial_dim == 3:
                    # 3D systems
                    prior_batch = random_rotation_se3(prior_batch, n_particles=self.n_particles)
                # else: no rotation for other dimensions

            return prior_batch
        else:
            # Offline: sample without replacement
            idx = torch.randperm(self.n_samples, device=self.device)[:batch_size]
            return self.prior_samples[idx]

    def sample_off_policy(self, batch_size: int) -> torch.Tensor:
        """
        Sample x0 batches for off-policy TB.

        Args:
            batch_size: number of samples

        Returns:
            x0_batch: [batch_size, dim] samples from target data
        """
        if self.off_policy_samples is None:
            raise RuntimeError("off_policy_samples not set")
        idx = torch.randint(0, self.off_policy_n_samples, (batch_size,), device=self.device)
        return self.off_policy_samples[idx]

    @staticmethod
    def split_batch_sizes(batch_size: int, off_ratio: float) -> tuple:
        """
        Split a batch into on-policy and off-policy sizes.

        Ensures both branches get at least one sample when possible.
        """
        if off_ratio <= 0.0:
            return batch_size, 0
        if off_ratio >= 1.0:
            return 0, batch_size
        if batch_size < 2:
            return (0, batch_size) if off_ratio >= 0.5 else (batch_size, 0)

        off_size = int(round(batch_size * off_ratio))
        off_size = max(1, min(batch_size - 1, off_size))
        on_size = batch_size - off_size
        return on_size, off_size

    @staticmethod
    def tb_debug_stats(
        E_final: torch.Tensor,
        E_kT: torch.Tensor,
        div_sum_F: torch.Tensor,
        div_sum_B: torch.Tensor,
        prefix: str = "",
    ) -> dict:
        """Compute TB variance decomposition stats."""
        div_F_centered = div_sum_F - div_sum_F.mean()
        div_B_centered = div_sum_B - div_sum_B.mean()
        e_kT_centered = E_kT - E_kT.mean()

        div_F_std = div_sum_F.std().item()
        div_B_std = div_sum_B.std().item()
        e_kT_std = E_kT.std().item()

        cov_EB = (e_kT_centered * div_B_centered).mean().item()
        cov_EF = (e_kT_centered * div_F_centered).mean().item()
        cov_FB = (div_F_centered * div_B_centered).mean().item()

        corr_EB = cov_EB / ((e_kT_std * div_B_std) + 1e-8)
        corr_EF = cov_EF / ((e_kT_std * div_F_std) + 1e-8)
        corr_FB = cov_FB / ((div_F_std * div_B_std) + 1e-8)

        var_E = e_kT_std ** 2
        var_F = div_F_std ** 2
        var_B = div_B_std ** 2
        var_sum = var_E + var_F + var_B + 2 * (cov_EB - cov_EF - cov_FB)

        return {
            f'{prefix}E_raw_mean': E_final.mean().item(),
            f'{prefix}E_raw_std': E_final.std().item(),
            f'{prefix}E_kT_mean': E_kT.mean().item(),
            f'{prefix}E_kT_std': e_kT_std,
            f'{prefix}div_F_std': div_F_std,
            f'{prefix}div_B_std': div_B_std,
            f'{prefix}cov_EkT_divB': cov_EB,
            f'{prefix}cov_EkT_divF': cov_EF,
            f'{prefix}cov_divF_divB': cov_FB,
            f'{prefix}corr_EkT_divB': corr_EB,
            f'{prefix}corr_EkT_divF': corr_EF,
            f'{prefix}corr_divF_divB': corr_FB,
            f'{prefix}var_EkT': var_E,
            f'{prefix}var_divF': var_F,
            f'{prefix}var_divB': var_B,
            f'{prefix}var_log_ratio_est': var_sum,
        }

    def _estimate_logZ(
        self,
        student: nn.Module,
        teacher: nn.Module,
        prior_samples: torch.Tensor,
        energy_fn: Callable,
        n_steps: int,
        n_particles: int,
        spatial_dim: int,
        device: str,
        n_samples: int = 128,
    ) -> float:
        """Estimate initial logZ from a few samples."""
        print("Estimating initial logZ...")
        student.eval()
        teacher.eval()

        idx = torch.randperm(len(prior_samples))[:n_samples]
        x_prior = prior_samples[idx].to(device)

        # Use provided remove_com_fn or create a default one
        if self._remove_com_fn is not None:
            remove_com = self._remove_com_fn
        else:
            def remove_com(x):
                batch_shape = x.shape[:-1]
                x = x.reshape(*batch_shape, n_particles, spatial_dim)
                x = x - x.mean(dim=-2, keepdim=True)
                return x.reshape(*batch_shape, n_particles * spatial_dim)

        # Generate trajectory without divergence first
        with torch.no_grad():
            x_final, traj, _ = integrate_ode_with_divergence(
                student, x_prior, n_steps,
                t_start=1.0, t_end=0.0,
                remove_com_fn=remove_com,
                compute_divergence=False,
            )

        # Compute divergences - explicitly enable grad to ensure gradient tracking
        with torch.enable_grad():
            div_sum_F = compute_divergence_on_trajectory(
                student, traj, n_steps, t_start=1.0, t_end=0.0,
            )
            div_sum_B = compute_divergence_on_trajectory(
                teacher, traj, n_steps, t_start=1.0, t_end=0.0,
            )

        E_final = energy_fn(x_final)

        # Scale energy by 1/T_target for proper Boltzmann matching
        E_kT = E_final / self.T_target

        # logZ ≈ mean(div_sum_F - div_sum_B - E_kT)
        log_ratio = -div_sum_F + div_sum_B + E_kT
        logZ = -log_ratio.mean().item()

        return logZ

    def remove_com(self, x: torch.Tensor) -> torch.Tensor:
        """Remove center of mass using system-provided function."""
        return self._remove_com_fn(x)

    def train(self, n_epochs: Optional[int] = None, eval_every: Optional[int] = None):
        """
        Run standard on-policy TB training.

        Args:
            n_epochs: override config n_epochs
            eval_every: override config eval_every
        """
        n_epochs = n_epochs or self.config.student.n_epochs
        eval_every = eval_every or self.config.student.eval_every
        batch_size = self.config.student.batch_size
        n_steps = self.config.student.n_ode_steps
        save_every = getattr(self.config.student, 'save_every', None)
        debug_tb_terms = getattr(self.config.student, 'debug_tb_terms', False)
        grad_accum_steps = getattr(self.config.student, 'grad_accum_steps', 1)

        print("=" * 60)
        print("TB Student Training")
        print("=" * 60)
        print(f"Epochs: {n_epochs}, Batch: {batch_size}")
        if grad_accum_steps > 1:
            print(f"Gradient accumulation: {grad_accum_steps} steps (effective batch = {batch_size * grad_accum_steps})")
        print(f"ODE steps: {n_steps}")
        print(f"Prior samples: {self.n_samples}" + (" (online)" if self.online else " (offline)"))
        print("=" * 60)

        best_E_mean = float('inf')

        # Zero gradients before starting (for gradient accumulation)
        self.optimizer.zero_grad()

        for epoch in range(n_epochs):
            self.epoch = epoch
            self.model.train()

            on_bs, off_bs = self.split_batch_sizes(batch_size, self.off_policy_ratio)
            loss_dict_on = None
            loss_dict_off = None

            if on_bs > 0:
                # Sample batch from prior (online or offline)
                x_prior = self.sample_prior(on_bs)

                # Student forward integration (t: 1→0)
                x_final, traj, div_sum_F = integrate_ode_with_divergence(
                    self.model, x_prior, n_steps,
                    t_start=1.0, t_end=0.0,
                    remove_com_fn=self.remove_com,
                    compute_divergence=True,
                )

                # Teacher divergence on student trajectory (SAME time direction as student)
                # Both models evaluated at the same (x_t, t) points along the trajectory
                div_sum_B = compute_divergence_on_trajectory(
                    self.teacher, traj, n_steps, t_start=1.0, t_end=0.0,
                )

                # Energy at final point (NOT detached - gradients flow through energy to student)
                E_final = self.energy_fn(x_final)

                # Scale energy by 1/T_target for proper Boltzmann matching
                # E_kT = E / T_target (dimensionless energy in kT units)
                E_kT = E_final / self.T_target

                # TB Loss (standard variance)
                loss_dict_on = self.tb_loss(div_sum_F, div_sum_B, E_kT)
                if debug_tb_terms:
                    loss_dict_on.update(
                        self.tb_debug_stats(E_final, E_kT, div_sum_F, div_sum_B)
                    )
                    loss_dict_on['var_log_ratio'] = loss_dict_on['log_ratio_std'] ** 2

            if off_bs > 0:
                # Off-policy: use x0 samples and teacher trajectory (t: 0→1)
                x0_batch = self.sample_off_policy(off_bs)
                traj_off, _ = integrate_ode_trajectory(
                    self.teacher, x0_batch, n_steps,
                    t_start=0.0, t_end=1.0,
                    save_every=1,
                    remove_com_fn=self.remove_com,
                )

                div_sum_B_off = compute_divergence_on_trajectory(
                    self.teacher, traj_off, n_steps,
                    t_start=0.0, t_end=1.0,
                    create_graph=False,
                )
                div_sum_F_off = compute_divergence_on_trajectory(
                    self.model, traj_off, n_steps,
                    t_start=0.0, t_end=1.0,
                    create_graph=True,
                )

                E0 = self.energy_fn(x0_batch)
                E_kT_off = E0 / self.T_target
                loss_dict_off = self.tb_loss(div_sum_F_off, div_sum_B_off, E_kT_off)
                if debug_tb_terms:
                    loss_dict_off.update(
                        self.tb_debug_stats(E0, E_kT_off, div_sum_F_off, div_sum_B_off)
                    )
                    loss_dict_off['var_log_ratio'] = loss_dict_off['log_ratio_std'] ** 2

            loss = torch.tensor(0.0, device=self.device)
            if loss_dict_on is not None and loss_dict_off is not None:
                loss = (1.0 - self.off_policy_ratio) * loss_dict_on['loss'] + (
                    self.off_policy_ratio * loss_dict_off['loss']
                )
            elif loss_dict_on is not None:
                loss = loss_dict_on['loss']
            elif loss_dict_off is not None:
                loss = loss_dict_off['loss']
            else:
                raise RuntimeError("No TB loss computed (empty batch split)")

            primary = loss_dict_on if loss_dict_on is not None else loss_dict_off
            loss_dict = dict(primary)
            loss_dict['loss'] = loss
            if loss_dict_on is not None:
                loss_dict['loss_on'] = loss_dict_on['loss'].item()
            if loss_dict_off is not None:
                loss_dict['loss_off'] = loss_dict_off['loss'].item()
                loss_dict['off_policy_ratio'] = self.off_policy_ratio
                for key, value in loss_dict_off.items():
                    if key == 'loss':
                        continue
                    loss_dict[f'off_{key}'] = value

            # Backward with gradient accumulation
            # Scale loss by 1/grad_accum_steps for proper averaging
            scaled_loss = loss / grad_accum_steps

            # Use accelerator.backward() for FP16 gradient scaling
            if self.accelerator is not None:
                self.accelerator.backward(scaled_loss)
            else:
                scaled_loss.backward()

            # Only step optimizer every grad_accum_steps epochs
            if (epoch + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()

            # Scheduler steps every epoch (regardless of grad accumulation)
            # This keeps LR decay aligned with epoch count, not optimizer steps
            self.scheduler.step()

            self.history.append(loss_dict)

            # Log
            if self.logger:
                log_dict = {
                    'loss': loss.item(),
                    'logZ': loss_dict['logZ'],
                    'log_ratio_mean': loss_dict['log_ratio_mean'],
                    'log_ratio_std': loss_dict['log_ratio_std'],
                    'div_F_mean': loss_dict['div_F_mean'],
                    'div_B_mean': loss_dict['div_B_mean'],
                    'E_kT_mean': loss_dict['E_mean'],
                    'lr': self.optimizer.param_groups[0]['lr'],
                }
                if 'loss_on' in loss_dict:
                    log_dict['loss_on'] = loss_dict['loss_on']
                if 'loss_off' in loss_dict:
                    log_dict['loss_off'] = loss_dict['loss_off']
                    log_dict['off_policy_ratio'] = self.off_policy_ratio
                    if 'off_log_ratio_mean' in loss_dict:
                        log_dict['off_log_ratio_mean'] = loss_dict['off_log_ratio_mean']
                    if 'off_log_ratio_std' in loss_dict:
                        log_dict['off_log_ratio_std'] = loss_dict['off_log_ratio_std']
                    if 'off_E_mean' in loss_dict:
                        log_dict['off_E_kT_mean'] = loss_dict['off_E_mean']
                if debug_tb_terms:
                    log_dict.update({
                        'E_raw_mean': loss_dict['E_raw_mean'],
                        'E_raw_std': loss_dict['E_raw_std'],
                        'E_kT_std': loss_dict['E_kT_std'],
                        'div_F_std': loss_dict['div_F_std'],
                        'div_B_std': loss_dict['div_B_std'],
                        'cov_EkT_divB': loss_dict['cov_EkT_divB'],
                        'cov_EkT_divF': loss_dict['cov_EkT_divF'],
                        'cov_divF_divB': loss_dict['cov_divF_divB'],
                        'corr_EkT_divB': loss_dict['corr_EkT_divB'],
                        'corr_EkT_divF': loss_dict['corr_EkT_divF'],
                        'corr_divF_divB': loss_dict['corr_divF_divB'],
                        'var_EkT': loss_dict['var_EkT'],
                        'var_divF': loss_dict['var_divF'],
                        'var_divB': loss_dict['var_divB'],
                        'var_log_ratio_est': loss_dict['var_log_ratio_est'],
                        'var_log_ratio': loss_dict['var_log_ratio'],
                    })
                    off_keys = {k: v for k, v in loss_dict.items() if k.startswith('off_')}
                    log_dict.update(off_keys)
                self.log(log_dict, step=epoch)

            if debug_tb_terms:
                print(
                    f"Epoch {epoch+1:4d}: loss={loss.item():.4f}, "
                    f"logZ={loss_dict['logZ']:.2f}, "
                    f"E_raw={loss_dict['E_raw_mean']:.2f}, "
                    f"E_kT={loss_dict['E_kT_mean']:.2f}, "
                    f"div_F={loss_dict['div_F_mean']:.2f}, "
                    f"div_B={loss_dict['div_B_mean']:.2f}, "
                    f"std(div_F)={loss_dict['div_F_std']:.2f}, "
                    f"std(div_B)={loss_dict['div_B_std']:.2f}, "
                    f"std(E_kT)={loss_dict['E_kT_std']:.2f}, "
                    f"corr(E_kT,div_B)={loss_dict['corr_EkT_divB']:.2f}, "
                    f"corr(E_kT,div_F)={loss_dict['corr_EkT_divF']:.2f}, "
                    f"corr(div_F,div_B)={loss_dict['corr_divF_divB']:.2f}, "
                    f"var(log_ratio)={loss_dict['var_log_ratio']:.2f}, "
                    f"var_est={loss_dict['var_log_ratio_est']:.2f}, "
                    f"log_ratio_mean={loss_dict['log_ratio_mean']:.2f}, "
                    f"log_ratio_std={loss_dict['log_ratio_std']:.2f}"
                )
                if 'loss_off' in loss_dict:
                    print(
                        f"  Off-policy: loss={loss_dict['loss_off']:.4f}, "
                        f"E_kT={loss_dict['off_E_mean']:.2f}, "
                        f"log_ratio_mean={loss_dict['off_log_ratio_mean']:.2f}, "
                        f"log_ratio_std={loss_dict['off_log_ratio_std']:.2f}"
                    )
            elif (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:4d}: loss={loss.item():.4f}, "
                      f"logZ={loss_dict['logZ']:.2f}, "
                      f"E={loss_dict['E_mean']:.2f}, "
                      f"div_F={loss_dict['div_F_mean']:.2f}, div_B={loss_dict['div_B_mean']:.2f}")
                if 'loss_off' in loss_dict:
                    print(
                        f"  Off-policy: loss={loss_dict['loss_off']:.4f}, "
                        f"E_kT={loss_dict['off_E_mean']:.2f}"
                    )

            # Evaluation
            if (epoch + 1) % eval_every == 0:
                metrics = self.evaluate()
                E_mean = metrics['E_mean']
                E_std = metrics['E_std']
                print(f"  [Eval] E = {E_mean:.2f} ± {E_std:.2f}")

                if self.logger:
                    self.log(metrics, step=epoch)

                if E_mean < best_E_mean:
                    best_E_mean = E_mean
                    self.best_metric = E_mean
                    self.save_checkpoint(
                        'student_best.pt',
                        extra={
                            'best_E_mean': best_E_mean,
                            'logZ': self.tb_loss.logZ.item(),
                        },
                    )

            if save_every is not None and save_every > 0 and (epoch + 1) % save_every == 0:
                self.save_checkpoint(
                    f"student_epoch_{epoch + 1:04d}.pt",
                    extra={'logZ': self.tb_loss.logZ.item()},
                )

        # Final save
        self.save_checkpoint(
            'student_final.pt',
            extra={'logZ': self.tb_loss.logZ.item()},
        )

        print("\n" + "=" * 60)
        print("Training Complete")
        print("=" * 60)
        print(f"Best E: {best_E_mean:.2f}")
        print(f"Learned logZ: {self.tb_loss.logZ.item():.2f}")

        self.finish()

    def evaluate(
        self,
        n_samples: Optional[int] = None,
        n_steps: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Evaluate by generating samples via ODE integration.

        Args:
            n_samples: number of samples to generate
            n_steps: number of ODE steps

        Returns:
            metrics: dict with E_mean, E_std, etc.
        """
        n_samples = n_samples or self.config.student.n_eval_samples
        n_steps = n_steps or self.config.student.n_ode_steps

        self.model.eval()

        # Sample from prior using sample_prior() for consistency with training
        # This ensures rotation is applied for Cartesian systems in online mode
        x_init = self.sample_prior(n_samples)

        # ODE integration (no divergence needed for eval)
        with torch.no_grad():
            x_final = integrate_ode(
                self.model,
                x_init,
                n_steps=n_steps,
                t_start=1.0,
                t_end=0.0,
                remove_com_fn=self.remove_com,
            )

        energies = self.energy_fn(x_final)

        # Robust statistics (median is primary metric)
        E_median = energies.median().item()
        E_mean = energies.mean().item()
        E_std = energies.std().item()
        E_p25 = energies.quantile(0.25).item()
        E_p75 = energies.quantile(0.75).item()
        E_p95 = energies.quantile(0.95).item()
        E_p99 = energies.quantile(0.99).item()

        # Outlier detection
        n_outliers = (energies > 1e6).sum().item()

        metrics = {
            'E_median': E_median,
            'E_mean': E_mean,
            'E_std': E_std,
            'E_p25': E_p25,
            'E_p75': E_p75,
            'E_p95': E_p95,
            'E_p99': E_p99,
            'E_min': energies.min().item(),
            'E_max': energies.max().item(),
            'E_outliers': n_outliers,
            'logZ': self.tb_loss.logZ.item(),
        }

        if self.gt_energies is not None:
            gt_E_mean = self.gt_energies.mean().item()
            metrics['E_gap'] = E_median - gt_E_mean  # Use median for gap

        return metrics
