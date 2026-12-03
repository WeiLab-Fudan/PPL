"""
OT-FM Teacher Trainer
======================

Optimal Transport Flow Matching training for teacher model.

Training:
    1. Load (x_0, x_1) pairs (GT, Prior)
    2. Linear interpolation: x_t = (1-t)*x_0 + t*x_1
    3. Fit v_θ(x_t, t) ≈ x_1 - x_0
    4. Inference: ODE from x_1 (Prior) to x_0 (GT)

Usage:
    trainer = TeacherTrainer(config, model, energy_fn, device)
    trainer.train(n_epochs=2000)
"""
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Callable, Optional, Dict, Any

from .base import BaseTrainer, EMA
from ..ode.integrators import integrate_ode_with_energy
from ..ode.pairing import compute_batch_ot_pairing, augment_se2_paired, augment_se3_paired
from ..geometry import EuclideanGeometry


class TeacherTrainer(BaseTrainer):
    """
    OT-FM Teacher Trainer.

    Trains velocity field using flow matching with OT pairing.
    """

    def __init__(
        self,
        config: Any,
        model: nn.Module,
        energy_fn: Callable,
        x_0: torch.Tensor,
        x_1: torch.Tensor,
        device: str = 'cuda',
        gt_energies: Optional[torch.Tensor] = None,
        remove_com_fn: Optional[Callable] = None,
        post_step_fn: Optional[Callable] = None,
        compute_xyz_fn: Optional[Callable] = None,
        ot_indices: Optional[torch.Tensor] = None,
        ddp_model: Optional[nn.Module] = None,
        rank: int = 0,
        world_size: int = 1,
        **kwargs,
    ):
        """
        Args:
            config: TrainConfig
            model: VelocityNet (unwrapped for state_dict)
            energy_fn: energy function
            x_0: [N, dim] GT samples (T=1)
            x_1: [N, dim] Prior samples (T=20)
            device: training device
            gt_energies: optional GT energies for evaluation
            remove_com_fn: optional function to remove center of mass (from system abstraction)
            compute_xyz_fn: optional function to convert normalized samples to XYZ for clash detection
            ot_indices: optional precomputed OT pairing indices [N]
            ddp_model: optional DDP-wrapped model for distributed training
            rank: process rank for DDP (0 = main process)
            world_size: total number of processes for DDP
            **kwargs: passed to BaseTrainer
        """
        # DDP settings
        self.ddp_model = ddp_model
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = (rank == 0)
        # Setup optimizer and scheduler
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.teacher.lr,
            weight_decay=config.teacher.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.teacher.n_epochs,
            eta_min=config.teacher.lr * 0.01,
        )

        super().__init__(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            stage='teacher',
            device=device,
            run_dir=kwargs.pop('run_dir', None),
            use_swanlab=config.use_swanlab,
            project_name=config.project_name,
            run_name=config.run_name or f"{config.system.name}_teacher",
            **kwargs,
        )

        self.energy_fn = energy_fn
        self.x_0 = x_0.to(device)
        self.x_1 = x_1.to(device)
        self.gt_energies = gt_energies.to(device) if gt_energies is not None else None
        self._post_step_fn = post_step_fn
        self._compute_xyz_fn = compute_xyz_fn  # For clash detection

        # Precomputed OT indices (if provided, skip runtime OT computation)
        self.ot_indices = ot_indices.to(device) if ot_indices is not None else None
        if self.ot_indices is not None:
            # Pre-apply OT pairing to x_1
            self.x_1_paired = self.x_1[self.ot_indices]
            print(f"[OT] Using precomputed OT pairing ({len(self.ot_indices)} pairs)")
        else:
            self.x_1_paired = None

        # Geometry for interpolation (always Euclidean)
        self.geometry = EuclideanGeometry()

        # COM removal: use provided function or auto-detect
        if remove_com_fn is not None:
            self._remove_com_fn = remove_com_fn
        else:
            # Legacy auto-detection: IC space doesn't need COM removal
            geometry_type = config.system.geometry
            if geometry_type == 'internal':
                self._remove_com_fn = lambda x: x  # Identity
            else:
                n_particles = config.system.n_particles
                spatial_dim = config.system.spatial_dim
                self._remove_com_fn = lambda x: self.geometry.remove_com(x, n_particles, spatial_dim)

        self.n_samples = len(x_0)
        self.n_particles = config.system.n_particles
        self.spatial_dim = config.system.spatial_dim

        # EMA setup
        self.use_ema = config.teacher.use_ema
        self.ema = None
        if self.use_ema:
            self.ema = EMA(
                model,
                decay=config.teacher.ema_decay,
                use_warmup=config.teacher.ema_warmup,
                warmup_steps=config.teacher.ema_warmup_steps,
            )
            warmup_str = f", warmup={config.teacher.ema_warmup_steps}" if config.teacher.ema_warmup else ""
            print(f"EMA enabled with decay={config.teacher.ema_decay}{warmup_str}")

    def remove_com(self, x: torch.Tensor) -> torch.Tensor:
        """Post-step projection hook (COM removal for Cartesian; domain projection for IC)."""
        x = self._remove_com_fn(x)
        if self._post_step_fn is not None:
            x = self._post_step_fn(x)
        return x

    def save_checkpoint(
        self,
        filename: str = 'checkpoint.pt',
        extra: Optional[Dict] = None,
    ) -> Path:
        """
        Save checkpoint with EMA weights.

        When EMA is enabled, saves EMA weights as model_state_dict so that
        student training and evaluation load the smoothed weights directly.

        Args:
            filename: checkpoint filename
            extra: extra data to save

        Returns:
            Path to saved checkpoint
        """
        if extra is None:
            extra = {}

        # Save EMA weights as model_state_dict for downstream use
        if self.ema is not None:
            extra['ema_state_dict'] = self.ema.state_dict()
            extra['use_ema'] = True
            # Store original model weights separately
            extra['original_model_state_dict'] = self.model.state_dict()
            # Temporarily set model weights to EMA for base save_checkpoint
            self.ema.apply_shadow()

        try:
            path = super().save_checkpoint(filename, extra)
        finally:
            # Restore original weights
            if self.ema is not None:
                self.ema.restore()

        return path

    def train(self, n_epochs: Optional[int] = None, eval_every: Optional[int] = None, batch_size: Optional[int] = None):
        """
        Run OT-FM training.

        Args:
            n_epochs: override config n_epochs
            eval_every: override config eval_every
            batch_size: override config batch_size (useful for DDP per-GPU batch)
        """
        n_epochs = n_epochs or self.config.teacher.n_epochs
        eval_every = eval_every or self.config.teacher.eval_every
        batch_size = batch_size or self.config.teacher.batch_size
        use_ot = self.config.teacher.use_ot
        use_augment = self.config.teacher.use_augmentation
        p_augment = self.config.teacher.augment_prob

        # Use DDP model for training if available
        train_model = self.ddp_model if self.ddp_model is not None else self.model

        if self.is_main_process:
            print("=" * 60)
            print("OT-FM Teacher Training")
            print("=" * 60)
            print(f"Epochs: {n_epochs}, Batch: {batch_size}")
            if self.world_size > 1:
                print(f"DDP: {self.world_size} GPUs, global batch = {batch_size * self.world_size}")
            ot_mode = "precomputed" if self.x_1_paired is not None else ("mini-batch" if use_ot else "none")
            print(f"OT Pairing: {ot_mode}, Augmentation: {use_augment}")
            print(f"Samples: {self.n_samples}")
            print("=" * 60)

        steps_per_epoch = max(1, self.n_samples // batch_size)
        best_metric = float('inf')
        best_metric_name = 'energy_w2' if self.gt_energies is not None else 'E_median'

        for epoch in range(n_epochs):
            self.epoch = epoch
            train_model.train()
            epoch_losses = []

            for _ in range(steps_per_epoch):
                # Sample batch
                idx = torch.randperm(self.n_samples, device=self.device)[:batch_size]

                if self.x_1_paired is not None:
                    # Use precomputed OT pairing (fast: same index for paired data)
                    x_0_batch = self.x_0[idx].detach()
                    x_1_batch = self.x_1_paired[idx].detach()
                elif use_ot:
                    # Legacy: Mini-batch OT pairing (slow, avoid this path)
                    x_0_batch = self.x_0[idx].detach()
                    idx_1 = torch.randperm(self.n_samples, device=self.device)[:batch_size]
                    x_1_pool = self.x_1[idx_1].detach()
                    ot_idx = compute_batch_ot_pairing(x_0_batch, x_1_pool)
                    x_1_batch = x_1_pool[ot_idx]
                else:
                    # Natural pairing
                    x_0_batch = self.x_0[idx].detach()
                    x_1_batch = self.x_1[idx].detach()

                # Augmentation
                if use_augment:
                    if self.spatial_dim == 2:
                        x_0_batch, x_1_batch = augment_se2_paired(
                            x_0_batch, x_1_batch,
                            n_particles=self.n_particles,
                            p=p_augment,
                        )
                    elif self.spatial_dim == 3:
                        x_0_batch, x_1_batch = augment_se3_paired(
                            x_0_batch, x_1_batch,
                            n_particles=self.n_particles,
                            p=p_augment,
                        )

                # Random time (use actual batch size, not config batch_size)
                actual_batch = len(x_0_batch)
                t = torch.rand(actual_batch, device=self.device)

                # Linear interpolation
                x_t = self.geometry.interpolate(x_0_batch, x_1_batch, t)

                # Target velocity
                v_target = self.geometry.target_velocity(x_0_batch, x_1_batch)

                # Forward (use train_model for DDP support)
                v_pred = train_model(x_t, t)

                # Loss
                loss = ((v_pred - v_target) ** 2).mean()

                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), max_norm=1.0)
                self.optimizer.step()

                # EMA update
                if self.ema is not None:
                    self.ema.update()

                epoch_losses.append(loss.item())

            self.scheduler.step()

            avg_loss = np.mean(epoch_losses)
            self.history.append({'loss': avg_loss, 'epoch': epoch})

            # Log and print only on main process
            if self.is_main_process:
                if self.logger:
                    self.log({
                        'loss': avg_loss,
                        'lr': self.optimizer.param_groups[0]['lr'],
                    }, step=epoch)

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1:4d}: loss = {avg_loss:.6f}")

            # Evaluation only on main process
            if (epoch + 1) % eval_every == 0 and self.is_main_process:
                metrics = self.evaluate()
                E_median = metrics['E_median']
                E_p99 = metrics['E_p99']
                n_outliers = int(metrics['E_outliers'])
                n_clash_rejected = int(metrics.get('n_clash_rejected', 0))
                n_valid = int(metrics.get('n_valid', self.config.teacher.n_eval_samples))

                # Main metrics: E_median, E_p99, outliers, clash_rejected
                extra_str = ""
                if 'energy_w2' in metrics:
                    extra_str = f", energy_w2={metrics['energy_w2']:.4f}"
                print(f"  [Eval] E_median={E_median:.2f}, E_p99={E_p99:.2f}, "
                      f"outliers(>1e4)={n_outliers}, clash_rejected={n_clash_rejected}, "
                      f"n_valid={n_valid}{extra_str}")

                # Print min_dist if available
                if 'min_dist_min' in metrics:
                    print(f"         min_dist: min={metrics['min_dist_min']:.3f}nm, "
                          f"median={metrics['min_dist_median']:.3f}nm")

                if self.logger:
                    self.log(metrics, step=epoch)

                # Use energy W2 if available; otherwise fall back to E_median
                selection_metric = metrics.get('energy_w2', E_median)
                if selection_metric < best_metric:
                    best_metric = selection_metric
                    self.best_metric = selection_metric
                    extra = {'best_metric': best_metric, 'best_metric_name': best_metric_name}
                    if 'energy_w2' in metrics:
                        extra['best_energy_w2'] = best_metric
                    else:
                        extra['best_E_median'] = best_metric
                    self.save_checkpoint('teacher_best.pt', extra=extra)

        # Final save only on main process
        if self.is_main_process:
            self.save_checkpoint('teacher_final.pt')

            print("\n" + "=" * 60)
            print("Training Complete")
            print("=" * 60)
            print(f"Best {best_metric_name}: {best_metric:.4f}")

            self.finish()

    def evaluate(
        self,
        n_samples: Optional[int] = None,
        n_steps: Optional[int] = None,
        clash_threshold: float = 0.1,
        max_resample_attempts: int = 3,
    ) -> Dict[str, float]:
        """
        Evaluate by generating samples via ODE integration.

        Uses EMA weights for evaluation if EMA is enabled.
        Supports clash-aware resampling to filter out clashing structures.

        Args:
            n_samples: number of samples to generate
            n_steps: number of ODE steps
            clash_threshold: threshold for clash detection (nm)
            max_resample_attempts: max attempts to resample clashing structures

        Returns:
            metrics: dict with E_median, E_p99, clash stats, etc.
        """
        n_samples = n_samples or self.config.teacher.n_eval_samples
        n_steps = n_steps or self.config.teacher.n_ode_steps

        self.model.eval()

        # Apply EMA weights for evaluation
        if self.ema is not None:
            self.ema.apply_shadow()

        try:
            # Sample from prior
            n_available = min(n_samples, len(self.x_1))
            idx = torch.randperm(len(self.x_1))[:n_available]
            x_init = self.x_1[idx].clone()

            if n_samples > n_available:
                repeat = (n_samples + n_available - 1) // n_available
                x_init = x_init.repeat(repeat, 1)[:n_samples]

            # ODE integration
            x_final, energies = integrate_ode_with_energy(
                self.model,
                x_init,
                self.energy_fn,
                n_steps=n_steps,
                t_start=1.0,
                t_end=0.0,
                remove_com_fn=self.remove_com,
            )

            # Clash-aware filtering (if compute_xyz_fn is provided)
            n_clash_total = 0
            n_outliers_total = 0
            clash_stats = None

            if self._compute_xyz_fn is not None:
                from ..geometry import detect_clashes, clash_statistics, compute_min_nonbonded_distance
                try:
                    xyz = self._compute_xyz_fn(x_final)
                    min_dists, is_clash = detect_clashes(xyz, threshold=clash_threshold)

                    n_clash_total = is_clash.sum().item()
                    n_outliers_total = (energies > 1e4).sum().item()

                    # Resample clashing structures
                    if n_clash_total > 0 and max_resample_attempts > 0:
                        valid_mask = ~is_clash
                        x_valid = x_final[valid_mask]
                        energies_valid = energies[valid_mask]
                        xyz_valid = xyz[valid_mask]
                        min_dists_valid = min_dists[valid_mask]

                        n_need = n_samples - len(x_valid)
                        for attempt in range(max_resample_attempts):
                            if n_need <= 0:
                                break

                            # Sample more
                            extra_idx = torch.randperm(len(self.x_1))[:n_need * 2]
                            x_extra_init = self.x_1[extra_idx].clone()

                            x_extra, e_extra = integrate_ode_with_energy(
                                self.model, x_extra_init, self.energy_fn,
                                n_steps=n_steps, t_start=1.0, t_end=0.0,
                                remove_com_fn=self.remove_com,
                            )

                            xyz_extra = self._compute_xyz_fn(x_extra)
                            min_dists_extra, is_clash_extra = detect_clashes(xyz_extra, threshold=clash_threshold)

                            # Keep non-clashing samples
                            valid_extra = ~is_clash_extra
                            x_valid = torch.cat([x_valid, x_extra[valid_extra]], dim=0)
                            energies_valid = torch.cat([energies_valid, e_extra[valid_extra]], dim=0)
                            xyz_valid = torch.cat([xyz_valid, xyz_extra[valid_extra]], dim=0)
                            min_dists_valid = torch.cat([min_dists_valid, min_dists_extra[valid_extra]], dim=0)

                            n_clash_total += is_clash_extra.sum().item()
                            n_need = n_samples - len(x_valid)

                        # Trim to n_samples
                        if len(x_valid) >= n_samples:
                            x_final = x_valid[:n_samples]
                            energies = energies_valid[:n_samples]
                            xyz = xyz_valid[:n_samples]
                            min_dists = min_dists_valid[:n_samples]
                        else:
                            # Not enough valid samples, use what we have
                            x_final = x_valid
                            energies = energies_valid
                            xyz = xyz_valid
                            min_dists = min_dists_valid

                    # Compute final clash stats on filtered samples
                    clash_stats = {
                        'min_dist_median': min_dists.median().item() if len(min_dists) > 0 else 0,
                        'min_dist_min': min_dists.min().item() if len(min_dists) > 0 else 0,
                        'n_clash_rejected': n_clash_total,
                        'n_valid': len(energies),
                    }

                except Exception as e:
                    pass

            # Compute energy statistics on filtered samples
            E_median = energies.median().item()
            E_mean = energies.mean().item()
            E_std = energies.std().item()
            E_p25 = energies.quantile(0.25).item()
            E_p75 = energies.quantile(0.75).item()
            E_p95 = energies.quantile(0.95).item()
            E_p99 = energies.quantile(0.99).item()

            # Outlier count on filtered samples
            n_outliers = (energies > 1e4).sum().item()

            energy_w2 = None
            if self.gt_energies is not None:
                from ..metrics import compute_energy_w2
                n_compare = min(len(energies), len(self.gt_energies))
                if n_compare > 0:
                    idx_gen = torch.randperm(len(energies), device=energies.device)[:n_compare]
                    idx_gt = torch.randperm(len(self.gt_energies), device=self.gt_energies.device)[:n_compare]
                    energy_w2 = compute_energy_w2(
                        energies[idx_gen].detach().cpu(),
                        self.gt_energies[idx_gt].detach().cpu(),
                    )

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
                'n_clash_rejected': n_clash_total,
            }
            if energy_w2 is not None:
                metrics['energy_w2'] = energy_w2

            if clash_stats:
                metrics['min_dist_median'] = clash_stats['min_dist_median']
                metrics['min_dist_min'] = clash_stats['min_dist_min']
                metrics['n_valid'] = clash_stats['n_valid']

            if self.gt_energies is not None:
                gt_E_mean = self.gt_energies.mean().item()
                metrics['E_gap'] = E_median - gt_E_mean

        finally:
            if self.ema is not None:
                self.ema.restore()

        return metrics
