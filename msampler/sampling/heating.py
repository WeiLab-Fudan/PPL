"""
Heating Trajectory Generation
==============================

Generate heating trajectories from T=1 (GT) to T=20 (Prior).
Uses lag sampling to prevent trajectory explosion.

Usage:
    from msampler.sampling import generate_heating_trajectories
    trajectories, energies, temps = generate_heating_trajectories(samples_T1, energy_fn)
"""
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import Callable, Optional, Tuple


def remove_com(x: torch.Tensor, n_particles: int, spatial_dim: int) -> torch.Tensor:
    """Remove center of mass."""
    batch_shape = x.shape[:-1]
    x = x.reshape(*batch_shape, n_particles, spatial_dim)
    x = x - x.mean(dim=-2, keepdim=True)
    return x.reshape(*batch_shape, n_particles * spatial_dim)


def langevin_step(
    x: torch.Tensor,
    energy_fn: Callable,
    dt: float,
    T: float,
    max_grad: float = 100.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Single Langevin dynamics step with gradient clipping.

    Args:
        x: [batch, dim] positions
        energy_fn: energy function
        dt: time step
        T: temperature
        max_grad: gradient clipping threshold

    Returns:
        x_new: updated positions
        E: current energies
    """
    x = x.detach().requires_grad_(True)
    E = energy_fn(x)
    grad_E = torch.autograd.grad(E.sum(), x)[0].detach()

    # Gradient clipping
    grad_norm = grad_E.norm(dim=-1, keepdim=True)
    grad_E = grad_E * torch.clamp(max_grad / (grad_norm + 1e-8), max=1.0)

    # Langevin update
    noise = torch.randn_like(x)
    noise_scale = np.sqrt(2 * T * dt)
    x_new = x.detach() - grad_E * dt + noise_scale * noise

    return x_new, E.detach()


def langevin_dynamics(
    energy_fn: Callable,
    n_samples: int,
    dim: int,
    n_steps: int = 1000,
    dt: float = 0.01,
    temperature: float = 20.0,
    n_particles: int = 4,
    spatial_dim: int = 2,
    max_grad: float = 100.0,
    device: str = 'cuda',
    verbose: bool = True,
) -> torch.Tensor:
    """
    Run Langevin dynamics at fixed temperature from random initialization.

    Used for generating high-temperature prior samples (e.g., T=20 for DW4).

    Args:
        energy_fn: Energy function E(x) -> [batch]
        n_samples: Number of samples to generate
        dim: Dimension of each sample (n_particles * spatial_dim)
        n_steps: Number of Langevin steps
        dt: Time step
        temperature: Fixed temperature
        n_particles: Number of particles (for COM removal)
        spatial_dim: Spatial dimension per particle
        max_grad: Gradient clipping threshold
        device: 'cpu' or 'cuda'
        verbose: Print progress

    Returns:
        samples: [n_samples, dim] equilibrated samples
    """
    if verbose:
        print("=" * 60)
        print("Langevin Dynamics (Fixed Temperature)")
        print("=" * 60)
        print(f"T: {temperature}, n_samples: {n_samples}, n_steps: {n_steps}")
        print(f"dt: {dt}, max_grad: {max_grad}")

    # Initialize from scaled Gaussian
    x = torch.randn(n_samples, dim, device=device) * np.sqrt(temperature)
    x = remove_com(x, n_particles, spatial_dim)

    # Burn-in with Langevin dynamics
    pbar = tqdm(range(n_steps), disable=not verbose, desc=f"Langevin (T={temperature})")
    for step in pbar:
        x, E = langevin_step(x, energy_fn, dt, temperature, max_grad)
        x = remove_com(x, n_particles, spatial_dim)

        if step % 100 == 0 and verbose:
            E_mean = E.mean().item()
            pbar.set_postfix({'E': f'{E_mean:.1f}'})

    # Final energy
    with torch.no_grad():
        E_final = energy_fn(x).cpu()

    if verbose:
        print(f"\nResults:")
        print(f"  Samples: {x.shape}")
        print(f"  Final E: {E_final.mean():.2f} ± {E_final.std():.2f}")

    return x.cpu()


def generate_heating_trajectories(
    samples_T1: torch.Tensor,
    energy_fn: Callable,
    n_particles: int = 4,
    spatial_dim: int = 2,
    T_start: float = 1.0,
    T_end: float = 20.0,
    dt_sim: float = 0.001,
    lag: int = 50,
    n_effective_steps: int = 100,
    max_grad: float = 100.0,
    save_path: Optional[Path] = None,
    device: str = 'cuda',
    verbose: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate heating trajectories using lag sampling.

    Uses small dt_sim internally for stability, saves every `lag` steps.
    Effective dt = dt_sim * lag

    Args:
        samples_T1: [n_samples, dim] T=1 samples
        energy_fn: energy function
        n_particles: number of particles
        spatial_dim: spatial dimension per particle
        T_start: starting temperature
        T_end: ending temperature
        dt_sim: simulation time step (small for stability)
        lag: save every lag steps
        n_effective_steps: number of saved trajectory points - 1
        max_grad: gradient clipping threshold
        save_path: optional path to save results
        device: 'cpu' or 'cuda'
        verbose: print progress

    Returns:
        trajectories: [n_samples, n_effective_steps+1, dim]
        energies: [n_samples, n_effective_steps+1]
        temperatures: [n_effective_steps+1]
    """
    n_samples, dim = samples_T1.shape
    dt_eff = dt_sim * lag
    total_sim_steps = n_effective_steps * lag

    if verbose:
        print("=" * 60)
        print("Heating Trajectories (Lag Sampling)")
        print("=" * 60)
        print(f"T: {T_start} → {T_end}")
        print(f"dt_sim: {dt_sim}, lag: {lag}, dt_eff: {dt_eff}")
        print(f"n_effective_steps: {n_effective_steps}")
        print(f"n_samples: {n_samples}")

    # Temperature schedule
    temperatures = torch.linspace(T_start, T_end, n_effective_steps + 1, device=device)

    # Storage
    trajectories = torch.zeros(n_samples, n_effective_steps + 1, dim, device=device)
    energies = torch.zeros(n_samples, n_effective_steps + 1, device=device)

    # Initialize
    x = samples_T1.clone().to(device)
    x = remove_com(x, n_particles, spatial_dim)

    trajectories[:, 0] = x
    energies[:, 0] = energy_fn(x)

    # Main loop
    effective_step = 0
    sim_step_in_lag = 0

    pbar = tqdm(range(total_sim_steps), disable=not verbose, desc="Heating")
    for sim_step in pbar:
        T_current = temperatures[effective_step].item()

        x, E = langevin_step(x, energy_fn, dt_sim, T_current, max_grad)
        x = remove_com(x, n_particles, spatial_dim)

        sim_step_in_lag += 1

        if sim_step_in_lag >= lag:
            effective_step += 1
            sim_step_in_lag = 0

            if effective_step <= n_effective_steps:
                trajectories[:, effective_step] = x
                energies[:, effective_step] = energy_fn(x)

        if sim_step % 1000 == 0:
            E_mean = energies[:, max(0, effective_step-1)].mean().item()
            pbar.set_postfix({'step': effective_step, 'T': f'{T_current:.1f}', 'E': f'{E_mean:.1f}'})

    if verbose:
        print(f"\nResults:")
        print(f"  Trajectories: {trajectories.shape}")
        print(f"  E at T=1: {energies[:, 0].mean():.2f} ± {energies[:, 0].std():.2f}")
        print(f"  E at T={T_end}: {energies[:, -1].mean():.2f} ± {energies[:, -1].std():.2f}")

    # Save
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'trajectories': trajectories.cpu(),
            'energies': energies.cpu(),
            'temperatures': temperatures.cpu(),
            'config': {
                'dt_sim': dt_sim,
                'lag': lag,
                'dt_eff': dt_eff,
                'T_start': T_start,
                'T_end': T_end,
            }
        }, save_path)
        if verbose:
            print(f"  Saved: {save_path}")

    return trajectories, energies, temperatures
