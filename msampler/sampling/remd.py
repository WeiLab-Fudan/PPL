"""
REMD Sampling
==============

Pure PyTorch implementation of Replica Exchange Molecular Dynamics.
GPU-optimized with batched Langevin dynamics.

Usage:
    from msampler.sampling import run_remd
    samples, energies = run_remd(energy_fn, config)
"""
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import Callable, Optional, Tuple, List


def batched_langevin_step(
    x: torch.Tensor,
    energy_fn: Callable,
    dt: float,
    kT: torch.Tensor,
    gamma: float = 1.0,
    grad_clip: float = float('inf'),
) -> torch.Tensor:
    """
    Batched Langevin dynamics step for all replicas.

    dx = -∇E * dt / γ + √(2kT*dt/γ) * η

    Args:
        x: [n_replicas, dim] positions
        energy_fn: energy function
        dt: time step
        kT: [n_replicas] temperatures
        gamma: friction coefficient
        grad_clip: maximum gradient norm per replica (default: inf = no clipping)

    Returns:
        x_new: [n_replicas, dim] updated positions
    """
    x = x.detach().requires_grad_(True)
    E = energy_fn(x)
    E.sum().backward()

    with torch.no_grad():
        # Gradient clipping per replica (critical for LJ potential stability)
        grad = x.grad
        grad_norm = grad.norm(dim=-1, keepdim=True)
        grad = grad * torch.clamp(grad_clip / (grad_norm + 1e-8), max=1.0)

        noise_scale = torch.sqrt(2 * kT * dt / gamma).unsqueeze(1)
        noise = torch.randn_like(x) * noise_scale
        x_new = x - grad * dt / gamma + noise

    return x_new


def run_remd(
    energy_fn: Callable,
    dim: int,
    n_replicas: int = 8,
    temperatures: Optional[List[float]] = None,
    T_range: Optional[Tuple[float, float]] = None,
    n_iterations: int = 1000,
    n_steps_per_iter: int = 100,
    dt: float = 0.01,
    gamma: float = 1.0,
    grad_clip: float = float('inf'),
    burn_in_fraction: float = 0.5,
    init_samples: Optional[torch.Tensor] = None,
    save_path: Optional[Path] = None,
    device: str = 'cuda',
    verbose: bool = True,
    collect_prior: bool = True,
    prior_collect_every: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run REMD using pure PyTorch (GPU-optimized).

    Args:
        energy_fn: Energy function [batch, dim] -> [batch]
        dim: System dimension
        n_replicas: Number of temperature replicas
        temperatures: List of kT values, or None for auto
        T_range: (T_min, T_max) for generating geometric temperature ladder
        n_iterations: Number of REMD iterations
        n_steps_per_iter: Langevin steps per iteration
        dt: Langevin time step
        gamma: Friction coefficient
        grad_clip: Maximum gradient norm per replica (default: inf = no clipping)
        burn_in_fraction: Fraction of iterations to discard
        init_samples: Optional [n_replicas, dim] initial positions
        save_path: Optional path to save results
        device: 'cpu' or 'cuda'
        verbose: Print progress
        collect_prior: If True, also collect samples from highest temperature (for TB online)
        prior_collect_every: Collect prior sample every N iterations (to get more samples)

    Returns:
        samples: [n_samples, dim] samples at lowest temperature
        energies: [n_samples] corresponding energies
    """
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
        if verbose:
            print("CUDA not available, using CPU")

    if verbose:
        print("=" * 60)
        print("REMD Sampling")
        print("=" * 60)
        print(f"Device: {device}")
        print(f"Dim: {dim}")

    # Temperature ladder
    if temperatures is not None:
        # Use provided temperatures
        pass
    elif T_range is not None:
        # Generate geometric ladder from T_range
        T_min, T_max = T_range
        temperatures = [T_min * (T_max / T_min) ** (i / (n_replicas - 1)) for i in range(n_replicas)]
    else:
        # Default: geometric ladder from 1.0 to 3.0
        temperatures = [1.0 * 1.1**i for i in range(n_replicas)]
        temperatures = [t for t in temperatures if t <= 3.0]
        n_replicas = len(temperatures)

    kT_tensor = torch.tensor(temperatures, device=device, dtype=torch.float32)

    if verbose:
        print(f"Temperature ladder ({n_replicas} replicas):")
        print(f"  kT = {[f'{t:.2f}' for t in temperatures]}")

    # Initialize replicas
    if init_samples is not None:
        # Use provided initial samples
        if init_samples.shape[0] >= n_replicas:
            x = init_samples[:n_replicas].to(device)
        else:
            # Repeat samples if not enough
            repeats = (n_replicas + init_samples.shape[0] - 1) // init_samples.shape[0]
            x = init_samples.repeat(repeats, 1)[:n_replicas].to(device)
        if verbose:
            print(f"Using provided initial samples")
    else:
        # Random initialization with relaxation
        x = torch.randn(n_replicas, dim, device=device) * 0.5

        # Quick relaxation
        x.requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=0.01)
        for _ in range(300):
            optimizer.zero_grad()
            E = energy_fn(x).sum()
            E.backward()
            optimizer.step()
        x = x.detach()

    if verbose:
        init_E = energy_fn(x)
        print(f"Initial energies: {init_E.cpu().numpy().round(2)}")
        print(f"Running: {n_iterations} iterations, {n_steps_per_iter} steps/iter")

    # Storage
    samples_at_T1 = []
    energies_at_T1 = []
    samples_at_Tmax = []  # Prior samples for TB online
    energies_at_Tmax = []
    n_exchange_attempts = 0
    n_exchange_accepted = 0
    burn_in = int(n_iterations * burn_in_fraction)

    # Main REMD loop
    pbar = tqdm(range(n_iterations), desc="REMD", disable=not verbose)
    for iteration in pbar:
        # Langevin dynamics
        for _ in range(n_steps_per_iter):
            x = batched_langevin_step(x, energy_fn, dt, kT_tensor, gamma, grad_clip)

        # Replica exchange (odd-even strategy for detailed balance)
        with torch.no_grad():
            E_batch = energy_fn(x)

            # Odd-even exchange: each replica participates in at most one exchange per iteration
            if iteration % 2 == 0:
                # Even iterations: try (0,1), (2,3), (4,5), ...
                pairs = range(0, n_replicas - 1, 2)
            else:
                # Odd iterations: try (1,2), (3,4), (5,6), ...
                pairs = range(1, n_replicas - 1, 2)

            for i in pairs:
                E_i, E_j = E_batch[i].item(), E_batch[i+1].item()
                beta_i, beta_j = 1.0 / temperatures[i], 1.0 / temperatures[i+1]
                delta = (beta_i - beta_j) * (E_i - E_j)

                n_exchange_attempts += 1
                if delta > 0 or np.random.random() < np.exp(delta):
                    x[i], x[i+1] = x[i+1].clone(), x[i].clone()
                    E_batch[i], E_batch[i+1] = E_batch[i+1].clone(), E_batch[i].clone()
                    n_exchange_accepted += 1

        # Collect sample from T=1 replica (target) - after burn-in
        if iteration >= burn_in:
            samples_at_T1.append(x[0].clone().cpu())
            energies_at_T1.append(E_batch[0].item())

        # Collect sample from T=max replica (prior) - start earlier (T_max equilibrates faster)
        # Collect from burn_in/2 onwards to get more prior samples
        prior_burn_in = burn_in // 2
        if collect_prior and iteration >= prior_burn_in and iteration % prior_collect_every == 0:
            samples_at_Tmax.append(x[-1].clone().cpu())
            energies_at_Tmax.append(E_batch[-1].item())

        if iteration % 100 == 0:
            pbar.set_postfix({'E': f'{E_batch[0].item():.1f}'})

    # Convert to tensors
    samples = torch.stack(samples_at_T1)
    energies = torch.tensor(energies_at_T1)

    # Prior samples (for TB online)
    if collect_prior and len(samples_at_Tmax) > 0:
        samples_prior = torch.stack(samples_at_Tmax)
        energies_prior = torch.tensor(energies_at_Tmax)
    else:
        samples_prior = None
        energies_prior = None

    exchange_rate = n_exchange_accepted / n_exchange_attempts if n_exchange_attempts > 0 else 0

    if verbose:
        print(f"\nResults:")
        print(f"  Target samples (T={temperatures[0]:.1f}): {len(samples)}")
        print(f"  Target E_mean: {energies.mean():.4f} ± {energies.std():.4f}")
        if samples_prior is not None:
            print(f"  Prior samples (T={temperatures[-1]:.1f}): {len(samples_prior)}")
            print(f"  Prior E_mean: {energies_prior.mean():.4f} ± {energies_prior.std():.4f}")
        print(f"  Exchange rate: {exchange_rate*100:.1f}%")

    # Save
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_data = {
            'samples': samples,
            'energies': energies,
            'temperatures': temperatures,
            'n_iterations': n_iterations,
            'exchange_rate': exchange_rate,
        }
        if samples_prior is not None:
            save_data['samples_prior'] = samples_prior
            save_data['energies_prior'] = energies_prior
        torch.save(save_data, save_path)
        if verbose:
            print(f"  Saved: {save_path}")

    if collect_prior and samples_prior is not None:
        return samples, energies, samples_prior, energies_prior
    else:
        return samples, energies
