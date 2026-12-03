"""
ODE Integrators
================

ODE integration utilities for flow-based sampling.

Includes:
- Basic ODE integration
- ODE with energy computation
- ODE with divergence (for TB loss)

Usage:
    from msampler.ode import integrate_ode, integrate_ode_with_divergence
    x_final = integrate_ode(model, x_init, n_steps=100)
    x_final, traj, div_sum = integrate_ode_with_divergence(model, x_init, n_steps=50)
"""
import torch
import torch.nn as nn
from typing import Callable, Optional, Tuple


def _clamp_unit_time(t: torch.Tensor, t_eps: float) -> torch.Tensor:
    """
    Clamp time to (0, 1) to avoid endpoint instabilities.

    Many models are trained with t sampled from torch.rand(), which never hits
    exactly 0 or 1. During ODE integration, however, the first step often
    evaluates at t_start=1.0 (or t_start=0.0), which can expose extrapolation or
    numerical edge cases. This helper keeps evaluation strictly inside (0, 1).
    """
    if t_eps is None or t_eps <= 0:
        return t
    return torch.clamp(t, min=float(t_eps), max=float(1.0 - t_eps))


def compute_divergence_hutchinson(
    v_fn: Callable,
    x: torch.Tensor,
    t: torch.Tensor,
    n_samples: int = 1,
    create_graph: bool = True,
    t_eps: float = 1e-5,
) -> torch.Tensor:
    """
    Hutchinson estimator for divergence.

    div(v) = E[eps^T * J_v * eps] where eps ~ Rademacher

    Args:
        v_fn: velocity field function
        x: [B, D] positions
        t: [B] time values
        n_samples: number of Hutchinson samples

    Returns:
        div: [B] divergence estimates
    """
    B, D = x.shape
    device = x.device

    t = _clamp_unit_time(t, t_eps)
    # When create_graph=True, preserve any upstream graph on x so that
    # downstream consumers (e.g. RWTB cnf_log_prob) can backprop through model
    # parameters via the divergence term. When create_graph=False this matches
    # the legacy detach behavior.
    if create_graph:
        x_req = x if x.requires_grad else x.requires_grad_(True)
    else:
        x_req = x.detach().requires_grad_(True)

    v = v_fn(x_req, t)

    div = torch.zeros(B, device=device, dtype=x.dtype)

    for i in range(n_samples):
        eps = torch.randint(0, 2, (B, D), device=device).to(dtype=x.dtype) * 2 - 1
        v_dot_eps = (v * eps).sum()
        retain_graph = True if create_graph else (i < n_samples - 1)
        grad_v_eps = torch.autograd.grad(
            v_dot_eps,
            x_req,
            create_graph=create_graph,
            retain_graph=retain_graph,
        )[0]
        div += (eps * grad_v_eps).sum(dim=-1)

    return div / n_samples


def compute_divergence_exact(
    v_fn: Callable,
    x: torch.Tensor,
    t: torch.Tensor,
    create_graph: bool = True,
    t_eps: float = 1e-5,
) -> torch.Tensor:
    """
    Exact divergence computation (for low-dim systems).

    Args:
        v_fn: velocity field function
        x: [B, D] positions
        t: [B] time values

    Returns:
        div: [B] exact divergence
    """
    B, D = x.shape
    device = x.device

    t = _clamp_unit_time(t, t_eps)
    # See compute_divergence_hutchinson; same gradient-preservation contract.
    if create_graph:
        x_req = x if x.requires_grad else x.requires_grad_(True)
    else:
        x_req = x.detach().requires_grad_(True)

    v = v_fn(x_req, t)

    div = torch.zeros(B, device=device, dtype=x.dtype)

    for i in range(D):
        retain_graph = True if create_graph else (i < D - 1)
        grad_vi = torch.autograd.grad(
            v[:, i].sum(),
            x_req,
            create_graph=create_graph,
            retain_graph=retain_graph,
        )[0]
        div += grad_vi[:, i]

    return div


def integrate_ode(
    model: nn.Module,
    x_init: torch.Tensor,
    n_steps: int = 100,
    t_start: float = 1.0,
    t_end: float = 0.0,
    remove_com_fn: Optional[Callable] = None,
    t_eps: float = 1e-5,
) -> torch.Tensor:
    """
    Integrate ODE from t_start to t_end.

    ODE: dx/dt = v_θ(x, t)

    For flow matching (prior → GT):
        t_start = 1.0 (prior)
        t_end = 0.0 (GT)

    Args:
        model: velocity field v(x, t)
        x_init: [batch, dim] initial positions
        n_steps: number of integration steps
        t_start: starting time
        t_end: ending time
        remove_com_fn: optional function to remove center of mass

    Returns:
        x_final: [batch, dim] final positions
    """
    model.eval()

    x = x_init.clone()
    dt = (t_end - t_start) / n_steps
    device = x.device

    with torch.no_grad():
        for step in range(n_steps):
            t_val = t_start + step * dt
            t = torch.full((len(x),), t_val, device=device)
            t = _clamp_unit_time(t, t_eps)

            v = model(x, t)
            x = x + v * dt

            if remove_com_fn is not None:
                x = remove_com_fn(x)

    return x


def integrate_ode_with_energy(
    model: nn.Module,
    x_init: torch.Tensor,
    energy_fn: Callable,
    n_steps: int = 100,
    t_start: float = 1.0,
    t_end: float = 0.0,
    remove_com_fn: Optional[Callable] = None,
    t_eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Integrate ODE and compute final energies.

    Args:
        model: velocity field v(x, t)
        x_init: [batch, dim] initial positions
        energy_fn: energy function
        n_steps: number of integration steps
        t_start: starting time
        t_end: ending time
        remove_com_fn: optional function to remove center of mass

    Returns:
        x_final: [batch, dim] final positions
        energies: [batch] energies at final positions
    """
    x_final = integrate_ode(
        model,
        x_init,
        n_steps,
        t_start,
        t_end,
        remove_com_fn,
        t_eps=t_eps,
    )
    energies = energy_fn(x_final)
    return x_final, energies


def integrate_ode_trajectory(
    model: nn.Module,
    x_init: torch.Tensor,
    n_steps: int = 100,
    t_start: float = 1.0,
    t_end: float = 0.0,
    save_every: int = 10,
    remove_com_fn: Optional[Callable] = None,
    t_eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Integrate ODE and save trajectory.

    Args:
        model: velocity field v(x, t)
        x_init: [batch, dim] initial positions
        n_steps: number of integration steps
        t_start: starting time
        t_end: ending time
        save_every: save every N steps
        remove_com_fn: optional function to remove center of mass

    Returns:
        trajectory: [batch, n_saved, dim] trajectory
        t_values: [n_saved] time values
    """
    model.eval()

    x = x_init.clone()
    dt = (t_end - t_start) / n_steps
    device = x.device

    trajectory = [x.clone()]
    t_values = [t_start]

    with torch.no_grad():
        for step in range(n_steps):
            t_val = t_start + step * dt
            t = torch.full((len(x),), t_val, device=device)
            t = _clamp_unit_time(t, t_eps)

            v = model(x, t)
            x = x + v * dt

            if remove_com_fn is not None:
                x = remove_com_fn(x)

            if (step + 1) % save_every == 0:
                trajectory.append(x.clone())
                t_values.append(t_val + dt)

    trajectory = torch.stack(trajectory, dim=1)
    t_values = torch.tensor(t_values, device=device)

    return trajectory, t_values


def integrate_ode_with_divergence(
    model: nn.Module,
    x_init: torch.Tensor,
    n_steps: int = 50,
    t_start: float = 1.0,
    t_end: float = 0.0,
    remove_com_fn: Optional[Callable] = None,
    compute_divergence: bool = True,
    divergence_n_samples: int = 1,
    t_eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Integrate ODE with trajectory and divergence computation.

    For TB training:
    - Forward (Student): integrate and compute div_sum_F
    - Backward (Teacher): compute div_sum_B on same trajectory

    Args:
        model: velocity field v(x, t)
        x_init: [batch, dim] initial positions
        n_steps: number of integration steps
        t_start: starting time
        t_end: ending time
        remove_com_fn: optional function to remove center of mass
        compute_divergence: whether to compute divergence

    Returns:
        x_final: [batch, dim] final positions
        trajectory: [batch, K+1, dim] full trajectory
        div_sum: [batch] cumulative divergence (zeros if compute_divergence=False)
    """
    B = len(x_init)
    device = x_init.device

    dt = (t_end - t_start) / n_steps
    x = x_init.clone()

    trajectory = [x.clone()]
    div_sum = torch.zeros(B, device=device)

    for step in range(n_steps):
        t_val = t_start + step * dt
        t = torch.full((B,), t_val, device=device)
        t = _clamp_unit_time(t, t_eps)

        # Compute velocity
        v = model(x, t)

        # Compute divergence if needed
        if compute_divergence:
            div = compute_divergence_hutchinson(
                model,
                x,
                t,
                n_samples=divergence_n_samples,
                create_graph=True,
                t_eps=t_eps,
            )
            div_sum += div * abs(dt)

        # Step
        x = x + v * dt

        # Remove CoM
        if remove_com_fn is not None:
            x = remove_com_fn(x)

        trajectory.append(x.clone())

    trajectory = torch.stack(trajectory, dim=1)

    return x, trajectory, div_sum


def integrate_ode_with_logdet(
    model: nn.Module,
    x_init: torch.Tensor,
    n_steps: int = 50,
    t_start: float = 1.0,
    t_end: float = 0.0,
    remove_com_fn: Optional[Callable] = None,
    create_graph: bool = True,
    divergence_n_samples: int = 1,
    t_eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Integrate ODE with signed CNF log-determinant accumulation.

    For an ODE dx/dt = v(x, t), the change-of-variables logdet between the
    starting and ending positions is the signed time integral of the
    divergence (NOT the absolute-time integral used by the legacy TB
    diagnostic). This is the form required by RWTB:

        log p_target(x_end) = log p_init(x_init) + ∫_{t_start}^{t_end} div(v) dt

    With dt = (t_end - t_start) / n_steps the running update is
    `logdet += div * dt` (sign carried by dt).

    `create_graph=True` lets gradients flow through the divergence into the
    model parameters (used by `RWTBTrainer.cnf_log_prob`); `create_graph=False`
    is appropriate for frozen reference computations like
    `compute_reference_batch`.

    Args:
        model: velocity field v(x, t) (must be a torch.nn.Module).
        x_init: [batch, dim] starting positions.
        n_steps: number of Euler steps.
        t_start, t_end: integration bounds.
        remove_com_fn: optional COM-projection callback applied after each step.
        create_graph: see above.
        divergence_n_samples: number of Hutchinson samples for divergence.
        t_eps: clamp for time so we never evaluate exactly at t in {0, 1}.

    Returns:
        x_end: [batch, dim] positions at t_end.
        logdet: [batch] cumulative signed logdet from t_start to t_end.
    """
    B = len(x_init)
    device = x_init.device

    dt = (t_end - t_start) / n_steps
    x = x_init.clone()
    logdet = torch.zeros(B, device=device)

    for step in range(n_steps):
        t_val = t_start + step * dt
        t = torch.full((B,), t_val, device=device)
        t = _clamp_unit_time(t, t_eps)

        div = compute_divergence_hutchinson(
            model,
            x,
            t,
            n_samples=divergence_n_samples,
            create_graph=create_graph,
            t_eps=t_eps,
        )
        v = model(x, t)

        logdet = logdet + div * dt
        x = x + v * dt

        if remove_com_fn is not None:
            x = remove_com_fn(x)

    return x, logdet


def compute_divergence_on_trajectory(
    model: nn.Module,
    trajectory: torch.Tensor,
    n_steps: int,
    t_start: float = 1.0,
    t_end: float = 0.0,
    *,
    progress: bool = False,
    desc: str = "divergence",
    create_graph: bool = False,
    divergence_n_samples: int = 1,
    t_eps: float = 1e-5,
) -> torch.Tensor:
    """
    Compute divergence sum along a given trajectory.

    Used for computing Teacher divergence on Student trajectory.

    Args:
        model: velocity field v(x, t)
        trajectory: [batch, K+1, dim] trajectory
        n_steps: number of integration steps
        t_start: starting time
        t_end: ending time

    Returns:
        div_sum: [batch] cumulative divergence
    """
    B = trajectory.shape[0]
    device = trajectory.device

    dt = (t_end - t_start) / n_steps
    div_sum = torch.zeros(B, device=device)

    steps = range(n_steps)
    if progress:
        from tqdm import tqdm
        steps = tqdm(steps, desc=desc, leave=True, dynamic_ncols=True)

    for step in steps:
        t_val = t_start + step * dt
        t = torch.full((B,), t_val, device=device)
        t = _clamp_unit_time(t, t_eps)
        x_step = trajectory[:, step].detach()

        div = compute_divergence_hutchinson(
            model,
            x_step,
            t,
            n_samples=divergence_n_samples,
            create_graph=create_graph,
            t_eps=t_eps,
        )
        div_sum += div.detach() * abs(dt)

    return div_sum


def integrate_ode_backward_with_divergence(
    model: nn.Module,
    x_final: torch.Tensor,
    n_steps: int = 50,
    t_start: float = 0.0,
    t_end: float = 1.0,
    remove_com_fn: Optional[Callable] = None,
    t_eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Backward ODE integration from T=0 (GT) to T=1 (Prior) with divergence.

    Used for Off-Policy TB training: evaluate log p_student(x_teacher).

    log p(x_final) = log p_prior(x_prior) - ∫ div(v) dt

    Note: This integrates "forward in time" (0→1), which is "backward" in the
    flow matching convention (GT→Prior).

    Args:
        model: velocity field v(x, t)
        x_final: [batch, dim] samples at T=0 (GT distribution)
        n_steps: number of integration steps
        t_start: starting time (0.0 for GT)
        t_end: ending time (1.0 for Prior)
        remove_com_fn: optional function to remove center of mass

    Returns:
        x_prior: [batch, dim] reconstructed prior samples at T=1
        div_sum: [batch] cumulative divergence (for log probability)
    """
    B = len(x_final)
    device = x_final.device

    dt = (t_end - t_start) / n_steps
    x = x_final.clone()

    div_sum = torch.zeros(B, device=device)

    for step in range(n_steps):
        t_val = t_start + step * dt
        t = torch.full((B,), t_val, device=device)
        t = _clamp_unit_time(t, t_eps)

        # Compute velocity
        v = model(x, t)

        # Compute divergence
        div = compute_divergence_hutchinson(model, x, t, n_samples=1, t_eps=t_eps)
        div_sum += div * abs(dt)

        # Step forward in time (backward in flow direction)
        x = x + v * dt

        # Remove CoM
        if remove_com_fn is not None:
            x = remove_com_fn(x)

    return x, div_sum
