"""
Encoded IC Geometry
===================

Geometry utilities for 79D sin/cos encoded internal coordinates used by ADP.

This provides a geodesic interpolation on S¹ for each torsion embedding
u=[sin(theta), cos(theta)] while keeping bonds/angles in Euclidean space.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .base import Geometry


class EncodedICGeometry(Geometry):
    """
    Geometry for 79D encoded internal coordinates (bonds/angles + sin/cos torsions).

    Layout (matching `TorsionEncoder`):
    - bonds: [0:21]
    - angles: [21:41]
    - torsion_sin: [41:60]
    - torsion_cos: [60:79]

    Notes
    -----
    For torsions we interpolate along the unit circle (geodesic) instead of
    linear interpolation in R², and we return a *time-dependent* target
    velocity v(t)=d/dt x_t in the sin/cos embedding.
    """

    def __init__(self, n_bonds: int = 21, n_angles: int = 20, n_torsions: int = 19, eps: float = 1e-8):
        self.n_bonds = int(n_bonds)
        self.n_angles = int(n_angles)
        self.n_torsions = int(n_torsions)
        self.eps = float(eps)

        self._ba_end = self.n_bonds + self.n_angles  # 41
        self._sin_start = self._ba_end
        self._sin_end = self._sin_start + self.n_torsions  # 60
        self._cos_start = self._sin_end
        self._cos_end = self._cos_start + self.n_torsions  # 79

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.dim() != 2 or x.shape[-1] != self._cos_end:
            raise ValueError(f"Expected [B,{self._cos_end}] encoded IC, got {tuple(x.shape)}")
        x_ba = x[:, :self._ba_end]
        sin_t = x[:, self._sin_start:self._sin_end]
        cos_t = x[:, self._cos_start:self._cos_end]
        return x_ba, sin_t, cos_t

    def interpolate_and_target_velocity(self, x0: Tensor, x1: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """
        Compute (x_t, v_target(t)) for encoded IC.

        Bonds/angles:
            x_t = (1-t) x0 + t x1
            v   = x1 - x0

        Torsions (sin/cos embedding):
            theta(t) = theta0 + t * delta,  delta = shortest signed angle in (-pi, pi]
            u(t)     = [sin(theta(t)), cos(theta(t))]
            du/dt    = delta * [cos(theta(t)), -sin(theta(t))]
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        t = t.to(x0.device)

        x0_ba, sin0, cos0 = self._split(x0)
        x1_ba, sin1, cos1 = self._split(x1)

        # Bonds/angles: Euclidean interpolation + constant velocity.
        x_t_ba = (1.0 - t) * x0_ba + t * x1_ba
        v_ba = x1_ba - x0_ba

        # Torsions: project endpoints to the unit circle (robustness).
        n0 = torch.sqrt(sin0 * sin0 + cos0 * cos0).clamp_min(self.eps)
        n1 = torch.sqrt(sin1 * sin1 + cos1 * cos1).clamp_min(self.eps)
        sin0_u, cos0_u = sin0 / n0, cos0 / n0
        sin1_u, cos1_u = sin1 / n1, cos1 / n1

        # Shortest signed delta angle between endpoints.
        dot = sin0_u * sin1_u + cos0_u * cos1_u
        det = cos0_u * sin1_u - sin0_u * cos1_u
        delta = torch.atan2(det, dot)  # [B, K] in [-pi, pi]

        alpha = delta * t  # [B, K]
        cos_a = torch.cos(alpha)
        sin_a = torch.sin(alpha)

        # Rotate u0 by alpha in theta-space, keeping (sin, cos) ordering.
        sin_t = sin0_u * cos_a + cos0_u * sin_a
        cos_t = cos0_u * cos_a - sin0_u * sin_a

        # Ensure unit norm.
        nt = torch.sqrt(sin_t * sin_t + cos_t * cos_t).clamp_min(self.eps)
        sin_t = sin_t / nt
        cos_t = cos_t / nt

        # Time-dependent target velocity in embedding: du/dt = delta * d u / d theta.
        v_sin = delta * cos_t
        v_cos = -delta * sin_t

        x_t = torch.cat([x_t_ba, sin_t, cos_t], dim=-1)
        v_t = torch.cat([v_ba, v_sin, v_cos], dim=-1)
        return x_t, v_t

    def interpolate(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        x_t, _ = self.interpolate_and_target_velocity(x0, x1, t)
        return x_t

    def target_velocity(self, x0: Tensor, x1: Tensor) -> Tensor:
        # For compatibility with the Geometry interface, return the Euclidean difference.
        # Teacher training should use `interpolate_and_target_velocity(...)` instead.
        return x1 - x0

    def step(self, x: Tensor, v: Tensor, dt: float) -> Tensor:
        return x + v * float(dt)

