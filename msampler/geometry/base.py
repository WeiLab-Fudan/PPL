"""
Geometry Base Class
====================

Abstract base class for handling different geometries:
- Euclidean: Standard Cartesian coordinates (DW4, LJ)
- Torus: Periodic angle coordinates (ADP)

Key operations:
- interpolate: Compute x_t between x_0 and x_1
- target_velocity: Compute target velocity for flow matching
- step: Take an ODE step
"""
from abc import ABC, abstractmethod
import torch
from torch import Tensor


class Geometry(ABC):
    """
    Abstract base class for geometric operations.

    Provides interface for:
    - Interpolation between samples (for flow matching)
    - Target velocity computation
    - ODE stepping
    """

    @abstractmethod
    def interpolate(self, x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
        """
        Interpolate between x0 and x1 at time t.

        For Euclidean: x_t = (1 - t) * x_0 + t * x_1
        For Torus: geodesic interpolation using logmap/expmap

        Args:
            x0: [batch, dim] starting point (t=0)
            x1: [batch, dim] ending point (t=1)
            t: [batch] or [batch, 1] time in [0, 1]

        Returns:
            x_t: [batch, dim] interpolated point
        """
        pass

    @abstractmethod
    def target_velocity(self, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Compute target velocity for flow matching.

        For Euclidean: v = x_1 - x_0
        For Torus: v = logmap(x_0, x_1)

        This is the constant velocity field that moves x_0 to x_1 in unit time.

        Args:
            x0: [batch, dim] starting point
            x1: [batch, dim] ending point

        Returns:
            v: [batch, dim] target velocity
        """
        pass

    @abstractmethod
    def step(self, x: Tensor, v: Tensor, dt: float) -> Tensor:
        """
        Take an ODE step: x_new = x + v * dt (or geodesic equivalent).

        For Euclidean: x_new = x + v * dt
        For Torus: x_new = expmap(x, v * dt)

        Args:
            x: [batch, dim] current position
            v: [batch, dim] velocity
            dt: time step

        Returns:
            x_new: [batch, dim] new position
        """
        pass

    def distance(self, x0: Tensor, x1: Tensor) -> Tensor:
        """
        Compute distance between points.

        Default: Euclidean L2 distance.
        Override for geodesic distance on manifolds.

        Args:
            x0: [batch, dim] first points
            x1: [batch, dim] second points

        Returns:
            d: [batch] distances
        """
        return torch.norm(x1 - x0, dim=-1)
