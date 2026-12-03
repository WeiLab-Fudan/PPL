"""
msampler.core - Core algorithms (system-agnostic)
=================================================

This module contains pure algorithmic functions that are independent of any
specific physical system (DW4, ADP, etc.).

Modules:
- divergence: Hutchinson/exact divergence estimators
- tb: Trajectory Balance loss and rollout functions
- fm_euclidean: Flow Matching for Euclidean spaces
- fm_product_manifold: Flow Matching for product manifolds (R^n × S^1 × ...)
"""

from .divergence import (
    divergence_hutchinson,
    divergence_exact,
    divergence_along_trajectory,
)
from .tb import (
    tb_rollout,
    tb_log_ratio,
    tb_loss,
)

__all__ = [
    # Divergence
    "divergence_hutchinson",
    "divergence_exact",
    "divergence_along_trajectory",
    # TB
    "tb_rollout",
    "tb_log_ratio",
    "tb_loss",
]
