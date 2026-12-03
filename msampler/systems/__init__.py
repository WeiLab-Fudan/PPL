"""
System Abstraction Layer
=========================

Provides unified interface for released molecular systems.

Systems:
- DW4System: 4-particle Double-Well in 2D Cartesian space (d=8)
- ADPSystem: Alanine Dipeptide in Internal Coordinates (d=60 / 79)

Usage:
    from msampler.systems import get_system

    system = get_system(config.system)
    result = system.run_sampling(device='cuda')
"""
from .base import BaseSystem, SamplingResult
from .cartesian import CartesianSystem
from .internal_coords import ICSystem
from .dw4 import DW4System
from .adp import ADPSystem

COMING_SOON_SYSTEMS = {'lj13', 'lj55', 'chignolin'}

# System registry
_SYSTEMS = {
    'dw4': DW4System,
    'adp': ADPSystem,
}


def get_system(config: 'SystemConfig') -> BaseSystem:
    """
    Factory function to get system handler.

    Args:
        config: SystemConfig with name field

    Returns:
        System handler instance
    """
    system_name = str(config.name).lower()
    if system_name in COMING_SOON_SYSTEMS:
        raise NotImplementedError(
            f"Code release for '{system_name}' is coming soon. "
            "Currently released benchmarks: dw4, adp."
        )
    if system_name not in _SYSTEMS:
        available = ', '.join(_SYSTEMS.keys())
        raise ValueError(f"Unknown system: {system_name}. Available: {available}")

    return _SYSTEMS[system_name](config)


__all__ = [
    'BaseSystem',
    'SamplingResult',
    'CartesianSystem',
    'ICSystem',
    'DW4System',
    'ADPSystem',
    'get_system',
]
