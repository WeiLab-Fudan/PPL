"""Lightweight reduced-energy unit conversions shared by training and tests."""

from __future__ import annotations

import math
from typing import Any, Mapping


def reduced_energy_denominator(config: Any, temperature: float) -> float:
    """Return the divisor converting a raw energy to reduced units at ``T``."""

    units = config.rwtb.energy_units
    if units == "auto":
        if config.system.name == "adp":
            units = "reduced_at_target"
        else:
            units = "raw_over_temperature"

    if units == "already_reduced":
        return 1.0

    if units == "reduced_at_target":
        target_temperature = float(config.system.T_target)
        physical_temperature = float(temperature)
        if target_temperature <= 0.0 or physical_temperature <= 0.0:
            raise ValueError("Reduced-energy temperatures must be positive")
        return physical_temperature / target_temperature

    if units == "raw_over_temperature":
        return float(temperature)

    if units == "kj_per_mol":
        kB_kJmolK = 8.314462618e-3
        return kB_kJmolK * float(temperature)

    raise ValueError(f"Unknown RWTB energy_units: {units}")


def resolve_prior_temperature(config: Any, data: Any) -> float:
    """Resolve cache temperature fields, failing closed for molecular ADP."""

    configured = float(config.system.T_prior)
    if not isinstance(data, Mapping):
        return configured

    declared = data.get("T_prior")
    ladder = data.get("temperatures")

    if str(config.system.name).lower() == "adp":
        # ADP caches can contain both an independent high-temperature prior
        # and a target REMD ladder.  The ladder therefore does *not* identify
        # the prior temperature.  Require the explicit field so that a target
        # ladder ending below 600 K cannot silently redefine the frozen prior.
        if declared is None:
            raise ValueError(
                "ADP cache must explicitly declare T_prior; target REMD "
                "temperatures are not prior-temperature evidence"
            )
        observed = float(declared)
        if (
            not math.isfinite(observed)
            or not math.isclose(
                observed,
                configured,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ):
            raise ValueError(
                f"ADP cache T_prior={observed} K disagrees with the "
                f"frozen {configured} K prior"
            )
        return configured

    ladder_prior = None
    if ladder is not None:
        if not isinstance(ladder, (list, tuple)) or not ladder:
            raise ValueError("Cached temperatures must be a nonempty sequence")
        ladder_prior = float(ladder[-1])

    if ladder_prior is not None:
        return ladder_prior
    if declared is not None:
        return float(declared)
    return configured
