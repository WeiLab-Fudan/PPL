"""
Import Blocking Utilities
=========================

This project uses `bgflow` for internal coordinate transforms and (optionally) differentiable
OpenMM energies. Importing `bgflow` can transitively import optional heavyweight dependencies
such as `openmmtools`, `pymbar`, and `jax`, which can significantly slow startup and in some
environments appear to "hang" before training begins.

We do not rely on those optional stacks in msampler's ADP pipeline, so we provide an opt-out
mechanism that blocks importing them at runtime.

Enable by default via `MSAMPLER_BLOCK_OPTIONAL_DEPS=1` (default), disable by setting it to `0`.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import sys
from dataclasses import dataclass
from typing import Iterable, Tuple


@dataclass(frozen=True)
class _BlockSpec:
    prefixes: Tuple[str, ...]
    message: str


class _Blocker(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, spec: _BlockSpec):
        self._spec = spec

    def find_spec(self, fullname: str, path=None, target=None):  # noqa: ANN001
        for prefix in self._spec.prefixes:
            if fullname == prefix or fullname.startswith(prefix + "."):
                return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):  # noqa: ANN001
        raise ImportError(self._spec.message)

    def exec_module(self, module):  # noqa: ANN001
        raise ImportError(self._spec.message)


def block_optional_deps(
    prefixes: Iterable[str],
    *,
    env_var: str = "MSAMPLER_BLOCK_OPTIONAL_DEPS",
    default: str = "1",
    reason: str,
) -> None:
    """
    Block imports for a set of module prefixes via `sys.meta_path`.

    This is intentionally global and should be called before importing heavy dependencies.
    """
    enabled = os.environ.get(env_var, default)
    if enabled not in ("1", "true", "True", "YES", "yes"):
        return

    prefixes_tuple = tuple(prefixes)
    marker = f"_msampler_blocker::{','.join(prefixes_tuple)}"
    if any(getattr(finder, "__msampler_marker__", None) == marker for finder in sys.meta_path):
        return

    message = f"Blocked optional dependency import ({prefixes_tuple}). Reason: {reason}"
    blocker = _Blocker(_BlockSpec(prefixes=prefixes_tuple, message=message))
    setattr(blocker, "__msampler_marker__", marker)
    sys.meta_path.insert(0, blocker)

