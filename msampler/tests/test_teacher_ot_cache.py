from types import SimpleNamespace

import pytest
import torch

from msampler.utils import (
    REMDCache,
    deterministic_subset_indices,
    teacher_ot_cache_metadata,
)


def test_teacher_subset_is_process_rng_independent():
    torch.manual_seed(1)
    first = deterministic_subset_indices(100, 20, seed=42, stream=0)
    torch.rand(1_000)
    torch.manual_seed(999)
    second = deterministic_subset_indices(100, 20, seed=42, stream=0)
    prior = deterministic_subset_indices(100, 20, seed=42, stream=1)
    assert torch.equal(first, second)
    assert not torch.equal(first, prior)


def test_ot_metadata_covers_data_seed_and_normalizer():
    x_0 = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    x_1 = x_0.flip(0)
    normalizer = SimpleNamespace(mean=torch.zeros(4), std=torch.ones(4))
    baseline = teacher_ot_cache_metadata(
        x_0, x_1, seed=42, normalizer=normalizer
    )
    assert baseline["cache_key"] == teacher_ot_cache_metadata(
        x_0.clone(), x_1.clone(), seed=42, normalizer=normalizer
    )["cache_key"]

    x_1_mutated = x_1.clone()
    x_1_mutated[2, 1] += 1
    assert baseline["cache_key"] != teacher_ot_cache_metadata(
        x_0, x_1_mutated, seed=42, normalizer=normalizer
    )["cache_key"]
    assert baseline["cache_key"] != teacher_ot_cache_metadata(
        x_0, x_1, seed=43, normalizer=normalizer
    )["cache_key"]


def test_ot_cache_rejects_different_frozen_subset(tmp_path):
    x_0 = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    x_1 = x_0.flip(0)
    metadata = teacher_ot_cache_metadata(x_0, x_1, seed=42)
    cache = REMDCache(tmp_path)
    indices = torch.arange(6).flip(0)
    cache.save_ot_indices(indices, metadata["cache_key"], metadata=metadata)

    assert cache.has_ot_indices(metadata["cache_key"], metadata=metadata)
    assert torch.equal(cache.load_ot_indices(metadata), indices)

    changed = teacher_ot_cache_metadata(x_0, x_1 + 1, seed=42)
    assert not cache.has_ot_indices(changed["cache_key"], metadata=changed)
    with pytest.raises(RuntimeError, match="metadata"):
        cache.load_ot_indices(changed)
