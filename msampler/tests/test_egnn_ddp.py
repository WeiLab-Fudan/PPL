from __future__ import annotations

import torch
import torch.distributed as dist
import pytest
from torch.nn.parallel import DistributedDataParallel

from msampler.networks.egnn import EGNNVelocityNet


def _small_egnn() -> EGNNVelocityNet:
    return EGNNVelocityNet(
        dim=8,
        n_particles=4,
        spatial_dim=2,
        hidden_dim=16,
        n_layers=2,
        time_emb_dim=8,
        use_film=True,
    )


def test_egnn_freezes_only_feature_parameters_disconnected_from_velocity():
    model = _small_egnn()
    expected = {
        "egnn.egnn.embedding_out.weight",
        "egnn.egnn.embedding_out.bias",
        "egnn.egnn.gcl_1.node_mlp.0.weight",
        "egnn.egnn.gcl_1.node_mlp.0.bias",
        "egnn.egnn.gcl_1.node_mlp.2.weight",
        "egnn.egnn.gcl_1.node_mlp.2.bias",
    }
    frozen = {
        name for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    assert frozen == expected
    assert set(model.feature_only_parameter_names) == expected

    x = torch.randn(3, 8)
    t = torch.rand(3)
    model(x, t).square().mean().backward()

    missing_trainable_gradients = {
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    }
    assert missing_trainable_gradients == set()
    assert all(
        parameter.grad is None
        for name, parameter in model.named_parameters()
        if name in expected
    )


def test_3d_egnn_feature_parameter_indices_are_frozen():
    model = EGNNVelocityNet(
        dim=12,
        n_particles=4,
        spatial_dim=3,
        hidden_dim=32,
        n_layers=4,
    )
    frozen = {
        name for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    }
    assert len(frozen) == 6
    assert frozen == set(model.feature_only_parameter_names)


def test_default_ddp_runs_multiple_egnn_iterations_without_unused_reduction_error(
    tmp_path,
):
    if not dist.is_available():
        return
    if dist.is_initialized():
        # Another distributed test owns the singleton default process group.
        return

    rendezvous = (tmp_path / "ddp_init").resolve().as_uri()
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=rendezvous,
            rank=0,
            world_size=1,
        )
    except RuntimeError as exc:
        if dist.is_initialized():
            dist.destroy_process_group()
        pytest.skip(f"local PyTorch build cannot initialize Gloo: {exc}")
    try:
        model = DistributedDataParallel(_small_egnn())
        optimizer = torch.optim.SGD(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=1e-3,
        )
        for _ in range(2):
            optimizer.zero_grad()
            prediction = model(torch.randn(2, 8), torch.rand(2))
            prediction.square().mean().backward()
            optimizer.step()
    finally:
        dist.destroy_process_group()
