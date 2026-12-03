"""
Euclidean Velocity Network
===========================

Velocity field network for Euclidean geometry systems (DW4, LJ).

Architecture:
    x, t -> [time_mlp(t), input_proj(x)]
         -> ResBlock × n_layers (with FiLM conditioning)
         -> output_head
         -> velocity v

The output layer is initialized to zero for stable training start.
"""
import torch
import torch.nn as nn

from .components import SinusoidalEmbedding, ResBlock


class VelocityNet(nn.Module):
    """
    Velocity field v(x, t) for Euclidean systems.

    Uses sinusoidal time embedding and ResBlocks with FiLM conditioning.

    Args:
        dim: Input/output dimension (e.g., 8 for DW4)
        hidden_dim: Hidden layer dimension
        n_layers: Number of residual blocks
        time_emb_dim: Dimension of time embedding
    """

    def __init__(
        self,
        dim: int = 8,
        hidden_dim: int = 256,
        n_layers: int = 4,
        time_emb_dim: int = 64,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # Time embedding: t -> hidden_dim
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Input projection: x -> hidden_dim
        self.input_proj = nn.Linear(dim, hidden_dim)

        # Residual blocks with FiLM conditioning
        self.blocks = nn.ModuleList([
            ResBlock(hidden_dim, hidden_dim) for _ in range(n_layers)
        ])

        # Output head: hidden_dim -> dim
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

        # Initialize output layer to zero for stable start
        # (velocity starts as zero, gradually learns)
        nn.init.zeros_(self.output_head[-1].weight)
        nn.init.zeros_(self.output_head[-1].bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute velocity field v(x, t).

        Args:
            x: [batch, dim] position
            t: [batch] or [batch, 1] time in [0, 1]

        Returns:
            v: [batch, dim] velocity
        """
        # Ensure t is 1D
        if t.dim() == 2:
            t = t.squeeze(-1)

        # Time embedding
        time_emb = self.time_mlp(t)

        # Input projection
        h = self.input_proj(x)

        # Residual blocks with time conditioning
        for block in self.blocks:
            h = block(h, time_emb)

        # Output velocity
        return self.output_head(h)

    @classmethod
    def from_config(cls, config) -> 'VelocityNet':
        """
        Create VelocityNet from configuration.

        Automatically selects between MLP and EGNN based on config.system.network.

        Args:
            config: TrainConfig (must have config.system with network params)

        Returns:
            VelocityNet or EGNNVelocityNet instance based on config.system.network
        """
        # All network params now live in SystemConfig
        system_cfg = config.system
        dim = system_cfg.dim

        # Read network params from system config
        hidden_dim = system_cfg.hidden_dim
        n_layers = system_cfg.n_layers
        time_emb_dim = system_cfg.time_emb_dim
        network_type = getattr(system_cfg, 'network', 'mlp')

        if network_type == 'egnn':
            from .egnn import EGNNVelocityNet
            n_particles = system_cfg.n_particles
            spatial_dim = system_cfg.spatial_dim
            return EGNNVelocityNet(
                dim=dim,
                n_particles=n_particles,
                spatial_dim=spatial_dim,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                time_emb_dim=time_emb_dim,
            )
        else:
            # Default: MLP VelocityNet
            return cls(
                dim=dim,
                hidden_dim=hidden_dim,
                n_layers=n_layers,
                time_emb_dim=time_emb_dim,
            )
