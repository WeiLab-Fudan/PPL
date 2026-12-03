"""
E(n) Equivariant Graph Neural Network
=====================================

Copied from https://github.com/vgsatorras/en_flows (MIT License)
Original authors: Victor Garcia Satorras, Emiel Hoogeboom

This module provides SE(n) equivariant networks for 2D/3D particle systems (e.g., DW4).
"""
import math
import torch
import torch.nn as nn


# =============================================================================
# Utility functions
# =============================================================================

def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal time embedding (like in diffusion models).

    Args:
        t: [batch] time values in [0, 1]
        dim: embedding dimension (must be even)

    Returns:
        emb: [batch, dim] time embeddings
    """
    assert dim % 2 == 0, f"dim must be even, got {dim}"
    half_dim = dim // 2
    # Frequencies: exp(-log(10000) * i / (half_dim - 1))
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half_dim, device=t.device, dtype=t.dtype) / (half_dim - 1)
    )
    # Outer product: [batch, half_dim]
    args = t[:, None] * freqs[None, :]
    # Concat sin and cos: [batch, dim]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def remove_mean(x):
    """Remove center of mass from particle positions.

    Args:
        x: [batch, n_particles, spatial_dim] particle positions

    Returns:
        x with center of mass removed along particle dimension
    """
    mean = torch.mean(x, dim=1, keepdim=True)
    return x - mean


def unsorted_segment_sum(data, segment_ids, num_segments):
    """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`."""
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result.scatter_add_(0, segment_ids, data)
    return result


def unsorted_segment_mean(data, segment_ids, num_segments):
    result_shape = (num_segments, data.size(1))
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result = data.new_full(result_shape, 0)
    count = data.new_full(result_shape, 0)
    result.scatter_add_(0, segment_ids, data)
    count.scatter_add_(0, segment_ids, torch.ones_like(data))
    return result / count.clamp(min=1)


# =============================================================================
# E_GCL: Equivariant Graph Convolutional Layer
# =============================================================================

class E_GCL(nn.Module):
    """E(n) Equivariant Graph Convolutional Layer.

    Updates both node features h and coordinates x in an equivariant manner.
    """

    def __init__(
        self,
        input_nf,
        output_nf,
        hidden_nf,
        edges_in_d=0,
        nodes_att_dim=0,
        act_fn=nn.SiLU(),
        recurrent=True,
        attention=False,
        clamp=False,
        norm_diff=True,
        tanh=False,
        coords_range=1,
        agg='sum'
    ):
        super().__init__()
        input_edge = input_nf * 2
        self.recurrent = recurrent
        self.attention = attention
        self.norm_diff = norm_diff
        self.agg_type = agg
        self.tanh = tanh
        edge_coords_nf = 1

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + edge_coords_nf + edges_in_d, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn
        )

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf)
        )

        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)

        coord_mlp = []
        coord_mlp.append(nn.Linear(hidden_nf, hidden_nf))
        coord_mlp.append(act_fn)
        coord_mlp.append(layer)
        if self.tanh:
            coord_mlp.append(nn.Tanh())
            self.coords_range = coords_range

        self.coord_mlp = nn.Sequential(*coord_mlp)
        self.clamp = clamp

        if self.attention:
            self.att_mlp = nn.Sequential(nn.Linear(hidden_nf, 1), nn.Sigmoid())

    def edge_model(self, source, target, radial, edge_attr, edge_mask):
        if edge_attr is None:
            out = torch.cat([source, target, radial], dim=1)
        else:
            out = torch.cat([source, target, radial, edge_attr], dim=1)
        out = self.edge_mlp(out)

        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val

        if edge_mask is not None:
            out = out * edge_mask
        return out

    def node_model(self, x, edge_index, edge_attr, node_attr):
        row, col = edge_index
        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.size(0))
        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)
        out = self.node_mlp(agg)
        if self.recurrent:
            out = x + out
        return out, agg

    def coord_model(self, coord, edge_index, coord_diff, radial, edge_feat, node_mask, edge_mask):
        row, col = edge_index
        if self.tanh:
            trans = coord_diff * self.coord_mlp(edge_feat) * self.coords_range
        else:
            trans = coord_diff * self.coord_mlp(edge_feat)

        if edge_mask is not None:
            trans = trans * edge_mask

        if self.agg_type == 'sum':
            agg = unsorted_segment_sum(trans, row, num_segments=coord.size(0))
        elif self.agg_type == 'mean':
            if node_mask is not None:
                agg = unsorted_segment_sum(trans, row, num_segments=coord.size(0))
                M = unsorted_segment_sum(node_mask[col], row, num_segments=coord.size(0))
                agg = agg / (M - 1)
            else:
                agg = unsorted_segment_mean(trans, row, num_segments=coord.size(0))
        else:
            raise ValueError(f"Wrong coordinates aggregation type: {self.agg_type}")

        coord = coord + agg
        return coord

    def forward(self, h, edge_index, coord, edge_attr=None, node_attr=None, node_mask=None, edge_mask=None):
        row, col = edge_index
        radial, coord_diff = self.coord2radial(edge_index, coord)

        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr, edge_mask)
        coord = self.coord_model(coord, edge_index, coord_diff, radial, edge_feat, node_mask, edge_mask)
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr)

        if node_mask is not None:
            h = h * node_mask
            coord = coord * node_mask
        return h, coord, edge_attr

    def coord2radial(self, edge_index, coord):
        row, col = edge_index
        coord_diff = coord[row] - coord[col]
        radial = torch.sum(coord_diff ** 2, 1).unsqueeze(1)
        norm = torch.sqrt(radial + 1e-8)
        coord_diff = coord_diff / (norm + 1)
        return radial, coord_diff


# =============================================================================
# EGNN: Full E(n) Equivariant Graph Neural Network
# =============================================================================

class EGNN(nn.Module):
    """E(n) Equivariant Graph Neural Network.

    Stacks multiple E_GCL layers to process node features and coordinates.
    """

    def __init__(
        self,
        in_node_nf,
        in_edge_nf,
        hidden_nf,
        act_fn=nn.SiLU(),
        n_layers=4,
        recurrent=True,
        attention=False,
        norm_diff=True,
        out_node_nf=None,
        tanh=False,
        coords_range=15,
        agg='sum'
    ):
        super().__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range) / self.n_layers
        if agg == 'mean':
            self.coords_range_layer = self.coords_range_layer * 19

        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)

        for i in range(n_layers):
            self.add_module(
                f"gcl_{i}",
                E_GCL(
                    self.hidden_nf,
                    self.hidden_nf,
                    self.hidden_nf,
                    edges_in_d=in_edge_nf,
                    act_fn=act_fn,
                    recurrent=recurrent,
                    attention=attention,
                    norm_diff=norm_diff,
                    tanh=tanh,
                    coords_range=self.coords_range_layer,
                    agg=agg
                )
            )

    def forward(self, h, x, edges, edge_attr=None, node_mask=None, edge_mask=None):
        h = self.embedding(h)
        for i in range(self.n_layers):
            h, x, _ = self._modules[f"gcl_{i}"](
                h, edges, x, edge_attr=edge_attr, node_mask=node_mask, edge_mask=edge_mask
            )
        h = self.embedding_out(h)

        if node_mask is not None:
            h = h * node_mask
        return h, x


# =============================================================================
# EGNN_dynamics: Wrapper for flow matching / ODE integration
# =============================================================================

class EGNN_dynamics(nn.Module):
    """EGNN wrapper for velocity prediction in flow matching.

    Takes flattened particle positions and time, returns velocity field.
    Automatically handles graph construction and COM removal.

    Args:
        n_particles: Number of particles (e.g., 4 for DW4)
        spatial_dim: Spatial dimension (2 for DW4, 3 for 3D particle systems)
        hidden_nf: Hidden dimension for EGNN
        act_fn: Activation function
        n_layers: Number of E_GCL layers
        recurrent: Use residual connections
        attention: Use attention in edge model
        condition_time: Condition on time t
        tanh: Use tanh activation for coordinate updates
        agg: Aggregation type ('sum' or 'mean')
    """

    def __init__(
        self,
        n_particles,
        spatial_dim,
        hidden_nf=64,
        act_fn=nn.SiLU(),
        n_layers=4,
        recurrent=True,
        attention=False,
        condition_time=True,
        tanh=False,
        agg='sum',
        time_emb_dim=32
    ):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.condition_time = condition_time

        # Node feature dim: time embedding (if conditioning) or just 1
        in_node_nf = time_emb_dim if condition_time else 1

        self.egnn = EGNN(
            in_node_nf=in_node_nf,
            in_edge_nf=1,
            hidden_nf=hidden_nf,
            act_fn=act_fn,
            n_layers=n_layers,
            recurrent=recurrent,
            attention=attention,
            tanh=tanh,
            agg=agg
        )

        self._n_particles = n_particles
        self._spatial_dim = spatial_dim
        self.edges = self._create_edges()
        self._edges_dict = {}

    def forward(self, t, xs):
        """Compute velocity field.

        Args:
            t: [batch] per-sample time (required for FM training)
            xs: [batch, n_particles * spatial_dim] flattened positions

        Returns:
            vel: [batch, n_particles * spatial_dim] velocity field
        """
        n_batch = xs.shape[0]
        device = xs.device

        # Get edges for this batch size
        edges = self._cast_edges2batch(self.edges, n_batch, self._n_particles)
        edges = [edges[0].to(device), edges[1].to(device)]

        # Reshape to [batch * n_particles, spatial_dim]
        # Use reshape instead of view to handle non-contiguous tensors (e.g., from divergence computation)
        x = xs.reshape(n_batch * self._n_particles, self._spatial_dim).clone()

        # Node features: sinusoidal time embedding (per-sample)
        if self.condition_time:
            # Handle scalar, [1], or [batch] time
            if t.dim() == 0:
                t = t.unsqueeze(0)
            if t.shape[0] == 1:
                # Broadcast single time to all samples
                t = t.expand(n_batch)
            # Sinusoidal time embedding: [batch, time_emb_dim]
            t_emb = sinusoidal_time_embedding(t, self.time_emb_dim)
            # Expand to all particles: [batch * n_particles, time_emb_dim]
            h = t_emb.unsqueeze(1).expand(-1, self._n_particles, -1).reshape(
                n_batch * self._n_particles, self.time_emb_dim
            )
        else:
            h = torch.ones(n_batch * self._n_particles, 1, device=device)

        # Edge attributes: squared distances
        edge_attr = torch.sum((x[edges[0]] - x[edges[1]]) ** 2, dim=1, keepdim=True)

        # EGNN forward
        _, x_final = self.egnn(h, x, edges, edge_attr=edge_attr)
        vel = x_final - x

        # Reshape and remove COM
        vel = vel.view(n_batch, self._n_particles, self._spatial_dim)
        vel = remove_mean(vel)

        return vel.view(n_batch, self._n_particles * self._spatial_dim)

    def _create_edges(self):
        """Create fully connected graph edges."""
        rows, cols = [], []
        for i in range(self._n_particles):
            for j in range(i + 1, self._n_particles):
                rows.append(i)
                cols.append(j)
                rows.append(j)
                cols.append(i)
        return [torch.LongTensor(rows), torch.LongTensor(cols)]

    def _cast_edges2batch(self, edges, n_batch, n_nodes):
        """Expand edges for batched graphs."""
        if n_batch not in self._edges_dict:
            self._edges_dict = {}
            rows, cols = edges
            rows_total, cols_total = [], []
            for i in range(n_batch):
                rows_total.append(rows + i * n_nodes)
                cols_total.append(cols + i * n_nodes)
            rows_total = torch.cat(rows_total)
            cols_total = torch.cat(cols_total)
            self._edges_dict[n_batch] = [rows_total, cols_total]
        return self._edges_dict[n_batch]


# =============================================================================
# Wrapper for msampler VelocityNet interface
# =============================================================================

class EGNNVelocityNet(nn.Module):
    """Wrapper to match msampler's VelocityNet interface.

    Adapts EGNN_dynamics to work with our trainer interface.

    Args:
        dim: Total dimension (n_particles * spatial_dim)
        n_particles: Number of particles
        spatial_dim: Spatial dimension (2 or 3)
        hidden_dim: Hidden dimension
        n_layers: Number of EGNN layers
        time_emb_dim: Dimension for sinusoidal time embedding
        use_film: Use FiLM modulation on output (default=False for ASBS parity)
    """

    def __init__(
        self,
        dim: int,
        n_particles: int,
        spatial_dim: int,
        hidden_dim: int = 64,
        n_layers: int = 4,
        time_emb_dim: int = 32,
        use_film: bool = False,
        **kwargs
    ):
        super().__init__()
        assert dim == n_particles * spatial_dim, f"dim={dim} != n_particles*spatial_dim={n_particles}*{spatial_dim}"

        self.dim = dim
        self.time_emb_dim = time_emb_dim
        self.use_film = use_film

        self.egnn = EGNN_dynamics(
            n_particles=n_particles,
            spatial_dim=spatial_dim,
            hidden_nf=hidden_dim,
            n_layers=n_layers,
            time_emb_dim=time_emb_dim,
        )
        self._freeze_feature_only_parameters(n_layers)

        # FiLM modulation: time -> (scale, shift) for velocity (optional)
        if use_film:
            self.time_mlp = nn.Sequential(
                nn.Linear(time_emb_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, dim * 2),  # scale and shift
            )
        else:
            self.time_mlp = None

    def _freeze_feature_only_parameters(self, n_layers: int) -> None:
        """Exclude parameters that cannot affect this wrapper's velocity output.

        ``EGNN_dynamics`` defines velocity solely from the coordinate output
        ``x_final - x``.  Consequently, ``EGNN.embedding_out`` and the final
        GCL's node-feature MLP feed only the discarded final feature tensor.
        They are intentionally retained in the module/state dict for checkpoint
        compatibility, but must not be presented to DDP as trainable parameters:
        they receive no gradient on every iteration and otherwise trigger the
        reducer's "Expected to have finished reduction" failure.

        Freezing this exact, architecture-derived set is preferable to enabling
        broad ``find_unused_parameters=True``, which could hide a future,
        genuinely disconnected trainable branch.
        """

        feature_only = [self.egnn.egnn.embedding_out]
        names = [
            "egnn.egnn.embedding_out.weight",
            "egnn.egnn.embedding_out.bias",
        ]
        if int(n_layers) > 0:
            last_gcl = getattr(self.egnn.egnn, f"gcl_{int(n_layers) - 1}")
            feature_only.append(last_gcl.node_mlp)
            names.extend(
                (
                    f"egnn.egnn.gcl_{int(n_layers) - 1}.node_mlp.0.weight",
                    f"egnn.egnn.gcl_{int(n_layers) - 1}.node_mlp.0.bias",
                    f"egnn.egnn.gcl_{int(n_layers) - 1}.node_mlp.2.weight",
                    f"egnn.egnn.gcl_{int(n_layers) - 1}.node_mlp.2.bias",
                )
            )
        for module in feature_only:
            module.requires_grad_(False)
        self._feature_only_parameter_names = tuple(names)

    @property
    def feature_only_parameter_names(self) -> tuple[str, ...]:
        """Names kept frozen because they feed only discarded node features."""

        return self._feature_only_parameter_names

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Compute velocity field.

        Public API: v = net(x, t) - matches project-wide convention.

        Args:
            x: [batch, dim] positions
            t: [batch] or [batch, 1] per-sample time

        Returns:
            v: [batch, dim] velocity
        """
        # Normalize t to [batch] shape
        if t.dim() == 2:
            t = t.squeeze(-1)
        if t.dim() == 0:
            t = t.unsqueeze(0)

        # Base velocity from EGNN (pass full batch t)
        v = self.egnn(t, x)

        # Optional FiLM modulation: scale and shift based on time
        if self.use_film and self.time_mlp is not None:
            t_emb = sinusoidal_time_embedding(t, self.time_emb_dim)
            film_params = self.time_mlp(t_emb)
            scale, shift = film_params.chunk(2, dim=-1)
            v = v * (1.0 + scale) + shift

        return v
