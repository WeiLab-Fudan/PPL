"""
Metrics for Evaluating Molecular Sampling Quality
==================================================

Implements Geometric W2 distance following Meta AI's method:

D(x, y) = min_{R ∈ O(s), P ∈ S(n)} ||x - (R ⊗ P)y||_2

Where:
- O(s): Orthogonal group (rotations + reflections)
- S(n): Symmetric group (particle permutations)

Uses Hungarian algorithm + Kabsch alignment (Meta AI's implementation).

Reference:
- Adjoint Samplers paper, Section "Evaluation Metrics" (Page 19)
- Meta AI's implementation: adjoint_samplers/utils/eval_utils.py
"""

import torch
import numpy as np
from typing import Optional, Dict
from tqdm import tqdm


# ============================================================
# Helper Functions
# ============================================================

def remove_mean(samples: torch.Tensor, n_particles: int, spatial_dim: int) -> torch.Tensor:
    """Remove center of mass (translation invariance)."""
    shape = samples.shape
    samples = samples.view(-1, n_particles, spatial_dim)
    samples = samples - torch.mean(samples, dim=1, keepdim=True)
    samples = samples.view(*shape)
    return samples


# ============================================================
# Geometric W2: Meta AI's Method (Hungarian + Kabsch)
# ============================================================

def find_rigid_alignment(A: torch.Tensor, B: torch.Tensor):
    """
    Kabsch algorithm for rigid alignment (Meta AI's exact implementation).

    Usage (as per Meta AI):
        R, t = find_rigid_alignment(A, B)
        B_aligned = torch.matmul(B, R) + t

    This finds R that rotates B towards A (counter-intuitive but matches Meta AI).

    Args:
        A: [N, D] reference point cloud
        B: [N, D] point cloud to be aligned (will be rotated)

    Returns:
        R: [D, D] optimal rotation matrix (rotates B towards A)
        t: [D] optimal translation vector
    """
    a_mean = A.mean(axis=0)
    b_mean = B.mean(axis=0)
    A_c = A - a_mean
    B_c = B - b_mean
    # Covariance matrix
    H = A_c.T.mm(B_c)
    # NOTE: torch.linalg.svd returns (U, S, Vt) where H = U @ S @ Vt
    # Meta AI uses torch.svd which returns (U, S, V) where H = U @ S @ V.T
    # To match their behavior: R = V @ U.T = Vt.T @ U.T
    U, S, Vt = torch.linalg.svd(H)
    # Rotation matrix (matching Meta AI's torch.svd behavior)
    R = Vt.T.mm(U.T)  # This is V @ U.T in torch.svd notation
    # Translation vector
    t = b_mean[None, :] - R.mm(a_mean[None, :].T).T
    t = t.T
    return R, t.squeeze()


def optimal_permutation_match(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """
    Find optimal particle permutation using Hungarian algorithm.

    Args:
        x0: [n_particles, spatial_dim]
        x1: [n_particles, spatial_dim]

    Returns:
        x1_reordered: [n_particles, spatial_dim] optimally permuted x1
    """
    from scipy.optimize import linear_sum_assignment

    dists = torch.cdist(x0, x1)
    _, col_ind = linear_sum_assignment(dists.cpu().numpy())
    x1_reordered = x1[col_ind]
    return x1_reordered


def compute_pairwise_distance_matrix(
    gen_clouds: torch.Tensor,
    ref_clouds: torch.Tensor,
    batch_size: int = 100,
) -> torch.Tensor:
    """
    Compute pairwise distance matrix using Meta AI's method.

    Method:
    1. For each pair (gen[i], ref[j]):
       a. Find optimal permutation P using Hungarian algorithm
       b. Find optimal rotation R using Kabsch algorithm
       c. Compute distance after alignment

    Args:
        gen_clouds: [N_gen, n_particles, spatial_dim] generated samples
        ref_clouds: [N_ref, n_particles, spatial_dim] reference samples
        batch_size: Process this many gen samples at once (for progress tracking)

    Returns:
        M: [N_gen, N_ref] pairwise distance matrix
    """
    N_gen = gen_clouds.shape[0]
    N_ref = ref_clouds.shape[0]
    device = gen_clouds.device

    # Pre-allocate result matrix
    M = torch.zeros(N_gen, N_ref, device=device)

    total_pairs = N_gen * N_ref

    with tqdm(total=total_pairs, desc="  Geometric W2", unit="pairs") as pbar:
        for i in range(N_gen):
            # For gen[i], find optimal alignment with all ref[j]
            reordered = []
            for j in range(N_ref):
                # Step 1: Find optimal permutation
                x1_reordered = optimal_permutation_match(gen_clouds[i], ref_clouds[j])
                reordered.append(x1_reordered)
                pbar.update(1)

            reordered = torch.stack(reordered)  # [N_ref, n_particles, spatial_dim]

            # Step 2: Batch compute Kabsch alignment for all ref samples
            # Meta AI's usage: R, t = find_rigid_alignment(gen, ref_reordered)
            # Then: ref_aligned = ref_reordered @ R
            R, _ = torch.vmap(find_rigid_alignment)(
                gen_clouds[i][None].repeat(N_ref, 1, 1),  # A: reference (gen)
                reordered  # B: to be aligned (ref_reordered)
            )

            # Step 3: Apply rotation to ref (Meta AI's way)
            ref_aligned = torch.matmul(reordered, R)
            dists = torch.cdist(
                gen_clouds[i].reshape(1, -1),
                ref_aligned.reshape(N_ref, -1)
            ).squeeze(0)

            M[i, :] = dists

    return M


# ============================================================
# Main Metric: Geometric W2
# ============================================================

def compute_geometric_w2(
    gen_samples: torch.Tensor,
    ref_samples: torch.Tensor,
    n_particles: int,
    spatial_dim: int,
    batch_size: int = 100,
) -> float:
    """
    Compute Geometric W2 distance using Meta AI's method.

    Method: Hungarian algorithm + Kabsch alignment + Optimal Transport

    Args:
        gen_samples: [N_gen, n_particles * spatial_dim] generated samples
        ref_samples: [N_ref, n_particles * spatial_dim] reference samples
        n_particles: Number of particles
        spatial_dim: Spatial dimension
        batch_size: Batch size for progress tracking

    Returns:
        geometric_w2: Geometric Wasserstein-2 distance
    """
    try:
        import ot as pot
    except ImportError:
        raise ImportError("POT required. Install: pip install POT")

    device = gen_samples.device
    N_gen, N_ref = len(gen_samples), len(ref_samples)

    # Reshape to point clouds and center
    gen_clouds = gen_samples.view(N_gen, n_particles, spatial_dim)
    ref_clouds = ref_samples.view(N_ref, n_particles, spatial_dim)
    gen_clouds = gen_clouds - gen_clouds.mean(dim=1, keepdim=True)
    ref_clouds = ref_clouds - ref_clouds.mean(dim=1, keepdim=True)

    # Move to CPU for scipy's Hungarian algorithm
    gen_clouds_cpu = gen_clouds.cpu()
    ref_clouds_cpu = ref_clouds.cpu()

    # Compute pairwise distance matrix
    print(f"  Computing {N_gen}x{N_ref}={N_gen*N_ref:,} pairwise distances...")
    M = compute_pairwise_distance_matrix(
        gen_clouds_cpu, ref_clouds_cpu, batch_size
    )

    # Solve optimal transport
    a = np.ones(N_gen) / N_gen
    b = np.ones(N_ref) / N_ref
    M_np = M.cpu().numpy()
    w2_sq = pot.emd2(a, b, M_np ** 2)

    return float(np.sqrt(w2_sq))


# ============================================================
# Interatomic Distance W2 (ASBS-compatible)
# ============================================================

def compute_interatomic_distances(
    x: torch.Tensor,
    n_particles: int,
    spatial_dim: int,
) -> torch.Tensor:
    """
    Compute all pairwise interatomic distances.

    For n particles, there are n_pairs = n*(n-1)/2 unique pairs.
    Uses upper triangular to avoid duplicates (i < j only).

    Math:
        d_{ij} = ||x_i - x_j||_2  for all i < j

    Args:
        x: [batch, n_particles * spatial_dim] flattened positions
        n_particles: Number of particles
        spatial_dim: Spatial dimension (2 or 3)

    Returns:
        distances: [batch, n_pairs] pairwise distances
    """
    batch_size = x.shape[0]

    # Reshape to particle positions: [batch, n_particles, spatial_dim]
    positions = x.view(batch_size, n_particles, spatial_dim)

    # Pairwise difference vectors: diff[b,i,j,:] = pos[b,i,:] - pos[b,j,:]
    diff = positions.unsqueeze(2) - positions.unsqueeze(1)

    # Upper triangular mask (i < j) to get unique pairs
    triu_mask = torch.triu(
        torch.ones(n_particles, n_particles, device=x.device), diagonal=1
    ).bool()

    # Extract unique pairs: [batch, n_pairs, spatial_dim]
    diff_pairs = diff[:, triu_mask, :]

    # Euclidean distance: [batch, n_pairs]
    distances = torch.linalg.norm(diff_pairs, dim=-1)

    return distances


def compute_interatomic_w2(
    gen_samples: torch.Tensor,
    ref_samples: torch.Tensor,
    n_particles: int,
    spatial_dim: int,
) -> float:
    """
    Compute Wasserstein-2 distance on interatomic distance distributions.

    Method:
    1. For each sample, compute all n*(n-1)/2 pairwise distances
    2. Pool all distances into a single 1D distribution
    3. Compute W2 between generated and reference distributions

    This metric captures whether the generated structures have the
    correct distribution of interatomic distances (bond lengths).

    Args:
        gen_samples: [N_gen, n_particles * spatial_dim] generated samples
        ref_samples: [N_ref, n_particles * spatial_dim] reference samples
        n_particles: Number of particles
        spatial_dim: Spatial dimension

    Returns:
        w2: Wasserstein-2 distance on interatomic distance distributions
    """
    try:
        import ot as pot
    except ImportError:
        raise ImportError("POT required. Install: pip install POT")

    # Compute interatomic distances for all samples
    gen_dists = compute_interatomic_distances(gen_samples, n_particles, spatial_dim)
    ref_dists = compute_interatomic_distances(ref_samples, n_particles, spatial_dim)

    # Flatten to 1D distributions
    gen_flat = gen_dists.cpu().numpy().reshape(-1).astype(np.float64)
    ref_flat = ref_dists.cpu().numpy().reshape(-1).astype(np.float64)

    # W2 on 1D distributions using EMD
    w2_sq = pot.emd2_1d(ref_flat, gen_flat)

    return float(np.sqrt(max(0, w2_sq)))


def compute_energy_w2(
    gen_energies: torch.Tensor,
    ref_energies: torch.Tensor,
) -> float:
    """Compute W2 distance on 1D energy distributions (fast)."""
    try:
        import ot as pot
        gen_np = gen_energies.cpu().numpy().astype(np.float64)
        ref_np = ref_energies.cpu().numpy().astype(np.float64)
        w2_sq = pot.emd2_1d(ref_np, gen_np)
        return float(np.sqrt(max(0, w2_sq)))
    except ImportError:
        # Fallback: sorted L2
        gen_sorted = torch.sort(gen_energies)[0].cpu().numpy()
        ref_sorted = torch.sort(ref_energies)[0].cpu().numpy()
        if len(gen_sorted) != len(ref_sorted):
            from scipy.interpolate import interp1d
            x_gen = np.linspace(0, 1, len(gen_sorted))
            x_ref = np.linspace(0, 1, len(ref_sorted))
            x_common = np.linspace(0, 1, max(len(gen_sorted), len(ref_sorted)))
            gen_interp = interp1d(x_gen, gen_sorted)(x_common)
            ref_interp = interp1d(x_ref, ref_sorted)(x_common)
            return float(np.sqrt(np.mean((gen_interp - ref_interp) ** 2)))
        return float(np.sqrt(np.mean((gen_sorted - ref_sorted) ** 2)))


# ============================================================
# Main Evaluator Class
# ============================================================

class MolecularSamplingEvaluator:
    """Evaluator for molecular sampling quality using Meta AI's metrics."""

    def __init__(
        self,
        ref_samples: torch.Tensor,
        energy_fn: callable,
        n_particles: int,
        n_spatial_dim: int,
        center_samples: bool = True,
    ):
        self.n_particles = n_particles
        self.n_spatial_dim = n_spatial_dim
        self.energy_fn = energy_fn
        self.center_samples = center_samples

        if center_samples:
            self.ref_samples = remove_mean(ref_samples, n_particles, n_spatial_dim)
        else:
            self.ref_samples = ref_samples

        self.ref_energies = energy_fn(self.ref_samples)

    def __call__(
        self,
        samples: torch.Tensor,
        n_eval_samples: int = 2000,
    ) -> Dict[str, float]:
        B, D = samples.shape
        assert D == self.n_particles * self.n_spatial_dim

        if self.center_samples:
            samples = remove_mean(samples, self.n_particles, self.n_spatial_dim)

        n_eval = min(n_eval_samples, B, len(self.ref_samples))
        idx_gen = torch.randperm(B)[:n_eval]
        idx_ref = torch.randperm(len(self.ref_samples))[:n_eval]

        gen_subset = samples[idx_gen]
        ref_subset = self.ref_samples[idx_ref].to(samples.device)
        ref_energies_subset = self.ref_energies[idx_ref].to(samples.device)

        print("Computing energy W2...")
        gen_energies = self.energy_fn(gen_subset)
        energy_w2 = compute_energy_w2(gen_energies, ref_energies_subset)

        print("Computing interatomic distance W2...")
        interatomic_w2 = compute_interatomic_w2(
            gen_subset, ref_subset,
            self.n_particles, self.n_spatial_dim
        )

        print("Computing geometric W2 (Meta AI method)...")
        geometric_w2 = compute_geometric_w2(
            gen_subset, ref_subset,
            self.n_particles, self.n_spatial_dim
        )

        return {
            "energy_w2": energy_w2,
            "interatomic_w2": interatomic_w2,
            "geometric_w2": geometric_w2,
        }


# ============================================================
# Convenience Functions
# ============================================================

def compute_all_metrics(
    samples1: torch.Tensor,
    samples2: torch.Tensor,
    energies1: torch.Tensor,
    energies2: torch.Tensor,
    n_particles: int,
    spatial_dim: int,
    subsample: Optional[int] = 2000,
) -> Dict[str, float]:
    """Compute all metrics between two distributions."""
    if subsample is not None:
        n1 = min(subsample, len(samples1))
        n2 = min(subsample, len(samples2))
        idx1 = torch.randperm(len(samples1))[:n1]
        idx2 = torch.randperm(len(samples2))[:n2]
        samples1_sub = samples1[idx1]
        samples2_sub = samples2[idx2]
        energies1_sub = energies1[idx1]
        energies2_sub = energies2[idx2]
    else:
        samples1_sub = samples1
        samples2_sub = samples2
        energies1_sub = energies1
        energies2_sub = energies2

    metrics = {}

    print("Computing energy W2...")
    metrics['energy_w2'] = compute_energy_w2(energies1_sub, energies2_sub)

    print("Computing interatomic distance W2...")
    metrics['interatomic_w2'] = compute_interatomic_w2(
        samples1_sub, samples2_sub,
        n_particles, spatial_dim
    )

    print("Computing geometric W2...")
    metrics['geometric_w2'] = compute_geometric_w2(
        samples1_sub, samples2_sub,
        n_particles, spatial_dim
    )

    metrics['E_mean_diff'] = abs(energies1_sub.mean().item() - energies2_sub.mean().item())
    metrics['E_std_diff'] = abs(energies1_sub.std().item() - energies2_sub.std().item())

    return metrics


def validate_samples(
    samples: torch.Tensor,
    energies: torch.Tensor,
    gt_samples: torch.Tensor,
    gt_energies: torch.Tensor,
    n_particles: int,
    spatial_dim: int,
    energy_w2_threshold: float = 0.5,
    geometric_w2_threshold: float = 0.5,
    subsample: int = 2000,
) -> tuple[bool, Dict[str, float]]:
    """Validate samples against ground truth."""
    metrics = compute_all_metrics(
        samples, gt_samples, energies, gt_energies,
        n_particles, spatial_dim, subsample
    )

    metrics['energy_w2_passed'] = metrics['energy_w2'] < energy_w2_threshold
    metrics['geometric_w2_passed'] = metrics['geometric_w2'] < geometric_w2_threshold

    passed = metrics['geometric_w2_passed']
    metrics['all_passed'] = passed

    return passed, metrics


# ============================================================
# Sinkhorn Distance
# ============================================================

def compute_sinkhorn_distance(
    gen_samples: torch.Tensor,
    ref_samples: torch.Tensor,
    reg: float = 1e-3,
    method: str = 'sinkhorn2',
    solver: str = 'sinkhorn_log',
    debiased: bool = True,
    squared_cost: bool = True,
) -> float:
    """
    Compute Sinkhorn divergence between generated and reference samples.

    Sinkhorn divergence is an entropy-regularized Wasserstein distance.

    Math:
        W_ε(μ, ν) = min_{π ∈ Π(μ, ν)} ⟨π, M⟩ + ε H(π)

    where H(π) is the entropy of the transport plan π.

    Reference:
        - POT documentation: https://pythonot.github.io/

    Args:
        gen_samples: [N_gen, dim] generated samples
        ref_samples: [N_ref, dim] reference samples
        reg: Entropy regularization parameter ε (default: 1e-3)
        method: 'sinkhorn' or 'sinkhorn2' (default: 'sinkhorn2')
        solver: POT solver variant (default: 'sinkhorn_log' for small reg stability)
        debiased: If True, return Sinkhorn divergence (default: True)
        squared_cost: If True, use squared Euclidean cost (default: True)

    Returns:
        sinkhorn: Sinkhorn distance/divergence (scalar)

    Note:
        Small reg values can cause numerical underflow in exp(-M/reg).
    """
    try:
        import ot as pot
    except ImportError:
        raise ImportError("POT required. Install: pip install POT")

    # Convert to numpy
    gen_np = gen_samples.cpu().numpy().astype(np.float64)
    ref_np = ref_samples.cpu().numpy().astype(np.float64)

    metric = 'sqeuclidean' if squared_cost else 'euclidean'

    def sinkhorn_cost(src, tgt):
        n_src, n_tgt = len(src), len(tgt)
        a = np.ones(n_src) / n_src
        b = np.ones(n_tgt) / n_tgt
        M = pot.dist(src, tgt, metric=metric)
        if method == 'sinkhorn2':
            return pot.sinkhorn2(a, b, M, reg, method=solver)
        if method == 'sinkhorn':
            transport_plan = pot.sinkhorn(a, b, M, reg, method=solver)
            return np.sum(transport_plan * M)
        raise ValueError(f"Unknown sinkhorn method: {method}")

    sinkhorn_dist = sinkhorn_cost(gen_np, ref_np)
    if debiased:
        sinkhorn_dist = sinkhorn_dist - 0.5 * sinkhorn_cost(gen_np, gen_np) - 0.5 * sinkhorn_cost(ref_np, ref_np)

    return float(sinkhorn_dist)
