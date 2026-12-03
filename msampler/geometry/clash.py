"""
Clash Detection for Molecular Structures
=========================================

Provides functions to detect atomic clashes (non-bonded atoms too close)
in molecular structures, particularly for Alanine Dipeptide (ADP).

Clash = min non-bonded distance < threshold (default 0.1 nm = 1 Å)
"""

import torch
from torch import Tensor
from typing import Set, Tuple

# ADP 22-atom bonded connectivity (0-indexed)
# Extracted from ADP PDB structure:
#   ACE: 0(HH31), 1(CH3), 2(HH32), 3(HH33), 4(C), 5(O)
#   ALA: 6(N), 7(H), 8(CA), 9(HA), 10(CB), 11(HB1), 12(HB2), 13(HB3), 14(C), 15(O)
#   NME: 16(N), 17(H), 18(CH3), 19(HH31), 20(HH32), 21(HH33)

# 1-2 bonds (directly bonded atoms)
ADP_BONDS_12 = [
    # ACE
    (0, 1), (1, 2), (1, 3), (1, 4), (4, 5),
    # ACE-ALA peptide bond
    (4, 6),
    # ALA backbone
    (6, 7), (6, 8), (8, 9), (8, 10), (8, 14), (14, 15),
    # ALA sidechain
    (10, 11), (10, 12), (10, 13),
    # ALA-NME peptide bond
    (14, 16),
    # NME
    (16, 17), (16, 18), (18, 19), (18, 20), (18, 21),
]

def _build_exclusion_set(bonds_12: list) -> Set[Tuple[int, int]]:
    """
    Build exclusion set containing 1-2 and 1-3 pairs.

    1-2: directly bonded atoms
    1-3: atoms separated by exactly 2 bonds (share a common neighbor)

    These pairs are excluded from non-bonded distance calculation.
    """
    # Build adjacency for 1-3 calculation
    adjacency = {}
    for i, j in bonds_12:
        adjacency.setdefault(i, set()).add(j)
        adjacency.setdefault(j, set()).add(i)

    exclusions = set()

    # Add 1-2 pairs
    for i, j in bonds_12:
        pair = (min(i, j), max(i, j))
        exclusions.add(pair)

    # Add 1-3 pairs (atoms sharing a common neighbor)
    for center in adjacency:
        neighbors = list(adjacency[center])
        for idx_a, a in enumerate(neighbors):
            for b in neighbors[idx_a + 1:]:
                pair = (min(a, b), max(a, b))
                exclusions.add(pair)

    return exclusions


# Pre-computed exclusion set for ADP
ADP_EXCLUSIONS = _build_exclusion_set(ADP_BONDS_12)


def compute_pairwise_distances(xyz: Tensor) -> Tensor:
    """
    Compute all pairwise distances for a batch of structures.

    Args:
        xyz: [batch, n_atoms, 3] Cartesian coordinates

    Returns:
        dists: [batch, n_atoms, n_atoms] pairwise distance matrix
    """
    # [batch, n_atoms, 1, 3] - [batch, 1, n_atoms, 3]
    diff = xyz.unsqueeze(2) - xyz.unsqueeze(1)
    dists = torch.norm(diff, dim=-1)  # [batch, n_atoms, n_atoms]
    return dists


def compute_min_nonbonded_distance(
    xyz: Tensor,
    exclusions: Set[Tuple[int, int]] = None,
    n_atoms: int = 22,
) -> Tensor:
    """
    Compute minimum non-bonded distance for each structure.

    Excludes 1-2 (bonded) and 1-3 (angle) pairs from the calculation.

    Args:
        xyz: [batch, n_atoms, 3] or [batch, n_atoms * 3] Cartesian coordinates
        exclusions: Set of (i, j) pairs to exclude. If None, uses ADP_EXCLUSIONS.
        n_atoms: Number of atoms (default 22 for ADP)

    Returns:
        min_dist: [batch] minimum non-bonded distance for each structure (nm)
    """
    if exclusions is None:
        exclusions = ADP_EXCLUSIONS

    # Reshape if needed
    if xyz.dim() == 2:
        xyz = xyz.reshape(-1, n_atoms, 3)

    batch_size = xyz.shape[0]
    device = xyz.device

    # Compute all pairwise distances
    dists = compute_pairwise_distances(xyz)  # [batch, n_atoms, n_atoms]

    # Create mask for non-bonded pairs
    # Start with all pairs, then mask out exclusions and diagonal
    mask = torch.ones(n_atoms, n_atoms, dtype=torch.bool, device=device)

    # Mask diagonal (self-distance)
    mask.fill_diagonal_(False)

    # Mask exclusions (1-2 and 1-3 pairs)
    for i, j in exclusions:
        mask[i, j] = False
        mask[j, i] = False

    # Apply mask: set excluded distances to inf
    dists = dists.masked_fill(~mask.unsqueeze(0), float('inf'))

    # Get minimum distance for each structure
    min_dist = dists.reshape(batch_size, -1).min(dim=-1).values

    return min_dist


def detect_clashes(
    xyz: Tensor,
    threshold: float = 0.1,
    exclusions: Set[Tuple[int, int]] = None,
) -> Tuple[Tensor, Tensor]:
    """
    Detect clashes in molecular structures.

    Args:
        xyz: [batch, 22, 3] or [batch, 66] Cartesian coordinates
        threshold: Clash threshold in nm (default 0.1 nm = 1 Å)
        exclusions: Exclusion set (default ADP_EXCLUSIONS)

    Returns:
        min_dists: [batch] minimum non-bonded distances
        is_clash: [batch] boolean mask for structures with clash
    """
    min_dists = compute_min_nonbonded_distance(xyz, exclusions)
    is_clash = min_dists < threshold
    return min_dists, is_clash


def clash_statistics(
    xyz: Tensor,
    threshold: float = 0.1,
) -> dict:
    """
    Compute clash statistics for a batch of structures.

    Args:
        xyz: [batch, 22, 3] or [batch, 66] Cartesian coordinates
        threshold: Clash threshold in nm

    Returns:
        dict with:
            - min_dist_median: median of minimum distances
            - min_dist_min: minimum of minimum distances
            - min_dist_mean: mean of minimum distances
            - n_clash: number of structures with clash
            - clash_ratio: fraction of structures with clash
    """
    min_dists, is_clash = detect_clashes(xyz, threshold)

    n_total = xyz.shape[0]
    n_clash = is_clash.sum().item()

    return {
        'min_dist_median': min_dists.median().item(),
        'min_dist_min': min_dists.min().item(),
        'min_dist_mean': min_dists.mean().item(),
        'n_clash': n_clash,
        'n_total': n_total,
        'clash_ratio': n_clash / n_total if n_total > 0 else 0.0,
    }
