"""
OpenMM Native REMD for Alanine Dipeptide
=========================================

Uses OpenMM's native Langevin integrator for proper molecular dynamics.
Much more stable than PyTorch-based gradient descent.

Returns both Cartesian (66D) and Internal Coordinates (60D) for flexible use.

Expected runtime: ~15-20 minutes on RTX GPU for 5000 samples.

IMPORTANT: Uses AMBER99SBILDN + OBC force field to match Ala2TSF300 GT.
"""
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Sequence
from tqdm import tqdm


OPENMM_TARGET_ENERGY_EVALUATION_CONVENTION = (
    "Count one target-energy evaluation for each explicit OpenMM "
    "Context.getState(getEnergy=True) potential-energy observation, per "
    "replica context. Integrator steps, minimization, constraint handling, "
    "and any other internal force evaluations are not estimated or counted."
)


def _record_explicit_energy_observations(count: int = 1) -> None:
    """No-op hook retained for explicit OpenMM potential-energy accounting."""
    return None


def _replica_seed(seed: Optional[int], replica_index: int) -> Optional[int]:
    """Return a deterministic, valid OpenMM seed for one replica."""

    if seed is None:
        return None
    modulus = 2**31 - 1
    return ((int(seed) + 1_000_003 * int(replica_index)) % (modulus - 1)) + 1


def _resolve_temperature_ladder(
    n_replicas: int,
    T_base: float,
    T_max: float,
    temperatures: Optional[Sequence[float]],
) -> list[float]:
    """Validate an explicit ladder or retain the legacy 1.1x default."""

    if temperatures is None:
        legacy = [T_base * 1.1**i for i in range(n_replicas)]
        return [min(value, T_max) for value in legacy]
    ladder = [float(value) for value in temperatures]
    if len(ladder) != int(n_replicas):
        raise ValueError("temperatures length must equal n_replicas")
    if not all(np.isfinite(value) and value > 0 for value in ladder):
        raise ValueError("temperatures must contain only finite positive values")
    if not np.isclose(ladder[0], float(T_base)):
        raise ValueError("temperatures must start at T_base")
    if not np.isclose(ladder[-1], float(T_max)):
        raise ValueError("temperatures must end at T_max")
    if len(ladder) > 1 and np.any(np.diff(ladder) <= 0):
        raise ValueError("temperatures must be strictly increasing")
    return ladder


def _get_default_pdb_path() -> Path:
    """Get default PDB path, checking cache and package locations."""
    from ..utils import get_package_root, get_project_root, get_system_cache_dir

    # 1. Check cache
    cache_pdb = get_system_cache_dir('adp') / 'adp.pdb'
    if cache_pdb.exists():
        return cache_pdb

    # 2. Check a project-wide immutable input.
    project_pdb = get_project_root() / 'data' / 'adp' / 'adp.pdb'
    if project_pdb.exists():
        return project_pdb

    # 3. Check package legacy location
    legacy_pdb = get_package_root() / 'buffers_adp' / 'alanine-dipeptide.pdb'
    if legacy_pdb.exists():
        return legacy_pdb

    # 4. Return cache path (caller will handle missing file)
    return cache_pdb


def create_adp_system_tsf(temperature: float = 300.0, pdb_path: Optional[Path] = None):
    """
    Create ADP system with AMBER99SBILDN + OBC force field.

    This matches the force field used to generate Ala2TSF300 GT dataset
    from bgmol (Dibak, Klein, Noé 2020).

    Args:
        temperature: Temperature in K
        pdb_path: Path to alanine-dipeptide PDB file

    Returns:
        system: OpenMM System
        topology: OpenMM Topology
        positions: Initial positions with units
        integrator: LangevinMiddleIntegrator configured for this temperature
    """
    import openmm
    import openmm.app as app
    import openmm.unit as unit

    # Use default PDB if not specified
    if pdb_path is None:
        pdb_path = _get_default_pdb_path()

    if not pdb_path.exists():
        raise FileNotFoundError(
            f"ADP PDB file not found: {pdb_path}\n"
            f"Download from: http://ftp.mi.fu-berlin.de/pub/cmb-data/bgmol/systems/ala2/alanine-dipeptide-nowater.pdb"
        )

    # Load PDB
    pdb = app.PDBFile(str(pdb_path))

    # Create force field matching Ala2TSF300 GT
    # Source: bgmol/bgmol/systems/ala2.py line 86
    ff = app.ForceField("amber99sbildn.xml", "amber96_obc.xml")

    # Create system with same parameters as bgmol
    system = ff.createSystem(
        pdb.getTopology(),
        removeCMMotion=True,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        rigidWater=True
    )

    # Langevin integrator matching GT simulation parameters
    # 1/ps friction, 2fs timestep
    integrator = openmm.LangevinMiddleIntegrator(
        temperature * unit.kelvin,
        1.0 / unit.picoseconds,
        2.0 * unit.femtoseconds
    )

    return system, pdb.topology, pdb.positions, integrator


def run_openmm_remd_adp(
    n_replicas: int = 4,
    n_iterations: int = 50000,
    steps_per_iter: int = 500,
    save_interval: int = 10,
    T_base: float = 300.0,
    T_max: float = 600.0,
    save_path: Optional[Path] = None,
    device: str = 'cuda',
    verbose: bool = True,
    return_ic: bool = True,
    pdb_path: Optional[Path] = None,
    seed: Optional[int] = None,
    burn_in_iterations: int = 0,
    temperatures: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Run REMD for Alanine Dipeptide using OpenMM native simulation.

    Args:
        n_replicas: Number of temperature replicas
        n_iterations: Number of exchange iterations
        steps_per_iter: MD steps between exchanges (500 = 1ps at 2fs/step)
        save_interval: Save every N iterations
        T_base: Base temperature (K)
        T_max: Maximum temperature (K)
        save_path: Path to save results
        device: 'cuda' or 'cpu'
        verbose: Print progress
        return_ic: Also return 60D Internal Coordinates (requires bgflow)
        pdb_path: Path to ADP PDB file (uses default if None)
        seed: Base seed for replica integrators, velocities, and exchanges.
        burn_in_iterations: Exchange iterations discarded before thinning.
        temperatures: Optional explicit ladder. Its length and endpoints must
            match ``n_replicas``, ``T_base``, and ``T_max``.

    Returns:
        Dict with keys:
            'samples': [N, 66] XYZ coordinates in nm (flattened)
            'samples_ic': [N, 60] Internal Coordinates (if return_ic=True)
            'energies': [N] energies in kJ/mol
            'temperatures': list of replica temperatures
            'swap_rate': swap acceptance rate

        Cost telemetry uses
        ``OPENMM_TARGET_ENERGY_EVALUATION_CONVENTION``: only successful,
        explicit ``getState(getEnergy=True)`` observations are counted.  The
        unknown number of force evaluations performed inside integrator steps
        and energy minimization is deliberately not inferred.
    """
    try:
        import openmm
        import openmm.app as app
        import openmm.unit as unit
    except ImportError as e:
        raise ImportError(
            f"OpenMM packages not available: {e}\n"
            "Install with: conda install -c conda-forge openmm openmmtools"
        )

    if save_interval <= 0:
        raise ValueError("save_interval must be positive")
    burn_in_iterations = int(burn_in_iterations)
    if burn_in_iterations < 0 or burn_in_iterations >= n_iterations:
        raise ValueError("burn_in_iterations must satisfy 0 <= burn-in < n_iterations")

    rng = np.random.default_rng(seed)

    if verbose:
        print("=" * 60)
        print("OpenMM Native REMD for ADP")
        print("=" * 60)
        print("Force field: AMBER99SBILDN + OBC (matches Ala2TSF300 GT)")
        print()

    # Temperature ladder (geometric)
    temperatures = _resolve_temperature_ladder(
        n_replicas,
        T_base,
        T_max,
        temperatures,
    )

    if verbose:
        print(f"Temperature ladder ({n_replicas} replicas):")
        for i, T in enumerate(temperatures):
            print(f"  Replica {i}: {T:.1f} K")
        print()

    # Platform
    platform_name = 'CUDA' if device == 'cuda' else 'CPU'
    platform = openmm.Platform.getPlatformByName(platform_name)

    # Initialize replicas
    simulations = []

    if verbose:
        print("Initializing replicas...")

    for i, temp in enumerate(temperatures):
        # Create ADP system with AMBER99SBILDN + OBC (matches GT)
        system, topology, positions, integrator = create_adp_system_tsf(
            temperature=temp, pdb_path=pdb_path
        )
        replica_seed = _replica_seed(seed, i)
        if replica_seed is not None:
            integrator.setRandomNumberSeed(replica_seed)

        sim = app.Simulation(topology, system, integrator, platform)
        sim.context.setPositions(positions)

        # Energy minimization
        if verbose:
            print(f"  Minimizing replica {i}...", end='')
        sim.minimizeEnergy()

        state = sim.context.getState(getEnergy=True)
        _record_explicit_energy_observations()
        E_init = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        if verbose:
            print(f" E = {E_init:.2f} kJ/mol")

        # Initialize velocities
        if replica_seed is None:
            sim.context.setVelocitiesToTemperature(temp * unit.kelvin)
        else:
            sim.context.setVelocitiesToTemperature(
                temp * unit.kelvin, replica_seed
            )

        simulations.append(sim)

    if verbose:
        total_ns = n_iterations * steps_per_iter * 2e-6
        n_samples = (
            (n_iterations - 1 - burn_in_iterations) // save_interval + 1
        )
        print()
        print(f"REMD settings:")
        print(f"  Iterations: {n_iterations}")
        print(f"  Steps/iter: {steps_per_iter} (= {steps_per_iter * 2e-3:.1f} ps)")
        print(f"  Burn-in iterations: {burn_in_iterations}")
        print(f"  Retained stride: {save_interval}")
        print(f"  Total: {total_ns:.1f} ns per replica")
        print(f"  Expected samples: {n_samples}")
        print()

    # Main REMD loop
    xyz_samples = []
    energies_list = []
    n_swaps = 0
    n_attempts = 0

    kB = 0.008314463  # kJ/(mol*K)

    pbar = tqdm(range(n_iterations), desc="OpenMM REMD", disable=not verbose)
    for iteration in pbar:
        # 1. Run MD
        for sim in simulations:
            sim.step(steps_per_iter)

        # 2. Get energies
        energies = []
        for sim in simulations:
            state = sim.context.getState(getEnergy=True)
            _record_explicit_energy_observations()
            energies.append(
                state.getPotentialEnergy().value_in_unit(
                    unit.kilojoules_per_mole
                )
            )

        # 3. Replica exchange (alternating even/odd)
        offset = iteration % 2
        swaps_to_perform = []

        for i in range(offset, n_replicas - 1, 2):
            E_i, E_j = energies[i], energies[i+1]
            T_i, T_j = temperatures[i], temperatures[i+1]

            beta_i = 1.0 / (kB * T_i)
            beta_j = 1.0 / (kB * T_j)
            delta = (beta_i - beta_j) * (E_i - E_j)

            n_attempts += 1
            if delta > 0 or rng.random() < np.exp(delta):
                n_swaps += 1
                swaps_to_perform.append((i, i+1))

        # Perform swaps
        if swaps_to_perform:
            swap_indices = set([idx for pair in swaps_to_perform for idx in pair])
            full_states = {
                i: simulations[i].context.getState(getPositions=True, getVelocities=True)
                for i in swap_indices
            }

            for i, j in swaps_to_perform:
                pos_i = full_states[i].getPositions()
                vel_i = full_states[i].getVelocities()
                pos_j = full_states[j].getPositions()
                vel_j = full_states[j].getVelocities()

                simulations[i].context.setPositions(pos_j)
                simulations[i].context.setVelocities(vel_j)
                simulations[j].context.setPositions(pos_i)
                simulations[j].context.setVelocities(vel_i)

                energies[i], energies[j] = energies[j], energies[i]

        # 4. Save from T=300K replica
        if (
            iteration >= burn_in_iterations
            and (iteration - burn_in_iterations) % save_interval == 0
        ):
            pos = simulations[0].context.getState(getPositions=True).getPositions(asNumpy=True)
            xyz_nm = pos.value_in_unit(unit.nanometer)  # [22, 3]
            xyz_samples.append(xyz_nm)
            energies_list.append(energies[0])

        # Update progress bar
        if iteration % 100 == 0:
            swap_rate = n_swaps / max(n_attempts, 1) * 100
            pbar.set_postfix({'E': f'{energies[0]:.1f}', 'swap': f'{swap_rate:.0f}%'})

    # Convert to tensors
    xyz_array = np.array(xyz_samples)  # [N, 22, 3]
    samples = torch.from_numpy(xyz_array).float().reshape(-1, 66)  # [N, 66]
    energies_tensor = torch.tensor(energies_list, dtype=torch.float32)

    swap_rate = n_swaps / max(n_attempts, 1) * 100
    if verbose:
        print()
        print(f"REMD complete:")
        print(f"  Samples: {len(samples)}")
        print(f"  Swap rate: {swap_rate:.1f}%")
        print(f"  Energy: {energies_tensor.mean():.2f} ± {energies_tensor.std():.2f} kJ/mol")

    # Build result dictionary
    result = {
        'samples': samples,
        'energies': energies_tensor,
        'temperatures': temperatures,
        'swap_rate': swap_rate,
        'method': 'openmm_native',
        'seed': seed,
        'burn_in_iterations': burn_in_iterations,
        'save_interval': save_interval,
        'explicit_potential_energy_observations': int(
            n_replicas * (n_iterations + 1)
        ),
        'target_energy_evaluation_convention': (
            OPENMM_TARGET_ENERGY_EVALUATION_CONVENTION
        ),
    }

    # Convert to Internal Coordinates if requested
    if return_ic:
        if verbose:
            print("  Converting to Internal Coordinates...")
        from msampler.geometry import InternalCoordinateGeometry
        ic_geo = InternalCoordinateGeometry(device='cpu')

        # Set reference frame from samples
        xyz_for_ref = torch.from_numpy(xyz_array).float()  # [N, 22, 3]
        ic_geo.set_reference_frame(xyz_for_ref[:100])  # Use first 100 for reference

        # Convert all samples to IC
        samples_ic, _ = ic_geo.cartesian_to_ic(xyz_for_ref)
        # bgflow IC transform may build an autograd graph even for plain tensors.
        # These samples are treated as data, so we must detach to avoid carrying
        # graphs into training through cached files (which can break backward).
        result['samples_ic'] = samples_ic.detach()  # [N, 60]
        if verbose:
            print(f"  IC samples shape: {samples_ic.shape}")

    # Save
    if save_path is not None:
        torch.save(result, save_path)
        if verbose:
            print(f"  Saved to: {save_path}")

    return result
