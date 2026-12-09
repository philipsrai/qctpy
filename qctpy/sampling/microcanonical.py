"""Microcanonical normal-mode sampling.

A fixed total vibrational energy E is shared among the s real normal modes so
that every partition (E_1, ..., E_s) with sum E_i = E is equally likely. For
classical harmonic oscillators the density of states of each mode is constant,
so this uniform distribution on the energy simplex IS the microcanonical
ensemble. Each mode is then placed at a random phase of its orbit.

Partition (Hase & Buckowski, Chem. Phys. Lett. 74, 284 (1980)):

    E_rem = E
    for i = 1 .. s-1:   E_i = E_rem (1 - R_i^(1/(s-i))),   E_rem -= E_i
    E_s = E_rem

Each fraction of the remaining energy follows Beta(1, s-i), which is what a
uniform point on the simplex requires. Consequently every mode's share E_i/E
follows Beta(1, s-1): mean 1/s, variance (s-1)/(s^2 (s+1)).

The harmonic energy of every sample equals E exactly. On the real (anharmonic)
surface it will differ, as in any normal-mode sampling. Overall rotation is not
added here; the sampled velocities carry no net linear momentum and only the
small angular momentum that finite-amplitude vibration produces.
"""

import numpy as np

from ..core import constants as c
from ..core import normal_modes as nm
from ..core import phase_space as ps


def partition_energy(total_energy, n_modes, rng):
    """Split `total_energy` among `n_modes` modes uniformly over the simplex."""
    if n_modes < 1:
        raise ValueError("n_modes must be at least 1.")
    if total_energy < 0:
        raise ValueError("The total energy must be non-negative.")
    energies = np.empty(n_modes)
    remaining = total_energy
    for i in range(n_modes - 1):
        share = remaining * (1.0 - rng.random() ** (1.0 / (n_modes - 1 - i)))
        energies[i] = share
        remaining -= share
    energies[-1] = remaining
    return energies


def sample_microcanonical(coordinates, masses, hessian, total_energy, unit="kjmol",
                          n_samples=1, seed=None, linear=None):
    """
    Generate microcanonical initial conditions.

    Arguments
        coordinates   (N, 3) equilibrium geometry, Angstrom
        masses        (N,) amu
        hessian       (3N, 3N) Cartesian Hessian, Hartree/Bohr^2
        total_energy  vibrational energy to distribute (includes no automatic ZPE)
        unit          'kjmol' (default), 'kcalmol', 'ev', 'cm-1' or 'hartree'
        n_samples     number of initial conditions
        seed          integer for reproducible results, or a numpy Generator
        linear        True/False, or None to detect from the geometry

    Returns a dict with
        samples       list of dicts: coordinates (Angstrom), velocities
                      (Angstrom/fs), mode_energies_kjmol, vibrational_energy_kjmol
        modes         the normal-mode analysis (frequencies, vectors, reduced masses)
        sampled_modes indices of the modes that received energy
        total_energy_kjmol
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    coordinates = np.asarray(coordinates, dtype=float)
    masses = np.asarray(masses, dtype=float)
    energy = c.to_hartree(float(total_energy), unit)

    mode_data = nm.compute_normal_modes(coordinates, masses, hessian, linear=linear)
    indices = ps.real_mode_indices(mode_data["frequencies_cm1"])
    freqs = mode_data["frequencies_cm1"]
    mu = mode_data["reduced_masses"]

    samples = []
    for _ in range(int(n_samples)):
        energies = partition_energy(energy, len(indices), rng)
        phases = [ps.sample_mode_phase(e, freqs[k], mu[k], rng)
                  for e, k in zip(energies, indices)]
        q, p = np.array(phases).T
        xyz, vel = ps.modes_to_cartesian(q, p, indices, mode_data, coordinates)
        samples.append({
            "coordinates": xyz,
            "velocities": vel,
            "mode_energies_kjmol": energies * c.HARTREE_TO_KJMOL,
            "vibrational_energy_kjmol": energy * c.HARTREE_TO_KJMOL,
        })

    return {
        "samples": samples,
        "modes": mode_data,
        "sampled_modes": indices,
        "total_energy_kjmol": energy * c.HARTREE_TO_KJMOL,
    }
