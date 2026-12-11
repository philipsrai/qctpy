"""Thermal (quantum-Boltzmann) normal-mode sampling.

Each normal mode is a quantum harmonic oscillator in equilibrium at temperature
T. Its vibrational quantum number follows the Boltzmann population

    P(n) = (1 - x) x^n,        x = exp(-hbar omega / k_B T),

a geometric distribution, drawn exactly by inverse transform sampling:

    n = floor( ln R / ln x ),   R ~ U(0, 1].

Check: P(n >= k) = P(R <= x^k) = x^k, as required. Every mode keeps its
zero-point energy, E = (n + 1/2) hbar omega, and the mean energy per mode is

    <E> = hbar omega ( 1/2 + 1 / (exp(hbar omega / k_B T) - 1) ).

Once the quanta are drawn, the molecule is placed on those energies exactly as in
fixed normal-mode sampling: harmonic, or anharmonic state-selected when a
potential is given. Unlike the microcanonical and fixed-quanta methods, the total
vibrational energy differs from sample to sample.
"""

import numpy as np

from ..core import constants as c
from ..core import normal_modes as nm
from ..core import phase_space as ps
from .fixed_normal_mode import MODE_ORDERS, _method_name, place_on_energies, quanta_to_energies


def boltzmann_ratio(frequencies_cm1, temperature):
    """x = exp(-hbar omega / k_B T) for each mode; 0 at T = 0."""
    f = np.asarray(frequencies_cm1, dtype=float)
    if temperature < 0:
        raise ValueError("The temperature must be non-negative.")
    if np.any(f <= 0):
        raise ValueError("Thermal populations need positive frequencies.")
    if temperature == 0:
        return np.zeros_like(f)
    return np.exp(-f * c.CM1_TO_HARTREE / (c.BOLTZMANN_HARTREE_K * temperature))


def sample_quanta(frequencies_cm1, temperature, rng):
    """One Boltzmann-distributed quantum number per mode (exact geometric draw)."""
    x = boltzmann_ratio(frequencies_cm1, temperature)
    quanta = np.zeros(len(x), dtype=int)
    for i, xi in enumerate(x):
        if xi > 0.0:
            # 1 - RANDOM() LIES IN (0, 1], SO THE LOGARITHM IS FINITE.
            quanta[i] = int(np.floor(np.log(1.0 - rng.random()) / np.log(xi)))
    return quanta


def mean_thermal_energy(frequencies_cm1, temperature):
    """Exact quantum mean energy of each harmonic mode at temperature T, in Hartree."""
    quantum = np.asarray(frequencies_cm1, dtype=float) * c.CM1_TO_HARTREE
    x = boltzmann_ratio(frequencies_cm1, temperature)
    return quantum * (0.5 + x / (1.0 - x))


def sample_thermal(coordinates, masses, hessian, temperature, n_samples=1, seed=None,
                   potential=None, symbols=None, linear=None, mode_order="random"):
    """
    Generate thermally populated vibrational initial conditions.

    Arguments
        coordinates   (N, 3) equilibrium geometry, Angstrom
        masses        (N,) amu
        hessian       (3N, 3N) Cartesian Hessian, Hartree/Bohr^2
        temperature   vibrational temperature in K (0 gives the ground state)
        n_samples     number of initial conditions
        seed          integer for reproducible results, or a numpy Generator
        potential     energy(symbols, coordinates_angstrom) -> Hartree. If given,
                      the anharmonic state-selected scheme places each sample.
        symbols       element symbols, passed to the potential
        linear        True/False, or None to detect from the geometry

    Returns a dict with
        samples       list of dicts: coordinates (Angstrom), velocities (Angstrom/fs),
                      quanta, mode_energies_kjmol, vibrational_energy_kjmol, and for the
                      anharmonic scheme energy_on_surface_kjmol and n_shrinks
        modes, sampled_modes, temperature, method
        mean_energy_per_mode_kjmol   the exact thermal average, for comparison
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    coordinates = np.asarray(coordinates, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if potential is not None and symbols is None:
        raise ValueError("The anharmonic scheme needs `symbols` to call the potential.")
    if mode_order not in MODE_ORDERS:
        raise ValueError(f"mode_order must be one of {MODE_ORDERS}.")

    mode_data = nm.compute_normal_modes(coordinates, masses, hessian, linear=linear)
    indices = ps.real_mode_indices(mode_data["frequencies_cm1"])
    freqs = mode_data["frequencies_cm1"][indices]

    samples = []
    for _ in range(int(n_samples)):
        quanta = sample_quanta(freqs, temperature, rng)
        energies = quanta_to_energies(quanta, freqs)
        xyz, vel, extra = place_on_energies(energies, indices, mode_data, coordinates, masses,
                                            rng, potential=potential, symbols=symbols,
                                            mode_order=mode_order)
        samples.append({"coordinates": xyz, "velocities": vel, "quanta": quanta,
                        "mode_energies_kjmol": energies * c.HARTREE_TO_KJMOL,
                        "vibrational_energy_kjmol": float(energies.sum()) * c.HARTREE_TO_KJMOL,
                        **extra})

    return {
        "samples": samples,
        "modes": mode_data,
        "sampled_modes": indices,
        "temperature": float(temperature),
        "mean_energy_per_mode_kjmol": mean_thermal_energy(freqs, temperature) * c.HARTREE_TO_KJMOL,
        "method": _method_name(potential, mode_order),
    }
