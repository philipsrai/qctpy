"""Wigner sampling of the vibrational ground state, or of a thermal ensemble.

The other normal-mode samplers put every mode on a fixed-energy orbit and pick a
random point on it. Wigner sampling instead draws (Q, P) from the Wigner function
of the quantum state, the closest quantum analogue of a phase-space distribution.

For a harmonic mode at temperature T (T = 0 is the ground state) it is a Gaussian
in both coordinate and momentum,

    W(Q, P) ~ exp[ -tanh(hbar omega / 2 k_B T) (P^2/mu + mu omega^2 Q^2) / (hbar omega) ],

so Q and P are drawn independently with

    sigma_Q^2 = hbar / (2 mu omega) * coth(hbar omega / 2 k_B T),
    sigma_P^2 = hbar mu omega / 2   * coth(hbar omega / 2 k_B T).

The mean energy per mode is (hbar omega / 2) coth(hbar omega / 2 k_B T), exactly the
quantum thermal value, and hbar omega / 2 (the ZPE) at T = 0. Unlike fixed-energy
sampling, the energy of each mode is an OUTCOME and varies from sample to sample. In
the ground state it follows an exponential distribution with mean ZPE, so a fraction
1 - 1/e = 63 % of modes start below their zero-point energy. Keep this in mind before
combining Wigner sampling with a zero-point-energy leakage correction.

Excited states (n > 0) are not offered: their Wigner functions are negative in part of
phase space and cannot be sampled as probabilities. Use fixed normal-mode sampling.

References: E. Wigner, Phys. Rev. 40, 749 (1932); M. Hillery, R. F. O'Connell,
M. O. Scully and E. P. Wigner, Phys. Rep. 106, 121 (1984).
"""

import numpy as np

from ..core import constants as c
from ..core import normal_modes as nm
from ..core import phase_space as ps


def width_factor(frequencies_cm1, temperature):
    """coth(hbar omega / 2 k_B T) for each mode; 1 at T = 0."""
    f = np.asarray(frequencies_cm1, dtype=float)
    if temperature < 0:
        raise ValueError("The temperature must be non-negative.")
    if temperature == 0:
        return np.ones_like(f)
    y = f * c.CM1_TO_HARTREE / (2.0 * c.BOLTZMANN_HARTREE_K * temperature)
    return 1.0 / np.tanh(y)


def mean_wigner_energy(frequencies_cm1, temperature=0.0):
    """Exact mean energy of each mode under the Wigner distribution, in Hartree."""
    quantum = np.asarray(frequencies_cm1, dtype=float) * c.CM1_TO_HARTREE
    return 0.5 * quantum * width_factor(frequencies_cm1, temperature)


def sample_wigner(coordinates, masses, hessian, temperature=0.0, n_samples=1, seed=None,
                  potential=None, symbols=None, linear=None):
    """
    Generate initial conditions from the Wigner distribution.

    Arguments
        coordinates   (N, 3) equilibrium geometry, Angstrom (must be a minimum)
        masses        (N,) amu
        hessian       (3N, 3N) Cartesian Hessian, Hartree/Bohr^2
        temperature   K; 0 (default) samples the vibrational ground state
        n_samples     number of initial conditions
        seed          integer for reproducible results, or a numpy Generator
        potential     optional energy(symbols, coordinates_angstrom) -> Hartree, used
                      only to report each sample's energy on the real surface
        symbols       element symbols, passed to the potential
        linear        True/False, or None to detect from the geometry

    Returns a dict with
        samples       list of dicts: coordinates (Angstrom), velocities (Angstrom/fs),
                      mode_energies_kjmol, vibrational_energy_kjmol, and with a
                      potential, energy_on_surface_kjmol
        modes, sampled_modes, temperature
        mean_energy_per_mode_kjmol   the exact Wigner (= quantum) average
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    coordinates = np.asarray(coordinates, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if potential is not None and symbols is None:
        raise ValueError("Reporting energies on the surface needs `symbols`.")

    mode_data = nm.compute_normal_modes(coordinates, masses, hessian, linear=linear)
    frequencies = mode_data["frequencies_cm1"]
    if np.any(frequencies <= 0):
        raise ValueError("Wigner sampling needs a minimum: the geometry has "
                         f"{int(np.sum(frequencies <= 0))} imaginary or zero frequencies.")
    indices = list(range(len(frequencies)))
    omega = frequencies * c.CM1_TO_OMEGA_AU
    mu = mode_data["reduced_masses"] * c.AMU_TO_AU
    factor = width_factor(frequencies, temperature)
    sigma_q = np.sqrt(factor / (2.0 * mu * omega))
    sigma_p = np.sqrt(factor * mu * omega / 2.0)
    v0 = float(potential(symbols, coordinates)) if potential is not None else None

    samples = []
    for _ in range(int(n_samples)):
        q = rng.normal(0.0, sigma_q)
        p = rng.normal(0.0, sigma_p)
        energies = p ** 2 / (2.0 * mu) + 0.5 * mu * omega ** 2 * q ** 2
        xyz, vel = ps.modes_to_cartesian(q, p, indices, mode_data, coordinates)
        sample = {"coordinates": xyz, "velocities": vel,
                  "mode_energies_kjmol": energies * c.HARTREE_TO_KJMOL,
                  "vibrational_energy_kjmol": float(energies.sum()) * c.HARTREE_TO_KJMOL}
        if potential is not None:
            e = float(potential(symbols, xyz)) - v0 + ps.kinetic_energy(masses, vel)
            sample["energy_on_surface_kjmol"] = e * c.HARTREE_TO_KJMOL
        samples.append(sample)

    return {
        "samples": samples,
        "modes": mode_data,
        "sampled_modes": indices,
        "temperature": float(temperature),
        "mean_energy_per_mode_kjmol": mean_wigner_energy(frequencies, temperature)
                                      * c.HARTREE_TO_KJMOL,
    }
