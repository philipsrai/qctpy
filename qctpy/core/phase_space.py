"""Turning per-mode energies into Cartesian coordinates and velocities.

Every normal-mode sampling method differs only in how much energy it gives each
mode. Once the energies are chosen, each mode is placed at a uniformly random
phase of its classical harmonic orbit,

    Q = sqrt(2E / (mu omega^2)) cos(theta),     P = -sqrt(2 E mu) sin(theta),

which satisfies P^2/(2 mu) + mu omega^2 Q^2 / 2 = E exactly. The Cartesian
displacement is Q c_k and the velocity (P / mu) c_k, summed over modes.
"""

import numpy as np

from . import constants as c


def real_mode_indices(frequencies_cm1):
    """Indices of modes with a positive frequency. Imaginary modes cannot be sampled."""
    indices = [i for i, f in enumerate(frequencies_cm1) if f > 0.0]
    if not indices:
        raise RuntimeError("No real vibrational modes to sample.")
    return indices


def sample_mode_phase(energy, frequency_cm1, reduced_mass_amu, rng):
    """(Q, P) in atomic units for one harmonic mode with energy `energy` (Hartree), at a random phase."""
    omega = frequency_cm1 * c.CM1_TO_OMEGA_AU
    mu = reduced_mass_amu * c.AMU_TO_AU
    theta = 2.0 * np.pi * rng.random()
    q = np.sqrt(2.0 * energy / (mu * omega ** 2)) * np.cos(theta)
    p = -np.sqrt(2.0 * energy * mu) * np.sin(theta)
    return q, p


def modes_to_cartesian(q, p, indices, mode_data, equilibrium):
    """
    Superpose normal-coordinate displacements and momenta onto the equilibrium geometry.

    q, p      normal coordinates and momenta (atomic units), one per entry of `indices`
    Returns (coordinates in Angstrom, velocities in Angstrom/fs).
    """
    modes = mode_data["modes"]
    mu = mode_data["reduced_masses"] * c.AMU_TO_AU
    displacement = np.zeros_like(equilibrium, dtype=float)
    velocity = np.zeros_like(equilibrium, dtype=float)
    for qk, pk, k in zip(q, p, indices):
        displacement += qk * modes[k]
        velocity += (pk / mu[k]) * modes[k]
    return (equilibrium + displacement * c.BOHR_TO_ANGSTROM,
            velocity * c.AU_VELOCITY_TO_ANGSTROM_FS)


def harmonic_energy(coordinates, equilibrium, masses, velocities, hessian):
    """
    Harmonic vibrational energy in Hartree, from the Cartesian Hessian:

        E = (1/2) dx^T H dx + (1/2) sum_i m_i v_i^2

    Independent of the normal-mode construction, so it is used to verify samples.
    """
    dx = ((np.asarray(coordinates) - np.asarray(equilibrium)) * c.ANGSTROM_TO_BOHR).ravel()
    v = np.asarray(velocities) * c.ANGSTROM_FS_TO_AU_VELOCITY
    m = np.asarray(masses) * c.AMU_TO_AU
    return 0.5 * dx @ hessian @ dx + 0.5 * np.sum(m[:, None] * v ** 2)


def kinetic_energy(masses, velocities):
    """Kinetic energy in Hartree (masses in amu, velocities in Angstrom/fs)."""
    v = np.asarray(velocities) * c.ANGSTROM_FS_TO_AU_VELOCITY
    return 0.5 * np.sum(np.asarray(masses)[:, None] * c.AMU_TO_AU * v ** 2)


def linear_momentum(masses, velocities):
    """Total linear momentum in amu Angstrom/fs."""
    return np.asarray(masses) @ np.asarray(velocities)


def angular_momentum(coordinates, masses, velocities):
    """Total angular momentum about the centre of mass, in atomic units (hbar = 1)."""
    masses = np.asarray(masses, dtype=float)
    r = (coordinates - masses @ coordinates / masses.sum()) * c.ANGSTROM_TO_BOHR
    v = np.asarray(velocities) * c.ANGSTROM_FS_TO_AU_VELOCITY
    return np.sum(masses[:, None] * c.AMU_TO_AU * np.cross(r, v), axis=0)


def normal_coordinates(coordinates, velocities, equilibrium, masses, mode_data):
    """
    Project a geometry and velocities onto the normal modes.

    Inverse of modes_to_cartesian: returns arrays (Q, P) in atomic units, one entry
    per mode, with Q the normal coordinate and P = mu Qdot its momentum. Exact for
    displacements made of normal modes; otherwise the mass-weighted projection.
    """
    m = np.repeat(np.asarray(masses, dtype=float) * c.AMU_TO_AU, 3)
    dx = ((np.asarray(coordinates) - np.asarray(equilibrium)) * c.ANGSTROM_TO_BOHR).ravel()
    v = (np.asarray(velocities) * c.ANGSTROM_FS_TO_AU_VELOCITY).ravel()
    q, p = [], []
    for ck, mu in zip(mode_data["modes"], mode_data["reduced_masses"] * c.AMU_TO_AU):
        u = ck.ravel()
        q.append(np.sum(m * dx * u) / mu)
        p.append(np.sum(m * v * u))
    return np.array(q), np.array(p)


def random_rotation(rng):
    """Uniformly random 3 x 3 rotation matrix (QR of a Gaussian matrix, sign-fixed)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q
