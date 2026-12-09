"""Thermal rotational sampling, added on top of any vibrational sample.

THE ROTATIONAL STATE
    A classical rigid rotor has E_rot = sum_k L_k^2 / (2 I_k) in its principal-axis
    frame, so the Boltzmann distribution factorises into independent Gaussians,

        L_k ~ Normal(0, sqrt(I_k k_B T)),

    one per principal axis. This is exact for an asymmetric top; no symmetric-top
    approximation or choice of a "unique" axis is needed. On average
    <E_rot> = (3/2) k_B T for a non-linear molecule and k_B T for a linear one.

LINEAR MOLECULES
    Whether a molecule is linear is decided from its EQUILIBRIUM geometry. A sampled
    geometry of a linear molecule is usually slightly bent by its bending vibration,
    which gives a small but non-zero moment about the molecular axis; treating that
    as a third rotational degree of freedom would add a spurious spin and k_B T / 2 of
    energy. For a linear molecule the angular momentum along the axis of smallest
    moment is therefore always zero.

REMOVING THE VIBRATIONAL ANGULAR MOMENTUM
    At finite amplitude, a superposition of normal modes carries a small angular
    momentum L_vib. It is removed by subtracting the rigid rotation omega x r with
    I omega = L_vib, which changes L by exactly -L_vib. The velocities are then
    rescaled to their original kinetic energy; scaling keeps L = 0, and the geometry,
    hence the potential energy, is untouched. The vibrational energy is therefore
    preserved exactly on any surface, harmonic or real.

    With L_vib = 0 the cross term between vibration and rotation vanishes,
    sum_i m_i v_vib,i . (omega_rot x r_i) = omega_rot . L_vib = 0, so the total energy
    is exactly E_vib + E_rot and the total angular momentum is exactly the sampled one.
"""

import numpy as np

from ..core import constants as c
from ..core import normal_modes as nm
from ..core import phase_space as ps


def inertia_tensor(coordinates, masses):
    """Inertia tensor about the centre of mass, atomic units, and the COM-relative positions in Bohr."""
    masses = np.asarray(masses, dtype=float)
    r = (np.asarray(coordinates) - nm.center_of_mass(np.asarray(coordinates), masses)) * c.ANGSTROM_TO_BOHR
    m = masses * c.AMU_TO_AU
    tensor = np.einsum("i,ij,ij->", m, r, r) * np.eye(3) - np.einsum("i,ij,ik->jk", m, r, r)
    return tensor, r


def _rigid_velocities(omega, r):
    """Velocities omega x r, converted from atomic units to Angstrom/fs."""
    return np.cross(omega, r) * c.AU_VELOCITY_TO_ANGSTROM_FS


def remove_angular_momentum(coordinates, masses, velocities, linear=False):
    """
    Remove the overall angular momentum and restore the kinetic energy.

    Returns new velocities (Angstrom/fs) with zero angular momentum about the centre
    of mass, the same kinetic energy and the same (zero) linear momentum. For a
    linear molecule only the components perpendicular to the molecular axis are
    removed: the axial component is the vibrational angular momentum of the
    degenerate bend, not overall rotation. It is kept up to the final
    kinetic-energy rescaling, which changes it by the same small factor
    (typically 0.05 %, at most about 0.5 % for a strongly excited bend).
    """
    velocities = np.asarray(velocities, dtype=float)
    kinetic = ps.kinetic_energy(masses, velocities)
    tensor, r = inertia_tensor(coordinates, masses)
    angular = ps.angular_momentum(coordinates, masses, velocities)
    moments, axes = np.linalg.eigh(tensor)
    angular_pa = axes.T @ angular
    if linear:
        angular_pa[0] = 0.0
    # SOLVE I OMEGA = L IN THE PRINCIPAL FRAME, SKIPPING AXES WITH NO MOMENT OR NO L.
    omega_pa = np.zeros(3)
    keep = (np.abs(angular_pa) > 0.0) & (moments > 1e-12 * max(moments.max(), 1e-300))
    omega_pa[keep] = angular_pa[keep] / moments[keep]
    omega = axes @ omega_pa
    corrected = velocities - _rigid_velocities(omega, r)
    remaining = ps.kinetic_energy(masses, corrected)
    if remaining > 0.0 and kinetic > 0.0:
        corrected *= np.sqrt(kinetic / remaining)
    return corrected


def sample_angular_momentum(moments, temperature, rng, linear=False):
    """
    Thermal angular momentum in the principal-axis frame, atomic units.

    moments  principal moments of inertia in atomic units, ascending
    linear   if True, the component along the smallest moment is zero
    """
    if temperature < 0:
        raise ValueError("The rotational temperature must be non-negative.")
    kt = c.BOLTZMANN_HARTREE_K * temperature
    sigma = np.sqrt(np.clip(moments, 0.0, None) * kt)
    angular = rng.normal(0.0, 1.0, 3) * sigma
    if linear:
        angular[0] = 0.0
    return angular


def add_rotation(sample, masses, temperature, rng, linear, remove_vibrational_l=True):
    """
    Return a copy of `sample` with thermal rotation added.

    sample    dict with 'coordinates' (Angstrom) and 'velocities' (Angstrom/fs)
    linear    whether the molecule is linear at equilibrium
    The copy gains rotational_energy_kjmol and angular_momentum_au (lab frame).
    """
    coordinates = np.asarray(sample["coordinates"], dtype=float)
    velocities = np.asarray(sample["velocities"], dtype=float)
    if remove_vibrational_l:
        velocities = remove_angular_momentum(coordinates, masses, velocities, linear=linear)

    tensor, r = inertia_tensor(coordinates, masses)
    moments, axes = np.linalg.eigh(tensor)
    angular_pa = sample_angular_momentum(moments, temperature, rng, linear=linear)

    omega_pa = np.zeros(3)
    keep = np.abs(angular_pa) > 0.0
    omega_pa[keep] = angular_pa[keep] / moments[keep]
    omega = axes @ omega_pa
    energy = 0.5 * float(np.sum(angular_pa[keep] ** 2 / moments[keep]))

    out = dict(sample)
    out["velocities"] = velocities + _rigid_velocities(omega, r)
    out["rotational_energy_kjmol"] = energy * c.HARTREE_TO_KJMOL
    out["angular_momentum_au"] = axes @ angular_pa
    return out


def sample_rotation(samples, masses, temperature, seed=None, linear=None,
                    equilibrium=None, remove_vibrational_l=True):
    """
    Add thermal rotation to a list of samples from any vibrational sampler.

    Arguments
        samples       list of dicts with 'coordinates' and 'velocities', e.g.
                      result["samples"] from sample_microcanonical, sample_thermal, ...
        masses        (N,) amu
        temperature   rotational temperature in K
        seed          integer for reproducible results, or a numpy Generator
        linear        True/False. If None it is decided from `equilibrium`, which is
                      then required: never from the vibrationally displaced geometry.
        equilibrium   (N, 3) equilibrium geometry in Angstrom
        remove_vibrational_l   zero the vibrational angular momentum first (default True)

    Returns a new list of samples with rotation added.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    masses = np.asarray(masses, dtype=float)
    if linear is None:
        if equilibrium is None:
            raise ValueError("Give `linear` or the `equilibrium` geometry to decide it.")
        linear = nm.is_linear(np.asarray(equilibrium, dtype=float))
    return [add_rotation(s, masses, temperature, rng, linear, remove_vibrational_l)
            for s in samples]


def mean_rotational_energy(temperature, linear):
    """Classical mean rotational energy, k_B T (linear) or 3/2 k_B T, in kJ/mol."""
    return (1.0 if linear else 1.5) * c.BOLTZMANN_HARTREE_K * temperature * c.HARTREE_TO_KJMOL
