"""Harmonic normal-mode analysis from a Cartesian Hessian.

Steps:
    1. Mass-weight the Hessian:  H_mw = M^(-1/2) H M^(-1/2).
    2. Project out overall translation and rotation (5 modes for a linear
       molecule, 6 otherwise), built explicitly from the geometry.
    3. Diagonalise. Eigenvalues are omega^2; eigenvectors are mass-weighted modes.
    4. Convert each eigenvector to a unit Cartesian displacement vector c_k and
       its reduced mass mu_k, such that a displacement x = Q c_k has kinetic
       energy (1/2) mu_k Qdot^2 and potential energy (1/2) mu_k omega_k^2 Q^2.

Negative frequencies denote imaginary modes (Gaussian's sign convention).
"""

import numpy as np

from . import constants as c


def center_of_mass(coordinates, masses):
    """Centre of mass, in the units of `coordinates`."""
    return masses @ coordinates / masses.sum()


def is_linear(coordinates, tolerance_deg=5.0):
    """True if all atoms lie on one line within `tolerance_deg`."""
    coordinates = np.asarray(coordinates, dtype=float)
    if len(coordinates) <= 2:
        return True
    reference = None
    for r in coordinates[1:] - coordinates[0]:
        norm = np.linalg.norm(r)
        if norm < 1e-8:
            continue
        if reference is None:
            reference = r / norm
            continue
        cos_angle = min(1.0, abs(float(np.dot(r / norm, reference))))
        if np.degrees(np.arccos(cos_angle)) > tolerance_deg:
            return False
    return True


def trivial_vectors(coordinates, masses, linear):
    """Orthonormal mass-weighted translation and rotation vectors (5 if linear, else 6)."""
    n_atoms = len(masses)
    sqrt_m = np.sqrt(masses * c.AMU_TO_AU)
    r = coordinates - center_of_mass(coordinates, masses)

    raw = []
    for axis in np.eye(3):
        raw.append((np.tile(axis, (n_atoms, 1)) * sqrt_m[:, None]).ravel())
    for axis in np.eye(3):
        raw.append((np.cross(axis, r) * sqrt_m[:, None]).ravel())

    # GRAM-SCHMIDT. FOR A LINEAR MOLECULE THE ROTATION ABOUT THE AXIS IS A ZERO
    # VECTOR AND DROPS OUT HERE.
    basis = []
    for v in raw:
        for b in basis:
            v = v - np.dot(v, b) * b
        norm = np.linalg.norm(v)
        if norm > 1e-8 * max(1.0, np.linalg.norm(sqrt_m)):
            basis.append(v / norm)

    expected = 5 if linear else 6
    if len(basis) != expected:
        raise RuntimeError(f"Built {len(basis)} translation/rotation vectors, expected "
                           f"{expected} for a {'linear' if linear else 'non-linear'} "
                           "molecule. Check the geometry or pass linear= explicitly.")
    return basis


def compute_normal_modes(coordinates, masses, hessian, linear=None):
    """
    Harmonic normal modes.

    Arguments
        coordinates  (N, 3) Angstrom, ideally a stationary point
        masses       (N,) amu
        hessian      (3N, 3N) Hartree/Bohr^2
        linear       True/False, or None to detect from the geometry

    Returns a dict with
        frequencies_cm1   (n_modes,) ascending; negative = imaginary
        modes             (n_modes, N, 3) unit Cartesian displacement vectors c_k
        reduced_masses    (n_modes,) amu
        linear            bool
    """
    coordinates = np.asarray(coordinates, dtype=float)
    masses = np.asarray(masses, dtype=float)
    hessian = np.asarray(hessian, dtype=float)
    n_atoms = len(masses)
    if hessian.shape != (3 * n_atoms, 3 * n_atoms):
        raise ValueError(f"Hessian shape {hessian.shape} does not match {n_atoms} atoms.")
    if linear is None:
        linear = is_linear(coordinates)

    m_au = np.repeat(masses * c.AMU_TO_AU, 3)
    h_mw = hessian / np.sqrt(np.outer(m_au, m_au))
    h_mw = 0.5 * (h_mw + h_mw.T)

    projector = np.eye(3 * n_atoms)
    for v in trivial_vectors(coordinates, masses, linear):
        projector -= np.outer(v, v)
    h_proj = projector @ h_mw @ projector

    eigenvalues, eigenvectors = np.linalg.eigh(0.5 * (h_proj + h_proj.T))

    # THE PROJECTED-OUT DIRECTIONS ARE EXACT ZEROS: DROP THE n_trivial SMALLEST |LAMBDA|.
    n_trivial = 5 if linear else 6
    keep = np.sort(np.argsort(np.abs(eigenvalues))[n_trivial:])
    keep = keep[np.argsort(eigenvalues[keep])]

    frequencies, modes, reduced_masses = [], [], []
    for k in keep:
        lam = eigenvalues[k]
        frequencies.append(np.sign(lam) * np.sqrt(abs(lam)) / c.CM1_TO_OMEGA_AU)
        cartesian = eigenvectors[:, k] / np.sqrt(m_au)
        norm = np.linalg.norm(cartesian)
        # WITH A UNIT MASS-WEIGHTED EIGENVECTOR, MU = 1 / |CARTESIAN VECTOR|^2.
        reduced_masses.append(c.AU_TO_AMU / norm ** 2)
        modes.append((cartesian / norm).reshape(n_atoms, 3))

    return {
        "frequencies_cm1": np.array(frequencies),
        "modes": np.array(modes),
        "reduced_masses": np.array(reduced_masses),
        "linear": bool(linear),
    }


def zero_point_energy(frequencies_cm1):
    """Harmonic zero-point energy in Hartree, summed over real modes."""
    f = np.asarray(frequencies_cm1, dtype=float)
    return 0.5 * f[f > 0].sum() * c.CM1_TO_HARTREE
