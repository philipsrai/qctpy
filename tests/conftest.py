import pathlib

import numpy as np
import pytest

from qctpy.core import io

DATA = pathlib.Path(__file__).parent / "data"


@pytest.fixture
def water():
    """Water test system: geometry, isotope masses and Hessian from a Gaussian .fchk."""
    return io.read_fchk(DATA / "water.fchk")


def diatomic_hessian(k):
    """Cartesian Hessian of V = k/2 (z2 - z1)^2 for two atoms on the z axis."""
    h = np.zeros((6, 6))
    h[2, 2] = h[5, 5] = k
    h[2, 5] = h[5, 2] = -k
    return h


def block_rotation(rotation, n_atoms):
    """3N x 3N matrix applying the same 3 x 3 rotation to every atom."""
    return np.kron(np.eye(n_atoms), rotation)


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def linear_triatomic():
    """Symmetric linear O=C=O model: equilibrium geometry, masses and Hessian (stretch and bend)."""
    masses = np.array([15.99491461957, 12.0, 15.99491461957])
    coords = np.array([[0, 0, -1.16], [0, 0, 0], [0, 0, 1.16]])
    k_stretch, k_bend = 1.0, 0.05
    h = np.zeros((9, 9))
    for a, b in ((0, 1), (1, 2)):
        i, j = 3 * a + 2, 3 * b + 2
        h[i, i] += k_stretch
        h[j, j] += k_stretch
        h[i, j] -= k_stretch
        h[j, i] -= k_stretch
    for axis in (0, 1):
        d = np.zeros(9)
        d[axis], d[3 + axis], d[6 + axis] = 1.0, -2.0, 1.0
        h += k_bend * np.outer(d, d)
    return coords, masses, h
