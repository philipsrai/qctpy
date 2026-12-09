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
