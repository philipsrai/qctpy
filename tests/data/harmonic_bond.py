"""Harmonic bond between two atoms, with an analytic gradient. For tests."""

import numpy as np

K = 0.35            # HARTREE / BOHR^2
R0 = 1.4            # BOHR
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
CALLS = {"energy": 0, "gradient": 0}


def energy(symbols, coordinates):
    CALLS["energy"] += 1
    r = np.linalg.norm(np.asarray(coordinates)[1] - np.asarray(coordinates)[0]) * BOHR_PER_ANGSTROM
    return 0.5 * K * (r - R0) ** 2


def gradient(symbols, coordinates):
    CALLS["gradient"] += 1
    x = np.asarray(coordinates, dtype=float) * BOHR_PER_ANGSTROM
    d = x[1] - x[0]
    r = np.linalg.norm(d)
    g1 = K * (r - R0) * d / r
    return np.array([-g1, g1])
