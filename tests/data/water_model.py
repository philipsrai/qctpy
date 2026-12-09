"""Anharmonic model potential for water, for examples and tests.

V = sum over the two O-H bonds of a Morse term  D (1 - exp(-a (r - r_e)))^2
  + a harmonic bend  (1/2) k_theta (theta - theta_e)^2

Atom order: O, H, H. Coordinates in Angstrom, energy in Hartree.
The parameters give harmonic frequencies near those of real water, while the
Morse stretches dissociate, so excited stretches feel strong anharmonicity.
"""

import numpy as np

D_E = 0.1870                      # HARTREE, O-H DISSOCIATION ENERGY
A_MORSE = 2.28                    # 1/ANGSTROM
R_E = 0.9578                      # ANGSTROM
K_THETA = 0.160                   # HARTREE / RAD^2
THETA_E = np.radians(104.48)


def energy(symbols, coordinates):
    x = np.asarray(coordinates, dtype=float)
    b1, b2 = x[1] - x[0], x[2] - x[0]
    r1, r2 = np.linalg.norm(b1), np.linalg.norm(b2)
    theta = np.arccos(np.clip(np.dot(b1, b2) / (r1 * r2), -1.0, 1.0))
    morse = D_E * ((1 - np.exp(-A_MORSE * (r1 - R_E))) ** 2 + (1 - np.exp(-A_MORSE * (r2 - R_E))) ** 2)
    return morse + 0.5 * K_THETA * (theta - THETA_E) ** 2


def equilibrium():
    """Equilibrium geometry of the model, in Angstrom."""
    half = THETA_E / 2
    return np.array([[0.0, 0.0, 0.0],
                     [0.0, R_E * np.sin(half), R_E * np.cos(half)],
                     [0.0, -R_E * np.sin(half), R_E * np.cos(half)]])
