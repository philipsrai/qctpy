"""Morse potential for HF, for examples and tests.

V = D (1 - exp(-a (r - r_e)))^2, with spectroscopic-quality parameters.
Energy in Hartree from coordinates in Angstrom (atom order H, F).
"""

import numpy as np

D_E_KJMOL = 590.0          # DISSOCIATION ENERGY FROM THE MINIMUM
R_E = 0.9168               # ANGSTROM
A_MORSE = 2.2266           # 1/ANGSTROM
HARTREE_PER_KJMOL = 1.0 / 2625.4996394799


def energy(symbols, coordinates):
    x = np.asarray(coordinates, dtype=float)
    r = np.linalg.norm(x[1] - x[0])
    return D_E_KJMOL * HARTREE_PER_KJMOL * (1.0 - np.exp(-A_MORSE * (r - R_E))) ** 2
