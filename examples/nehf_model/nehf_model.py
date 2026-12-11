"""Analytic model of the Ne...HF van der Waals complex, for examples and tests.

V = Morse(H-F) + Morse_vdW(Ne-H) + Morse_vdW(Ne-F) + K (1 + cos phi) exp(-(r_NeH - r0) / L)

phi is the F-H-Ne angle (180 degrees when linear). The model reproduces the
MN15/def2-TZVP numbers of Shu and Truhlar, J. Phys. Chem. A 128, 3625 (2024):
linear Ne...H-F with H-F 0.923 A and Ne-F 3.239 A, a dissociation energy of
0.018 eV, and harmonic frequencies of 61 (Ne-HF stretch), 79 (degenerate bend) and
about 4150 cm^-1 (H-F, ZPE 0.257 eV). The Ne-H term depends on the H position, so
the H-F vibration is coupled to the Ne motion and its zero-point energy can leak
into the van der Waals modes. The bend term fades as Ne leaves.

Atom order: F, H, Ne. Coordinates in Angstrom, energy in Hartree, gradient in
Hartree/Bohr.
"""

import numpy as np

EV = 1.0 / 27.211386245988
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903

HF = (590.0 / 2625.4996394799, 0.923, 2.2266)     # DEPTH (HARTREE), MINIMUM (A), RANGE (1/A)
NEH = (0.012 * EV, 2.316, 1.9678)
NEF = (0.006 * EV, 3.239, 1.9678)
BEND = (0.0097544 * EV, 2.316, 0.5)               # K (HARTREE), R0 (A), L (A)


def _morse(r, d, re, a):
    e = np.exp(-a * (r - re))
    return d * (1.0 - e) ** 2, 2.0 * d * a * e * (1.0 - e)


def energy_and_gradient(symbols, coordinates):
    x = np.asarray(coordinates, dtype=float)
    grad = np.zeros_like(x)
    total = 0.0
    for (i, j), params, shift in (((0, 1), HF, 0.0), ((2, 1), NEH, -NEH[0]), ((2, 0), NEF, -NEF[0])):
        vec = x[i] - x[j]
        r = np.linalg.norm(vec)
        v, dv = _morse(r, *params)
        total += v + shift
        grad[i] += dv * vec / r
        grad[j] -= dv * vec / r

    # BEND: K (1 + COS PHI) W(R_NEH), PHI THE ANGLE AT H BETWEEN H->F AND H->NE.
    k, r0, length = BEND
    a_vec, b_vec = x[0] - x[1], x[2] - x[1]
    ra, rb = np.linalg.norm(a_vec), np.linalg.norm(b_vec)
    cos_phi = np.dot(a_vec, b_vec) / (ra * rb)
    weight = np.exp(-(rb - r0) / length)
    total += k * (1.0 + cos_phi) * weight
    dcos_da = b_vec / (ra * rb) - cos_phi * a_vec / ra ** 2
    dcos_db = a_vec / (ra * rb) - cos_phi * b_vec / rb ** 2
    dweight_db = -weight / length * b_vec / rb
    g_a = k * weight * dcos_da
    g_b = k * weight * dcos_db + k * (1.0 + cos_phi) * dweight_db
    grad[0] += g_a
    grad[2] += g_b
    grad[1] -= g_a + g_b
    return float(total), grad / BOHR_PER_ANGSTROM       # HARTREE/ANGSTROM -> HARTREE/BOHR


def energy(symbols, coordinates):
    return energy_and_gradient(symbols, coordinates)[0]


def gradient(symbols, coordinates):
    return energy_and_gradient(symbols, coordinates)[1]


def equilibrium():
    return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.923], [0.0, 0.0, 3.239]])
