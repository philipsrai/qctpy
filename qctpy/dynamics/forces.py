"""Energies and gradients for trajectories.

A force field is a function

    force_field(coordinates) -> (energy, gradient)

with coordinates in Angstrom, energy in Hartree and gradient in Hartree/Bohr
(N, 3). It is built here from a Python potential:

    energy(symbols, coordinates) -> float                        required
    gradient(symbols, coordinates) -> (N, 3) Hartree/Bohr        optional

If the potential module has no gradient function, the gradient is computed by
central finite differences of the energy (6N energy evaluations per step).
"""

import numpy as np

from ..core import constants as c
from ..core import potential as pot


def numerical_gradient(energy, symbols, coordinates, step_bohr=1.0e-4):
    """Gradient in Hartree/Bohr by central differences, O(h^2)."""
    x0 = np.asarray(coordinates, dtype=float) * c.ANGSTROM_TO_BOHR
    gradient = np.zeros_like(x0)
    for index in np.ndindex(x0.shape):
        x = x0.copy()
        x[index] += step_bohr
        e_plus = float(energy(symbols, x * c.BOHR_TO_ANGSTROM))
        x[index] -= 2.0 * step_bohr
        e_minus = float(energy(symbols, x * c.BOHR_TO_ANGSTROM))
        gradient[index] = (e_plus - e_minus) / (2.0 * step_bohr)
    return gradient


def make_force_field(energy, symbols, gradient=None, step_bohr=1.0e-4):
    """Combine an energy function and an optional analytic gradient into a force field."""
    def force_field(coordinates):
        e = float(energy(symbols, coordinates))
        if gradient is not None:
            g = np.asarray(gradient(symbols, coordinates), dtype=float).reshape(-1, 3)
        else:
            g = numerical_gradient(energy, symbols, coordinates, step_bohr)
        return e, g
    return force_field


def force_field_from_file(path, symbols):
    """Force field from a Python file defining energy() and, optionally, gradient()."""
    energy = pot.load_potential(path)
    try:
        gradient = pot.load_potential(path, function="gradient")
    except AttributeError:
        gradient = None
    return make_force_field(energy, symbols, gradient)
