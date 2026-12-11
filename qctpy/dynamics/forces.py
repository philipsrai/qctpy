"""Energies and gradients for trajectories.

A force field is a function

    force_field(coordinates) -> (energy, gradient)

with coordinates in Angstrom, energy in Hartree and gradient in Hartree/Bohr
(N, 3). It is built here from a Python potential:

    energy(symbols, coordinates) -> float                        required
    gradient(symbols, coordinates) -> (N, 3) Hartree/Bohr        optional
    energy_and_gradient(symbols, coordinates) -> (float, (N, 3))  optional

energy_and_gradient is preferred when present, so that programs such as Gaussian
run one job per step. If the module offers no gradient at all, the gradient is
computed by central finite differences of the energy (6N energies per step).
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


def make_force_field(energy, symbols, gradient=None, step_bohr=1.0e-4,
                     energy_and_gradient=None):
    """Combine an energy function and an optional analytic gradient into a force field."""
    if energy_and_gradient is not None:
        def combined(coordinates):
            e, g = energy_and_gradient(symbols, coordinates)
            return float(e), np.asarray(g, dtype=float).reshape(-1, 3)
        return combined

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
    # ONE IMPORT, SO A PROGRAM WRAPPER IN THE FILE (E.G. GAUSSIAN) IS CREATED ONLY ONCE.
    module = pot.load_module(path)
    if not hasattr(module, "energy"):
        raise AttributeError(f"{path} defines no function named 'energy'.")
    return make_force_field(module.energy, symbols, getattr(module, "gradient", None),
                            energy_and_gradient=getattr(module, "energy_and_gradient", None))
