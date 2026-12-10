"""Python potential-energy surfaces.

A potential is any Python function

    energy(symbols, coordinates) -> float

taking a list of element symbols and an (N, 3) array of coordinates in
Angstrom, and returning the potential energy in Hartree. It can wrap an analytic
or fitted surface, a machine-learned model, or an electronic-structure program.

load_potential() reads such a function from a .py file, and numerical_hessian()
builds the Cartesian Hessian from energies alone, so a molecule can be sampled
from an .xyz file and a potential without any Gaussian calculation.
"""

import importlib.util
import pathlib

import numpy as np

from . import constants as c


def load_module(path):
    """Import the Python file at `path` as a fresh module."""
    path = pathlib.Path(path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import a potential from {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_potential(path, function="energy"):
    """Import `function` from the Python file at `path`."""
    module = load_module(path)
    if not hasattr(module, function):
        raise AttributeError(f"{path} defines no function named {function!r}.")
    return getattr(module, function)


def numerical_hessian(potential, symbols, coordinates, step_bohr=5.0e-3):
    """
    Cartesian Hessian in Hartree/Bohr^2 by central finite differences of energies.

    Diagonal elements use a five-point stencil and off-diagonal elements a
    four-point stencil, so the error is O(h^2) and O(h^4) respectively.
    Costs 1 + 4(3N) + 2(3N)(3N - 1) energy evaluations.
    """
    x0 = np.asarray(coordinates, dtype=float).ravel() * c.ANGSTROM_TO_BOHR
    n = x0.size
    h = step_bohr

    def energy(dx):
        return float(potential(symbols, ((x0 + dx) * c.BOHR_TO_ANGSTROM).reshape(-1, 3)))

    e0 = energy(np.zeros(n))
    unit = np.eye(n) * h
    hessian = np.zeros((n, n))
    for i in range(n):
        hessian[i, i] = (-energy(2 * unit[i]) + 16 * energy(unit[i]) - 30 * e0
                         + 16 * energy(-unit[i]) - energy(-2 * unit[i])) / (12 * h * h)
        for j in range(i):
            value = (energy(unit[i] + unit[j]) - energy(unit[i] - unit[j])
                     - energy(-unit[i] + unit[j]) + energy(-unit[i] - unit[j])) / (4 * h * h)
            hessian[i, j] = hessian[j, i] = value
    return hessian
