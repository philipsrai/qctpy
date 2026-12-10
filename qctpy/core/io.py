"""Reading geometries and Hessians, and writing initial conditions.

Supported inputs:
    .xyz   element symbols and Cartesian coordinates in Angstrom
    .fchk  Gaussian formatted checkpoint file from a frequency calculation
           (geometry, isotope masses, Cartesian Hessian)
"""

import re

import numpy as np

from . import constants as c
from . import elements as el


def read_xyz(path):
    """Read a single-frame .xyz file. Returns (symbols, coordinates in Angstrom)."""
    with open(path) as f:
        lines = f.read().splitlines()
    n_atoms = int(lines[0].split()[0])
    symbols, coords = [], []
    for line in lines[2:2 + n_atoms]:
        parts = line.split()
        symbols.append(el.normalize_symbol(parts[0]))
        coords.append([float(x) for x in parts[1:4]])
    if len(symbols) != n_atoms:
        raise ValueError(f"{path}: expected {n_atoms} atoms, found {len(symbols)}.")
    return symbols, np.array(coords)


def _fchk_block(text, label):
    """Return the values of one fchk field as a list of strings, or None if absent."""
    match = re.search(rf"^{re.escape(label)}\s+([IRC])\s+(N=\s+(\d+)|(\S+))\s*$",
                      text, flags=re.MULTILINE)
    if match is None:
        return None
    if match.group(3) is None:
        return [match.group(4)]
    count = int(match.group(3))
    values = text[match.end():].split()[:count]
    return values


def _to_float(token):
    # FORTRAN MAY WRITE DOUBLE-PRECISION EXPONENTS WITH A D.
    return float(token.replace("D", "E").replace("d", "e"))


def unpack_lower_triangle(packed, n):
    """Unpack a row-major lower-triangular array of length n(n+1)/2 into a symmetric n x n matrix."""
    packed = np.asarray(packed, dtype=float)
    if packed.size != n * (n + 1) // 2:
        raise ValueError(f"Expected {n * (n + 1) // 2} packed values, got {packed.size}.")
    matrix = np.zeros((n, n))
    rows, cols = np.tril_indices(n)
    matrix[rows, cols] = packed
    matrix[cols, rows] = packed
    return matrix


def read_fchk(path):
    """
    Read a Gaussian .fchk file from a frequency calculation.

    Returns a dict with
        symbols       list of element symbols
        coordinates   (N, 3) Angstrom
        masses        (N,) amu, from 'Real atomic weights' so isotopes are kept
        hessian       (3N, 3N) Hartree/Bohr^2, or None if the file has none
        energy        total energy in Hartree, or None
    """
    with open(path) as f:
        text = f.read()

    numbers = _fchk_block(text, "Atomic numbers")
    coords = _fchk_block(text, "Current cartesian coordinates")
    if numbers is None or coords is None:
        raise ValueError(f"{path}: not a usable .fchk file (no atoms or coordinates).")
    atomic_numbers = [int(z) for z in numbers]
    n_atoms = len(atomic_numbers)
    symbols = [el.symbol_of(z) for z in atomic_numbers]
    coordinates = np.array([_to_float(x) for x in coords]).reshape(n_atoms, 3) * c.BOHR_TO_ANGSTROM

    weights = _fchk_block(text, "Real atomic weights")
    if weights is not None:
        masses = np.array([_to_float(w) for w in weights])
    else:
        masses = np.array([el.mass_of(s) for s in symbols])

    hessian = None
    packed = _fchk_block(text, "Cartesian Force Constants")
    if packed is not None:
        hessian = unpack_lower_triangle([_to_float(x) for x in packed], 3 * n_atoms)

    energy = _fchk_block(text, "Total Energy")
    energy = _to_float(energy[0]) if energy else None

    return {"symbols": symbols, "coordinates": coordinates, "masses": masses,
            "hessian": hessian, "energy": energy}


def write_initial_conditions(path, symbols, samples, comment="", masses=None):
    """
    Write sampled initial conditions as a multi-frame extended .xyz file.

    Each atom line holds: symbol, x, y, z (Angstrom), vx, vy, vz (Angstrom/fs) and,
    if `masses` are given, the mass in amu, so isotopes survive a later step such as
    assembling a collision. The comment line of each frame records the sample index
    and whichever of these are known: vibrational and rotational energy (kJ/mol), and
    for a collision the impact parameter (Angstrom) and collision energy (kJ/mol).
    """
    columns = "species:S:1:pos:R:3:vel:R:3" + (":mass:R:1" if masses is not None else "")
    with open(path, "w") as f:
        for i, sample in enumerate(samples):
            f.write(f"{len(symbols)}\n")
            e_vib = sample.get("vibrational_energy_kjmol")
            e_rot = sample.get("rotational_energy_kjmol")
            info = f"E_vib_kJmol={e_vib:.6f} " if "vibrational_energy_kjmol" in sample else ""
            if e_rot is not None:
                info += f"E_rot_kJmol={e_rot:.6f} "
            if "impact_parameter_angstrom" in sample:
                info += (f"b_A={sample['impact_parameter_angstrom']:.6f} "
                         f"E_coll_kJmol={sample['collision_energy_kjmol']:.6f} ")
            f.write(f'Properties={columns} sample={i} {info}{comment}'.rstrip() + "\n")
            for k, (s, r, v) in enumerate(zip(symbols, sample["coordinates"], sample["velocities"])):
                mass = f" {masses[k]:14.8f}" if masses is not None else ""
                f.write(f"{s:<3s} {r[0]:16.10f} {r[1]:16.10f} {r[2]:16.10f} "
                        f"{v[0]:16.10f} {v[1]:16.10f} {v[2]:16.10f}{mass}\n")


def read_initial_conditions(path):
    """
    Read a file written by write_initial_conditions, or a plain .xyz file.

    Returns (symbols, list of samples). Each sample holds coordinates and velocities
    (zero for a plain .xyz file, i.e. a molecule at rest) and, if the file has a mass
    column, masses in amu.
    """
    with open(path) as f:
        lines = f.read().splitlines()
    samples, symbols, i = [], None, 0
    while i < len(lines) and lines[i].strip():
        n = int(lines[i].split()[0])
        rows = [line.split() for line in lines[i + 2:i + 2 + n]]
        symbols = [el.normalize_symbol(r[0]) for r in rows]
        data = np.array([[float(x) for x in r[1:]] for r in rows])
        sample = {"coordinates": data[:, :3]}
        sample["velocities"] = data[:, 3:6] if data.shape[1] >= 6 else np.zeros((n, 3))
        if data.shape[1] >= 7:
            sample["masses"] = data[:, 6]
        samples.append(sample)
        i += n + 2
    return symbols, samples
