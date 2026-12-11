"""Fixed normal-mode (quantum-state-selected) sampling.

The user chooses a vibrational quantum number n_k for every mode, which fixes
its energy at the harmonic-oscillator eigenvalue

    E_k = (n_k + 1/2) hbar omega_k        (n_k = 0 for every mode gives pure ZPE)

Two ways to place the molecule on those energies are offered.

HARMONIC (no potential given)
    Each mode is put at a random phase of its harmonic orbit. The harmonic
    energy of every sample equals sum E_k exactly; on the real surface it does not.

ANHARMONIC STATE-SELECTED (a potential is given)
    The scheme of ANT and SHARC used by Shu & Truhlar, J. Phys. Chem. A 128,
    3625 (2024), Appendix. Modes are visited in random order. For mode k:
      1. displace along the mass-weighted mode by q = q_turn cos(2 pi R),
         with q_turn = sqrt(2 E_k) / omega_k;
      2. its kinetic energy is what the REAL potential leaves:
         K_k = E_k - [V(x) - V(x_previous)];
      3. add a velocity w along the same mode, with w solving
         (1/2) w^2 + w (v . sqrt(m) L_k) - K_k = 0, sign of the root chosen at random;
      4. if that equation has no real root, shrink q by 10 % and repeat.
    The energy on the real surface, V(x) - V(x_eq) + kinetic energy, then
    equals sum E_k exactly for every sample.

    The printed eq. A10 of that paper carries a spurious factor 1/2 on the linear
    term; SHARC's state_selected.py and energy conservation require the form above.

    MODE ORDER. Step 2 charges every change of the potential to the mode being placed,
    including changes that come from coupling with modes placed before it. With random
    order (ANT, SHARC, the default here) this can move energy between modes. In
    Ne...HF, a bend placed after a compressed H-F stretch moves H sideways, which
    lengthens the bond back towards equilibrium; the potential drops and the bend
    receives that energy as kinetic energy. In a quarter of the samples the H-F stretch
    then starts far below its zero-point energy. mode_order="ascending" places the
    softest modes first and the stiffest last: large-amplitude soft modes are placed
    while the stiff bonds are still at equilibrium, where coupling raises the potential,
    so their displacement is shortened instead, and no energy flows out of stiff modes.
"""

import numpy as np

from ..core import constants as c
from ..core import normal_modes as nm
from ..core import phase_space as ps


def quanta_to_energies(quanta, frequencies_cm1, include_zero_point=True):
    """Harmonic energies (n + 1/2) hbar omega in Hartree; without the 1/2 if include_zero_point is False."""
    quanta = np.asarray(quanta, dtype=float)
    frequencies_cm1 = np.asarray(frequencies_cm1, dtype=float)
    if quanta.shape != frequencies_cm1.shape:
        raise ValueError(f"Got {quanta.size} quantum numbers for {frequencies_cm1.size} modes.")
    if np.any(quanta < 0):
        raise ValueError("Vibrational quantum numbers must be non-negative.")
    return (quanta + (0.5 if include_zero_point else 0.0)) * frequencies_cm1 * c.CM1_TO_HARTREE


def parse_quanta(quanta, n_modes):
    """
    One quantum number per real mode, in ascending order of frequency.

    Accepts a single number (used for every mode), a sequence of n_modes numbers,
    or a string such as "0 0 3" or "0,0,3".
    """
    if isinstance(quanta, str):
        quanta = quanta.replace(",", " ").replace("[", " ").replace("]", " ").split()
    values = np.atleast_1d(np.asarray(quanta, dtype=float))
    if values.size == 1:
        return np.full(n_modes, values[0])
    if values.size != n_modes:
        raise ValueError(f"Got {values.size} quantum numbers, but the molecule has {n_modes} "
                         f"real modes. Give one value for all modes or exactly {n_modes}.")
    return values


def _mass_weighted_directions(mode_data, masses):
    """For each mode, the Cartesian displacement (Bohr) per unit mass-weighted coordinate."""
    m_au = masses * c.AMU_TO_AU
    mu_au = mode_data["reduced_masses"] * c.AMU_TO_AU
    # X = Q C_K WITH Q = q / SQRT(MU), SO dX/dq = C_K / SQRT(MU). THE MASS-WEIGHTED VECTOR
    # SQRT(M) C_K / SQRT(MU) HAS UNIT LENGTH.
    directions = mode_data["modes"] / np.sqrt(mu_au)[:, None, None]
    unit_vectors = directions * np.sqrt(m_au)[None, :, None]
    return directions, unit_vectors


MODE_ORDERS = ("random", "ascending")


def _state_selected(energies, indices, mode_data, equilibrium, masses, symbols, potential, rng,
                    shrink=0.9, max_shrinks=400, mode_order="random"):
    """One anharmonic state-selected sample. Returns (coordinates Å, velocities Å/fs, n_shrinks)."""
    directions, unit_vectors = _mass_weighted_directions(mode_data, masses)
    sqrt_m = np.sqrt(masses * c.AMU_TO_AU)[:, None]
    x = equilibrium * c.ANGSTROM_TO_BOHR
    v = np.zeros_like(x)
    v_previous = float(potential(symbols, equilibrium))
    n_shrinks = 0

    if mode_order == "random":
        order = rng.permutation(len(indices))
    elif mode_order == "ascending":
        order = np.argsort(mode_data["frequencies_cm1"][indices], kind="stable")
    else:
        raise ValueError(f"mode_order must be one of {MODE_ORDERS}.")
    for j in order:
        k, e_k = indices[j], energies[j]
        omega = mode_data["frequencies_cm1"][k] * c.CM1_TO_OMEGA_AU
        q = np.sqrt(2.0 * e_k) / omega * np.cos(2.0 * np.pi * rng.random())
        projection = float(np.sum(sqrt_m * v * unit_vectors[k]))

        for _ in range(max_shrinks):
            x_trial = x + q * directions[k]
            v_trial = float(potential(symbols, x_trial * c.BOHR_TO_ANGSTROM))
            kinetic = e_k - (v_trial - v_previous)
            discriminant = projection ** 2 + 2.0 * kinetic
            if discriminant >= 0.0:
                break
            q *= shrink
            n_shrinks += 1
        else:
            raise RuntimeError("Could not place a mode on the potential: even a tiny "
                               "displacement leaves no kinetic energy. Check the potential.")

        sign = 1.0 if rng.random() >= 0.5 else -1.0
        w = -projection + sign * np.sqrt(discriminant)
        v = v + w * directions[k]
        x, v_previous = x_trial, v_trial

    return x * c.BOHR_TO_ANGSTROM, v * c.AU_VELOCITY_TO_ANGSTROM_FS, n_shrinks


def place_on_energies(energies, indices, mode_data, coordinates, masses, rng,
                      potential=None, symbols=None, mode_order="random"):
    """
    One sample with energy energies[j] in mode indices[j]: harmonic if `potential`
    is None, otherwise anharmonic state-selected, placing the modes in `mode_order`
    ("random" or "ascending" frequency).

    Returns (coordinates Å, velocities Å/fs, extra) where extra holds, for the
    anharmonic scheme, energy_on_surface_kjmol and n_shrinks.
    """
    if potential is None:
        mu = mode_data["reduced_masses"]
        phases = [ps.sample_mode_phase(e, mode_data["frequencies_cm1"][k], mu[k], rng)
                  for e, k in zip(energies, indices)]
        q, p = np.array(phases).T
        xyz, vel = ps.modes_to_cartesian(q, p, indices, mode_data, coordinates)
        return xyz, vel, {}
    xyz, vel, n_shrinks = _state_selected(energies, indices, mode_data, coordinates,
                                          masses, symbols, potential, rng, mode_order=mode_order)
    e_surface = (float(potential(symbols, xyz)) - float(potential(symbols, coordinates))
                 + ps.kinetic_energy(masses, vel))
    return xyz, vel, {"energy_on_surface_kjmol": e_surface * c.HARTREE_TO_KJMOL,
                      "n_shrinks": n_shrinks}


def sample_fixed_normal_mode(coordinates, masses, hessian, quanta, n_samples=1, seed=None,
                             include_zero_point=True, potential=None, symbols=None, linear=None,
                             mode_order="random"):
    """
    Generate initial conditions in a chosen vibrational state.

    Arguments
        coordinates   (N, 3) equilibrium geometry, Angstrom
        masses        (N,) amu
        hessian       (3N, 3N) Cartesian Hessian, Hartree/Bohr^2
        quanta        quantum number per real mode (ascending frequency), or one
                      number for all modes; strings such as "0 0 3" are accepted
        n_samples     number of initial conditions
        seed          integer for reproducible results, or a numpy Generator
        include_zero_point   add the 1/2 hbar omega of each mode (default True)
        potential     energy(symbols, coordinates_angstrom) -> Hartree. If given,
                      the anharmonic state-selected scheme is used; otherwise harmonic.
        symbols       element symbols, passed to the potential
        linear        True/False, or None to detect from the geometry
        mode_order    anharmonic scheme only: "random" (ANT, SHARC) or "ascending"
                      frequency (see the module docstring)

    Returns a dict with
        samples       list of dicts: coordinates (Angstrom), velocities (Angstrom/fs),
                      mode_energies_kjmol, vibrational_energy_kjmol, and for the
                      anharmonic scheme energy_on_surface_kjmol and n_shrinks
        modes, sampled_modes, quanta, total_energy_kjmol, method
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    coordinates = np.asarray(coordinates, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if potential is not None and symbols is None:
        raise ValueError("The anharmonic scheme needs `symbols` to call the potential.")
    if mode_order not in MODE_ORDERS:
        raise ValueError(f"mode_order must be one of {MODE_ORDERS}.")

    mode_data = nm.compute_normal_modes(coordinates, masses, hessian, linear=linear)
    indices = ps.real_mode_indices(mode_data["frequencies_cm1"])
    freqs = mode_data["frequencies_cm1"][indices]
    n_k = parse_quanta(quanta, len(indices))
    energies = quanta_to_energies(n_k, freqs, include_zero_point)
    e_total = float(energies.sum())

    samples = []
    for _ in range(int(n_samples)):
        xyz, vel, extra = place_on_energies(energies, indices, mode_data, coordinates, masses,
                                            rng, potential=potential, symbols=symbols,
                                            mode_order=mode_order)
        samples.append({"coordinates": xyz, "velocities": vel,
                        "mode_energies_kjmol": energies * c.HARTREE_TO_KJMOL,
                        "vibrational_energy_kjmol": e_total * c.HARTREE_TO_KJMOL, **extra})

    return {
        "samples": samples,
        "modes": mode_data,
        "sampled_modes": indices,
        "quanta": n_k,
        "total_energy_kjmol": e_total * c.HARTREE_TO_KJMOL,
        "method": _method_name(potential, mode_order),
    }


def _method_name(potential, mode_order):
    if potential is None:
        return "harmonic"
    return "anharmonic state-selected" + (", ascending mode order" if mode_order == "ascending" else "")
