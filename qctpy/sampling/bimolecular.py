"""Initial conditions for a bimolecular collision A + B.

Each reactant is prepared on its own, with any sampler (or as an atom or rigid
molecule at rest). This module brings two such reactants together:

    1. each reactant is centred on its own centre of mass, its own drift is removed,
       and it is given a uniformly random orientation (coordinates and velocities
       rotated together, so its internal state is unchanged);
    2. the impact parameter is drawn uniformly over the target disc,
           b = b_max sqrt(R),  so that P(b) db ~ 2 pi b db,
       or fixed by the user;
    3. the relative collision energy is fixed, or drawn from the flux-weighted
       thermal distribution P(E) ~ E exp(-E / k_B T), a Gamma(2, k_B T) law drawn as
       E = -k_B T ln(R1 R2);
    4. the centres of mass are placed a distance S apart with
           R_A - R_B = ( sqrt(S^2 - b^2), b, 0 ),
       moving towards each other along x with relative speed sqrt(2 E / mu),
       so that the total momentum is zero and the total centre of mass is at the origin.

With impact parameters sampled up to b_max, a reaction cross section follows as
sigma = pi b_max^2 P_reaction (Porter, Raff and Miller; see also Truhlar and
Muckerman, in Atom-Molecule Collision Theory, Plenum, 1979).
"""

import numpy as np

from ..core import constants as c
from ..core import phase_space as ps


def sample_impact_parameter(b_max, rng):
    """b = b_max sqrt(R): uniform over the disc of radius b_max."""
    if b_max < 0:
        raise ValueError("The maximum impact parameter must be non-negative.")
    return b_max * np.sqrt(rng.random())


def sample_collision_energy(rng, energy=None, temperature=None):
    """Relative energy in Hartree: `energy` (Hartree) if given, else flux-weighted thermal at `temperature`."""
    if (energy is None) == (temperature is None):
        raise ValueError("Give exactly one of a collision energy or a temperature.")
    if energy is not None:
        if energy < 0:
            raise ValueError("The collision energy must be non-negative.")
        return float(energy)
    if temperature < 0:
        raise ValueError("The temperature must be non-negative.")
    # 1 - RANDOM() LIES IN (0, 1], SO THE LOGARITHM IS FINITE.
    return -c.BOLTZMANN_HARTREE_K * temperature * np.log((1.0 - rng.random()) * (1.0 - rng.random()))


def _prepare(coordinates, velocities, masses, rng, orient):
    """Centre a reactant on its centre of mass, remove its drift and orient it at random."""
    x = np.asarray(coordinates, dtype=float)
    v = np.asarray(velocities, dtype=float)
    x = x - masses @ x / masses.sum()
    v = v - masses @ v / masses.sum()
    if orient:
        rotation = ps.random_rotation(rng)
        x, v = x @ rotation.T, v @ rotation.T
    return x, v


def assemble_collision(reactant_a, reactant_b, masses_a, masses_b, separation,
                       impact_parameter, energy, rng, orient=True):
    """
    Combine one state of each reactant into a collision.

    reactant_a, reactant_b   dicts with 'coordinates' (Angstrom) and 'velocities' (Angstrom/fs)
    separation               centre-of-mass distance S, Angstrom
    impact_parameter         b, Angstrom (b <= S)
    energy                   relative translational energy, Hartree
    Returns (coordinates, velocities) of A followed by B.
    """
    if impact_parameter > separation:
        raise ValueError(f"The impact parameter {impact_parameter:.4f} A exceeds the "
                         f"separation {separation:.4f} A.")
    m_a, m_b = masses_a.sum(), masses_b.sum()
    total = m_a + m_b
    mu = m_a * m_b / total
    xa, va = _prepare(reactant_a["coordinates"], reactant_a["velocities"], masses_a, rng, orient)
    xb, vb = _prepare(reactant_b["coordinates"], reactant_b["velocities"], masses_b, rng, orient)

    relative = np.array([np.sqrt(separation ** 2 - impact_parameter ** 2), impact_parameter, 0.0])
    speed = np.sqrt(2.0 * energy / (mu * c.AMU_TO_AU)) * c.AU_VELOCITY_TO_ANGSTROM_FS
    v_relative = np.array([-speed, 0.0, 0.0])

    xa = xa + (m_b / total) * relative
    xb = xb - (m_a / total) * relative
    va = va + (m_b / total) * v_relative
    vb = vb - (m_a / total) * v_relative
    return np.vstack([xa, xb]), np.vstack([va, vb])


def sample_bimolecular(states_a, states_b, masses_a, masses_b, separation, n_samples=1,
                       b_max=None, impact_parameter=None, energy=None, unit="kjmol",
                       temperature=None, seed=None, orient=True):
    """
    Generate initial conditions for collisions A + B.

    Arguments
        states_a, states_b   lists of reactant states, each a dict with 'coordinates' and
                             'velocities' (e.g. result["samples"] of any sampler). A list
                             with one state (an atom, or a molecule at rest) is reused;
                             otherwise state i of each list is used for collision i.
        masses_a, masses_b   amu
        separation           initial centre-of-mass distance S, Angstrom
        b_max                sample b uniformly over the disc of radius b_max, or
        impact_parameter     use this fixed b (Angstrom)
        energy, unit         fixed relative collision energy, or
        temperature          flux-weighted thermal collision energies at T kelvin
        seed                 integer for reproducible results, or a numpy Generator
        orient               give each reactant a random orientation (default True)

    Returns a dict with
        samples   list of dicts: coordinates (Angstrom), velocities (Angstrom/fs),
                  impact_parameter_angstrom, collision_energy_kjmol
        n_atoms_a, reduced_mass_amu, separation_angstrom, b_max_angstrom
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    masses_a = np.asarray(masses_a, dtype=float)
    masses_b = np.asarray(masses_b, dtype=float)
    if (b_max is None) == (impact_parameter is None):
        raise ValueError("Give exactly one of b_max (sampled) or impact_parameter (fixed).")
    largest_b = b_max if b_max is not None else impact_parameter
    if largest_b > separation:
        raise ValueError(f"The impact parameter can reach {largest_b} A, beyond the "
                         f"separation {separation} A. Increase the separation.")
    fixed_energy = c.to_hartree(float(energy), unit) if energy is not None else None
    n_samples = int(n_samples)
    for name, states in (("A", states_a), ("B", states_b)):
        if len(states) != 1 and len(states) < n_samples:
            raise ValueError(f"Reactant {name} has {len(states)} states for {n_samples} collisions.")

    samples = []
    for i in range(n_samples):
        a = states_a[0] if len(states_a) == 1 else states_a[i]
        b_state = states_b[0] if len(states_b) == 1 else states_b[i]
        b = impact_parameter if impact_parameter is not None else sample_impact_parameter(b_max, rng)
        e = sample_collision_energy(rng, energy=fixed_energy,
                                    temperature=None if fixed_energy is not None else temperature)
        xyz, vel = assemble_collision(a, b_state, masses_a, masses_b, separation, b, e, rng, orient)
        samples.append({"coordinates": xyz, "velocities": vel,
                        "impact_parameter_angstrom": float(b),
                        "collision_energy_kjmol": e * c.HARTREE_TO_KJMOL})

    m_a, m_b = masses_a.sum(), masses_b.sum()
    return {"samples": samples, "n_atoms_a": len(masses_a),
            "reduced_mass_amu": m_a * m_b / (m_a + m_b),
            "separation_angstrom": float(separation),
            "b_max_angstrom": None if b_max is None else float(b_max)}


def collision_geometry(sample, masses, n_atoms_a):
    """
    Measure the collision set-up of a sample from its coordinates and velocities alone.

    Returns separation and impact parameter (Angstrom), relative energy (kJ/mol), total
    momentum (amu Angstrom/fs), and whether the reactants are approaching.
    """
    masses = np.asarray(masses, dtype=float)
    x, v = np.asarray(sample["coordinates"]), np.asarray(sample["velocities"])
    ma, mb = masses[:n_atoms_a], masses[n_atoms_a:]
    r = ma @ x[:n_atoms_a] / ma.sum() - mb @ x[n_atoms_a:] / mb.sum()
    u = ma @ v[:n_atoms_a] / ma.sum() - mb @ v[n_atoms_a:] / mb.sum()
    mu = ma.sum() * mb.sum() / masses.sum()
    speed = np.linalg.norm(u)
    direction = u / speed if speed > 0 else np.zeros(3)
    energy = 0.5 * mu * c.AMU_TO_AU * (speed * c.ANGSTROM_FS_TO_AU_VELOCITY) ** 2
    return {"separation_angstrom": float(np.linalg.norm(r)),
            "impact_parameter_angstrom": float(np.linalg.norm(r - np.dot(r, direction) * direction)),
            "collision_energy_kjmol": energy * c.HARTREE_TO_KJMOL,
            "total_momentum": masses @ v,
            "approaching": bool(np.dot(r, u) < 0)}
