"""Semiclassical (EBK) rovibrational sampling of a diatomic molecule.

Normal-mode samplers are harmonic. A diatomic in an excited vibrational state
explores the strongly anharmonic outer part of its potential, so its energy and
turning points are found on the real curve V(r) instead, by the
Einstein-Brillouin-Keller (Bohr-Sommerfeld) condition

    integral of p dr over one period = 2 integral_{r-}^{r+} p(r) dr = 2 pi hbar (v + 1/2),

    p(r) = sqrt( 2 mu [E - V_eff(r)] ),     V_eff(r) = V(r) + L^2 / (2 mu r^2),

with L = hbar sqrt(J (J + 1)) for rotational state J, as in VENUS. For a Morse
potential with J = 0 the result is exact: E_v = hbar omega (v + 1/2) - [hbar omega (v + 1/2)]^2 / (4 D).

SAMPLING A POINT ON THE ORBIT
    The time spent near bond length r is proportional to 1/p(r). A candidate is
    drawn as r = m + h sin(u), u uniform in (-pi/2, pi/2), with m and h the middle
    and half-width of [r-, r+]; this already has the turning-point density
    1 / sqrt(h^2 - (r - m)^2). It is accepted with probability proportional to
    sqrt(h^2 - (r - m)^2) / p(r), which stays finite at both turning points and does
    not depend on where the zero of energy lies.

THE SAMPLED MOLECULE
    The atoms are placed about their centre of mass, the radial momentum points
    inwards or outwards at random, the angular momentum is perpendicular to the bond
    with a random azimuth, and the whole molecule is given a uniformly random
    orientation. The energy V(r) - V(r_e) + kinetic energy equals the EBK energy exactly.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

from ..core import constants as c
from ..core import elements as el

# CURVE HANDLING


def morse(d_e, r_e, a):
    """
    Morse curve V(r) = D (1 - exp(-a (r - r_e)))^2 in Hartree with r in Bohr.

    d_e in kJ/mol, r_e in Angstrom, a in 1/Angstrom (chemist-friendly input units).
    """
    d = d_e * c.KJMOL_TO_HARTREE
    re = r_e * c.ANGSTROM_TO_BOHR
    alpha = a / c.ANGSTROM_TO_BOHR

    def curve(r):
        return d * (1.0 - np.exp(-alpha * (np.asarray(r) - re))) ** 2
    return curve


def curve_from_potential(potential, symbols):
    """V(r) in Hartree, r in Bohr, from a potential energy(symbols, coordinates_angstrom)."""
    def curve(r):
        z = float(r) * c.BOHR_TO_ANGSTROM
        return float(potential(symbols, np.array([[0.0, 0.0, 0.0], [0.0, 0.0, z]])))
    return curve


def _golden_minimum(f, lo, hi, tol=1e-12):
    """Minimum of a unimodal function on [lo, hi] by golden-section search."""
    g = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    x1, x2 = b - g * (b - a), a + g * (b - a)
    f1, f2 = f(x1), f(x2)
    while b - a > tol * max(1.0, abs(b)):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - g * (b - a)
            f1 = f(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + g * (b - a)
            f2 = f(x2)
    return 0.5 * (a + b)


def _bisect(f, lo, hi, tol=1e-13):
    """Root of f between lo and hi, where f changes sign."""
    f_lo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if (f_mid < 0) == (f_lo < 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def curve_minimum(curve, r_guess, r_max_factor=4.0):
    """(r_e, V(r_e)) of the curve near r_guess (Bohr), by a grid scan then golden section."""
    grid = np.linspace(0.3 * r_guess, r_max_factor * r_guess, 2000)
    values = np.array([curve(r) for r in grid])
    i = int(np.argmin(values))
    r_e = _golden_minimum(curve, grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)])
    return r_e, curve(r_e)


def harmonic_omega(curve, r_e, mu, step=1e-3):
    """Harmonic angular frequency (atomic units) from the curvature at r_e."""
    k = (curve(r_e + step) - 2.0 * curve(r_e) + curve(r_e - step)) / step ** 2
    if k <= 0:
        raise ValueError("The curve has no minimum near the given geometry.")
    return np.sqrt(k / mu)


# EBK QUANTISATION


class _Orbit:
    """Effective potential, turning points and action for one value of L."""

    def __init__(self, curve, mu, angular_momentum, r_e):
        self.curve, self.mu, self.l2 = curve, mu, angular_momentum ** 2
        self.r_min, self.v_min = curve_minimum(self.effective, r_e)

    def effective(self, r):
        return self.curve(r) + self.l2 / (2.0 * self.mu * r * r)

    def turning_points(self, energy, r_max_factor=30.0):
        """Classical turning points of the well containing r_min; None if unbound."""
        if energy <= self.v_min:
            return None
        g = lambda r: self.effective(r) - energy
        step = 0.02 * self.r_min
        outer = self.r_min
        while g(outer) < 0:
            outer += step
            if outer > r_max_factor * self.r_min:
                return None
        inner = self.r_min
        while g(inner) < 0:
            inner -= step
            if inner <= 1e-3 * self.r_min:
                return None
        return _bisect(g, max(inner, 1e-6), inner + step), _bisect(g, outer - step, outer)

    def action(self, energy, r_in, r_out, n_points=96):
        """2 * integral of p dr between the turning points, by Gauss-Legendre in r = m + h sin(u)."""
        x, w = leggauss(n_points)
        u = 0.5 * np.pi * x
        mid, half = 0.5 * (r_in + r_out), 0.5 * (r_out - r_in)
        r = mid + half * np.sin(u)
        kinetic = energy - np.array([self.effective(ri) for ri in r])
        p = np.sqrt(2.0 * self.mu * np.clip(kinetic, 0.0, None))
        return 2.0 * 0.5 * np.pi * np.sum(w * p * half * np.cos(u))


def solve_ebk(curve, mu, v, j, r_guess, tol=1e-10):
    """
    Rovibrational EBK energy of state (v, J).

    curve    V(r), Hartree with r in Bohr;  mu reduced mass in atomic units
    Returns a dict with energy (Hartree, on the curve's own energy scale),
    r_inner and r_outer (Bohr), angular_momentum (hbar) and the curve minimum.
    """
    if v < 0 or j < 0:
        raise ValueError("Quantum numbers v and J must be non-negative.")
    r_e, v_e = curve_minimum(curve, r_guess)
    angular_momentum = np.sqrt(j * (j + 1.0))
    orbit = _Orbit(curve, mu, angular_momentum, r_e)
    target = 2.0 * np.pi * (v + 0.5)

    def mismatch(e):
        points = orbit.turning_points(e)
        if points is None:
            return None
        return orbit.action(e, *points) - target

    # THE ACTION GROWS MONOTONICALLY WITH E: BRACKET THE ROOT, THEN BISECT.
    omega = harmonic_omega(curve, r_e, mu)
    lo = orbit.v_min + 1e-14
    hi = orbit.v_min + omega * (v + 1.0)
    for _ in range(400):
        m = mismatch(hi)
        if m is None:
            # ABOVE THE DISSOCIATION LIMIT: STEP BACK TOWARDS THE LAST BOUND ENERGY.
            if hi - lo < tol * omega:
                raise RuntimeError(f"State v = {v}, J = {j} is not bound on this curve.")
            hi = lo + 0.5 * (hi - lo)
        elif m > 0:
            break
        else:
            lo, hi = hi, orbit.v_min + 1.5 * (hi - orbit.v_min)
    else:
        raise RuntimeError(f"State v = {v}, J = {j} is not bound on this curve.")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        m = mismatch(mid)
        if m is None or m > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol * omega:
            break
    energy = 0.5 * (lo + hi)
    r_in, r_out = orbit.turning_points(energy)
    return {"energy": energy, "r_inner": r_in, "r_outer": r_out,
            "angular_momentum": angular_momentum, "r_e": r_e, "v_e": v_e,
            "omega": omega, "orbit": orbit}


# SAMPLING


def random_rotation(rng):
    """Uniformly random 3 x 3 rotation matrix (QR of a Gaussian matrix, sign-fixed)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _acceptance_weight(state):
    """
    The weight w(u) = h cos(u) / p(r) of a candidate r = m + h sin(u), and its maximum.

    The weight is finite at both turning points; its maximum is found once per state
    on a fine grid, with a safety margin.
    """
    orbit = state["orbit"]
    r_in, r_out, energy = state["r_inner"], state["r_outer"], state["energy"]
    mid, half = 0.5 * (r_in + r_out), 0.5 * (r_out - r_in)

    def weight(u):
        r = mid + half * np.sin(u)
        kinetic = energy - orbit.effective(r)
        if kinetic <= 0.0:
            return 0.0, r, 0.0
        p = np.sqrt(2.0 * orbit.mu * kinetic)
        return half * np.cos(u) / p, r, p

    grid = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 2001)[1:-1]
    return weight, 1.05 * max(weight(u)[0] for u in grid)


def _sample_bond_length(weight, w_max, rng, max_tries=100000):
    """Bond length (Bohr) and radial momentum magnitude from the classical 1/p density."""
    for _ in range(max_tries):
        u = np.pi * (rng.random() - 0.5)
        w, r, p = weight(u)
        if w > 0.0 and rng.random() * w_max < w:
            return r, p
    raise RuntimeError("Could not sample a bond length; check the potential curve.")


def sample_ebk_diatomic(symbols, v, j, curve, n_samples=1, seed=None, masses=None,
                        r_guess_angstrom=1.0):
    """
    EBK initial conditions for a diatomic in rovibrational state (v, J).

    Arguments
        symbols      two element symbols, e.g. ["H", "Cl"] (D and T allowed)
        v, j         vibrational and rotational quantum numbers
        curve        V(r) in Hartree with r in Bohr; see morse() and curve_from_potential()
        n_samples    number of initial conditions
        seed         integer for reproducible results, or a numpy Generator
        masses       (2,) amu; taken from the symbols if not given
        r_guess_angstrom   starting guess for the bond length

    Returns a dict with
        samples      list of dicts: coordinates (Angstrom, centre of mass at the
                     origin), velocities (Angstrom/fs), bond_length_angstrom,
                     vibrational_energy_kjmol (EBK energy above the curve minimum)
        energy_kjmol EBK energy above the minimum of V(r)
        r_inner_angstrom, r_outer_angstrom, angular_momentum (hbar),
        harmonic_frequency_cm1, reduced_mass_amu
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if len(symbols) != 2:
        raise ValueError("EBK sampling needs exactly two atoms.")
    masses = (np.array([el.mass_of(s) for s in symbols]) if masses is None
              else np.asarray(masses, dtype=float))
    m_au = masses * c.AMU_TO_AU
    mu = m_au.prod() / m_au.sum()
    state = solve_ebk(curve, mu, v, j, r_guess_angstrom * c.ANGSTROM_TO_BOHR)
    e_above_min = state["energy"] - state["v_e"]
    l = state["angular_momentum"]

    weight, w_max = _acceptance_weight(state)
    samples = []
    for _ in range(int(n_samples)):
        r, p = _sample_bond_length(weight, w_max, rng)
        if rng.random() < 0.5:
            p = -p
        # ALONG Z: ATOM 0 AT -r m1/M, ATOM 1 AT +r m0/M, SO THE CENTRE OF MASS IS AT THE ORIGIN.
        weights = np.array([-m_au[1], m_au[0]]) / m_au.sum()
        x = np.outer(weights * r, [0.0, 0.0, 1.0])
        # RADIAL MOTION: dr/dt = p / mu, SHARED SO THE TOTAL MOMENTUM IS ZERO.
        vel = np.outer(weights * p / mu, [0.0, 0.0, 1.0])
        # ROTATION: L PERPENDICULAR TO THE BOND, RANDOM AZIMUTH, OMEGA = L / (mu r^2).
        phi = 2.0 * np.pi * rng.random()
        omega = l / (mu * r * r) * np.array([np.cos(phi), np.sin(phi), 0.0])
        vel = vel + np.cross(omega, x)
        rotation = random_rotation(rng)
        x, vel = x @ rotation.T, vel @ rotation.T
        samples.append({
            "coordinates": x * c.BOHR_TO_ANGSTROM,
            "velocities": vel * c.AU_VELOCITY_TO_ANGSTROM_FS,
            "bond_length_angstrom": r * c.BOHR_TO_ANGSTROM,
            "vibrational_energy_kjmol": e_above_min * c.HARTREE_TO_KJMOL,
        })

    return {
        "samples": samples,
        "energy_kjmol": e_above_min * c.HARTREE_TO_KJMOL,
        "r_inner_angstrom": state["r_inner"] * c.BOHR_TO_ANGSTROM,
        "r_outer_angstrom": state["r_outer"] * c.BOHR_TO_ANGSTROM,
        "angular_momentum": l,
        "harmonic_frequency_cm1": state["omega"] / c.CM1_TO_OMEGA_AU,
        "reduced_mass_amu": mu * c.AU_TO_AMU,
        "r_e_angstrom": state["r_e"] * c.BOHR_TO_ANGSTROM,
        "v": float(v), "j": float(j),
    }
