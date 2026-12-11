"""Improved local-pair zero-point-energy correction (iLP-ZPE).

Y. Shu and D. G. Truhlar, J. Phys. Chem. A 128, 3625 (2024), as implemented in
SHARC-MN 3.0 (source/zpe.f90, routines LP_ZPE and LP_ZPE_ST).

WHAT IS MONITORED
    For every designated A-H bond i, its kinetic energy along the bond,
        e_i(t) = (1/2) mu_i [ (v_A - v_H) . u_i ]^2,   u_i = (R_A - R_H) / |R_A - R_H|,
    is averaged over a time interval tau_i (about one vibrational period). At the end
    of each interval (a checkpoint) the bond is leaking if
        0.5 E_i^ZPE - <e_i> > threshold.

WHAT IS DONE AT A LEAKING CHECKPOINT
    The deficit D = 0.5 E_i^ZPE - <e_i> is put back into the bond by a velocity
    correction Delta (one 3-vector per atom). The change b of the relative bond
    velocity that adds D solves (1/2) mu b^2 + mu w b - D = 0, with w = (v_A - v_H) . u:
        b = -w + sqrt(w^2 + 2 D / mu)          (published root, eq 12, + sign)
    Delta then minimises the restraint cost (eqs 13-21)
        C = f1 C1 + f2 C2 + f3 C3 + f4 C4,
        C1 = [ (Delta_A - Delta_H) . u - b ]^2          bond gains D
        C2 = [ sum m v.Delta + (1/2) sum m Delta.Delta ]^2   kinetic energy unchanged
        C3 = | sum m Delta |^2                          linear momentum unchanged
        C4 = | sum r x m Delta |^2                      angular momentum (r from the COM)
    by L-BFGS. Everything is in atomic units, so f1..f4 are in atomic units too; the
    paper uses f1 = f2 = 100 and f3 = f4 = 1.

WHERE SHARC-MN AND THE PAPER DIFFER, AND THE OPTIONS HERE
    Every choice below defaults to SHARC-MN, the code that produced the published results.
    averaging      "sharc": the first step of each interval is skipped, the other n-1
                   bond energies are summed and divided by n (n = tau/dt), and the next
                   interval starts one step after the checkpoint. The average is then
                   (n-1)/n of the true mean. "mean": the plain mean of n consecutive steps.
    initial_guess  "sharc": L-BFGS starts from random velocities U(0,1) x 1000 au, as
                   SHARC does, so the solution chosen among the many that satisfy the
                   restraints is random. "zero": start from Delta = 0, which picks the
                   solution nearest to no change.
    root           "published": the + root above; after the correction the bond always
                   stretches, so a compressing bond is reversed. "sign-matched": the root
                   with the sign of w, the smallest change, which never reverses the bond.
    max_cost       not in SHARC or the paper. A correction whose final cost exceeds this
                   is rejected; restraints that cannot be met together leave a large cost
                   and would add energy. Default: infinite (off), as published.
    As in SHARC, only the bond being corrected enters C1, bonds are corrected one after
    the other, and a correction that would lower the bond's energy is discarded.
"""

import numpy as np
from scipy.optimize import minimize

from ..core import constants as c


def bond_kinetic_energy(x_au, v_au, m_au, a, h):
    """Kinetic energy along bond a-h (Hartree), its unit vector u and relative velocity w."""
    d = x_au[a] - x_au[h]
    u = d / np.linalg.norm(d)
    w = float(np.dot(v_au[a] - v_au[h], u))
    mu = m_au[a] * m_au[h] / (m_au[a] + m_au[h])
    return 0.5 * mu * w * w, u, w, mu


def _cross(p, q):
    """Row-wise cross product of (n, 3) arrays; faster than np.cross for a few atoms."""
    return np.stack((p[..., 1] * q[..., 2] - p[..., 2] * q[..., 1],
                     p[..., 2] * q[..., 0] - p[..., 0] * q[..., 2],
                     p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]), axis=-1)


def _cost_function(x_au, v_au, m_au, a, h, u, b, f):
    """The iLP-ZPE cost C and its gradient as a function of a flat velocity correction (au)."""
    n = len(m_au)
    m = m_au[:, None]
    r = x_au - m_au @ x_au / m_au.sum()
    mv = m * v_au
    f1, f2, f3, f4 = f

    def cost_and_gradient(delta):
        d = delta.reshape(n, 3)
        md = m * d
        c1 = float((d[a] - d[h]) @ u) - b
        c2 = float(np.sum(mv * d) + 0.5 * np.sum(md * d))
        c3 = md.sum(axis=0)
        c4 = _cross(r, md).sum(axis=0)
        cost = f1 * c1 * c1 + f2 * c2 * c2 + f3 * float(c3 @ c3) + f4 * float(c4 @ c4)
        # D(R X M D)/D(D) CONTRACTED WITH C4 GIVES M (C4 X R).
        grad = 2 * f2 * c2 * (mv + md) + 2 * f3 * m * c3 + 2 * f4 * m * _cross(c4, r)
        grad[a] += 2 * f1 * c1 * u
        grad[h] -= 2 * f1 * c1 * u
        return cost, grad.ravel()

    return cost_and_gradient


def restraint_cost(delta, x_au, v_au, m_au, a, h, u, b, f):
    """The iLP-ZPE cost C and its gradient, for a flat velocity correction `delta` (au)."""
    return _cost_function(x_au, v_au, m_au, a, h, u, b, f)(np.asarray(delta, dtype=float))


CONVERGENCE = {
    # SHARC-MN: L-BFGS-B WITH FACTR = 10 (RELATIVE REDUCTION) AND PGTOL = 1E-5.
    "sharc": {"ftol": 10.0 * np.finfo(float).eps, "gtol": 1e-5},
    # THE RESTRAINTS ARE MET TO MACHINE PRECISION. WHILE THE COST IS BELOW 1, FTOL IS AN
    # ABSOLUTE DECREASE PER STEP; 1E-30 STILL STOPS RESTRAINTS THAT CANNOT ALL BE MET, WHICH
    # WITH FTOL = 0 RAN TO THE ITERATION LIMIT.
    "tight": {"ftol": 1e-30, "gtol": 1e-12},
}


def redistribute(x_au, v_au, m_au, a, h, deficit, f=(100.0, 100.0, 1.0, 1.0),
                 root="published", initial_guess="sharc", rng=None, convergence="sharc"):
    """
    One kinetic-energy redistribution (KER) that puts `deficit` (Hartree) into bond a-h.

    Returns (delta in au, details) where details holds the target b, the cost reached,
    and the gain in bond kinetic energy that delta actually produces.
    """
    _, u, w, mu = bond_kinetic_energy(x_au, v_au, m_au, a, h)
    root_term = np.sqrt(w * w + 2.0 * deficit / mu)
    if root == "published":
        b = -w + root_term
    elif root == "sign-matched":
        b = -w + (root_term if w >= 0.0 else -root_term)
    else:
        raise ValueError("root must be 'published' or 'sign-matched'.")

    n = len(m_au)
    if initial_guess == "sharc":
        rng = rng if rng is not None else np.random.default_rng()
        start = 1000.0 * rng.random(3 * n)
    elif initial_guess == "zero":
        start = np.zeros(3 * n)
    else:
        raise ValueError("initial_guess must be 'sharc' or 'zero'.")

    if convergence not in CONVERGENCE:
        raise ValueError("convergence must be 'sharc' or 'tight'.")
    # L-BFGS-B WITH 5 STORED CORRECTIONS AND NO BOUNDS, AS IN SHARC.
    cost = _cost_function(x_au, v_au, m_au, a, h, u, b, f)
    result = minimize(cost, start, jac=True, method="L-BFGS-B",
                      options={"maxcor": 5, "maxiter": 100000, "maxfun": 100000,
                               **CONVERGENCE[convergence]})
    delta = result.x.reshape(n, 3)
    achieved_b = float(np.dot(delta[a] - delta[h], u))
    gain = mu * w * achieved_b + 0.5 * mu * achieved_b ** 2
    return delta, {"b": b, "cost": float(result.fun), "gain": gain, "w": w}


class ILPZPE:
    """
    The iLP-ZPE correction as a trajectory callback for qctpy.dynamics.propagate.

    masses          (N,) amu
    ah_bonds        list of (A, H) atom pairs, numbered from 1
    zpe             zero-point energy of each bond (one value or one per bond), in `zpe_unit`
    tau_fs          averaging interval of each bond, fs (one value or one per bond)
    dt_fs           time step of the trajectory, fs
    threshold       epsilon of eq 6, in `threshold_unit`
    f               (f1, f2, f3, f4) in atomic units
    root, averaging, initial_guess, max_cost   see the module docstring
    seed            for the random initial guesses (one stream per trajectory)
    """

    def __init__(self, masses, ah_bonds, zpe, tau_fs, dt_fs, threshold=0.0005,
                 zpe_unit="ev", threshold_unit="hartree", f=(100.0, 100.0, 1.0, 1.0),
                 root="published", averaging="sharc", initial_guess="sharc",
                 max_cost=np.inf, seed=None, convergence="sharc"):
        self.m_au = np.asarray(masses, dtype=float) * c.AMU_TO_AU
        self.bonds = [(int(a) - 1, int(h) - 1) for a, h in ah_bonds]
        n_bonds = len(self.bonds)
        if n_bonds == 0:
            raise ValueError("Give at least one A-H bond.")
        for a, h in self.bonds:
            if not (0 <= a < len(self.m_au) and 0 <= h < len(self.m_au)) or a == h:
                raise ValueError(f"Bond {a + 1}-{h + 1} does not name two different atoms.")
        self.half_zpe = 0.5 * c.to_hartree(1.0, zpe_unit) * np.broadcast_to(
            np.asarray(zpe, dtype=float), (n_bonds,)).copy()
        self.n_window = np.maximum(1, np.rint(np.broadcast_to(
            np.asarray(tau_fs, dtype=float), (n_bonds,)) / dt_fs).astype(int))
        self.threshold = c.to_hartree(float(threshold), threshold_unit)
        self.f = tuple(float(x) for x in f)
        if averaging not in ("sharc", "mean"):
            raise ValueError("averaging must be 'sharc' or 'mean'.")
        self.root, self.averaging, self.initial_guess = root, averaging, initial_guess
        self.max_cost = float(max_cost)
        if convergence not in CONVERGENCE:
            raise ValueError("convergence must be 'sharc' or 'tight'.")
        self.convergence = convergence
        self.rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

        # PER-BOND WINDOW STATE. IN SHARC THE FIRST WINDOW STARTS AT STEP 1.
        self._sum = np.zeros(n_bonds)
        self._count = np.zeros(n_bonds, dtype=int)
        self._skip = np.ones(n_bonds, dtype=bool) if averaging == "sharc" else np.zeros(n_bonds, dtype=bool)
        self.events = []
        self.n_checkpoints = 0
        self.n_leaking = 0
        self.n_corrections = 0
        self.n_rejected = 0

    def __call__(self, step, time_fs, coordinates, velocities):
        x = np.asarray(coordinates, dtype=float) * c.ANGSTROM_TO_BOHR
        v = np.asarray(velocities, dtype=float) * c.ANGSTROM_FS_TO_AU_VELOCITY
        changed = False
        for i, (a, h) in enumerate(self.bonds):
            energy = bond_kinetic_energy(x, v, self.m_au, a, h)[0]
            if self.averaging == "mean":
                self._sum[i] += energy
                self._count[i] += 1
                due = self._count[i] == self.n_window[i]
                average = self._sum[i] / self.n_window[i] if due else None
            else:
                due = False
                if self._skip[i]:
                    # FIRST STEP OF A SHARC WINDOW: NOT ADDED.
                    self._skip[i] = False
                    self._sum[i], self._count[i] = 0.0, 0
                elif self._count[i] < self.n_window[i] - 1:
                    self._sum[i] += energy
                    self._count[i] += 1
                else:
                    # T >= T_END: CHECKPOINT. SUM OF N-1 VALUES TIMES DT, DIVIDED BY N DT.
                    due = True
                    average = self._sum[i] / self.n_window[i]
            if not due:
                continue

            self.n_checkpoints += 1
            deficit = self.half_zpe[i] - average
            event = {"step": step, "time_fs": time_fs, "bond": i + 1, "average": average,
                     "deficit": deficit, "applied": False}
            if deficit > self.threshold:
                self.n_leaking += 1
                delta, info = redistribute(x, v, self.m_au, a, h, deficit, self.f, self.root,
                                           self.initial_guess, self.rng, self.convergence)
                event.update(info)
                if info["gain"] < 0.0:
                    event["reason"] = "would lower the bond energy"
                    self.n_rejected += 1
                elif info["cost"] > self.max_cost:
                    event["reason"] = "restraints not met (cost above max_cost)"
                    self.n_rejected += 1
                else:
                    v = v + delta
                    changed = True
                    event["applied"] = True
                    self.n_corrections += 1
            self.events.append(event)
            # START THE NEXT WINDOW.
            self._sum[i], self._count[i] = 0.0, 0
            self._skip[i] = self.averaging == "sharc"

        if not changed:
            return None
        return coordinates, v * c.AU_VELOCITY_TO_ANGSTROM_FS
