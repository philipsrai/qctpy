"""Velocity Verlet propagation of a classical trajectory.

One step of length dt, in atomic units (a = -gradient / m):

    v(t + dt/2) = v(t) + (dt/2) a(t)
    x(t + dt)   = x(t) + dt v(t + dt/2)
    a(t + dt)   from the new gradient
    v(t + dt)   = v(t + dt/2) + (dt/2) a(t + dt)

The scheme is time-reversible and symplectic, so the energy error stays bounded
and scales as dt^2. One gradient is needed per step.

After every step an optional callback may change the velocities (a zero-point
energy correction) or the positions (a tunnelling jump). If the positions change,
the gradient is recomputed before the next step.
"""

import numpy as np

from ..core import constants as c


class Trajectory:
    """Time series written by propagate(). Energies in Hartree, coordinates in Angstrom."""

    def __init__(self):
        self.time_fs, self.potential, self.kinetic = [], [], []
        self.coordinates, self.velocities = [], []
        self.stopped_by = None

    @property
    def total(self):
        return np.array(self.potential) + np.array(self.kinetic)

    def energy_drift(self):
        """Largest |E(t) - E(0)| over the trajectory, in Hartree."""
        total = self.total
        return float(np.max(np.abs(total - total[0]))) if total.size else 0.0


def _kinetic(masses_au, v_au):
    return 0.5 * float(np.sum(masses_au[:, None] * v_au ** 2))


def propagate(masses, coordinates, velocities, force_field, dt_fs, n_steps,
              callback=None, stop=None, save_every=1, reporter=None):
    """
    Run one trajectory with velocity Verlet.

    Arguments
        masses        (N,) amu
        coordinates   (N, 3) initial positions, Angstrom
        velocities    (N, 3) initial velocities, Angstrom/fs
        force_field   function coordinates -> (energy Hartree, gradient Hartree/Bohr)
        dt_fs         time step, fs
        n_steps       number of steps
        callback      optional f(step, time_fs, coordinates, velocities) returning None
                      or (coordinates, velocities), possibly modified
        stop          optional f(time_fs, coordinates) -> reason string to stop, else None
        save_every    keep every n-th frame (energies are kept at every step)
        reporter      optional f(time_fs, potential, kinetic) called at every step,
                      including t = 0, e.g. to write progress to a file as it runs

    Returns a Trajectory.
    """
    m = np.asarray(masses, dtype=float) * c.AMU_TO_AU
    x = np.asarray(coordinates, dtype=float) * c.ANGSTROM_TO_BOHR
    v = np.asarray(velocities, dtype=float) * c.ANGSTROM_FS_TO_AU_VELOCITY
    dt = dt_fs * c.FS_TO_AU_TIME

    traj = Trajectory()
    energy, gradient = force_field(x * c.BOHR_TO_ANGSTROM)
    acceleration = -gradient / m[:, None]

    def record(step, t_fs):
        traj.time_fs.append(t_fs)
        traj.potential.append(energy)
        traj.kinetic.append(_kinetic(m, v))
        if reporter is not None:
            reporter(t_fs, energy, traj.kinetic[-1])
        if step % save_every == 0:
            traj.coordinates.append(x * c.BOHR_TO_ANGSTROM)
            traj.velocities.append(v * c.AU_VELOCITY_TO_ANGSTROM_FS)

    record(0, 0.0)
    for step in range(1, int(n_steps) + 1):
        v_half = v + 0.5 * dt * acceleration
        x = x + dt * v_half
        energy, gradient = force_field(x * c.BOHR_TO_ANGSTROM)
        acceleration = -gradient / m[:, None]
        v = v_half + 0.5 * dt * acceleration
        t_fs = step * dt_fs

        if callback is not None:
            changed = callback(step, t_fs, x * c.BOHR_TO_ANGSTROM, v * c.AU_VELOCITY_TO_ANGSTROM_FS)
            if changed is not None:
                x_new = np.asarray(changed[0], dtype=float) * c.ANGSTROM_TO_BOHR
                v = np.asarray(changed[1], dtype=float) * c.ANGSTROM_FS_TO_AU_VELOCITY
                if not np.array_equal(x_new, x):
                    # A CHANGE OF POSITION NEEDS A NEW GRADIENT BEFORE THE NEXT STEP.
                    x = x_new
                    energy, gradient = force_field(x * c.BOHR_TO_ANGSTROM)
                    acceleration = -gradient / m[:, None]

        record(step, t_fs)
        if stop is not None:
            reason = stop(t_fs, x * c.BOHR_TO_ANGSTROM)
            if reason:
                traj.stopped_by = reason
                if step % save_every != 0:
                    traj.coordinates.append(x * c.BOHR_TO_ANGSTROM)
                    traj.velocities.append(v * c.AU_VELOCITY_TO_ANGSTROM_FS)
                break
    return traj
