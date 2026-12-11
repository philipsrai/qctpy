"""Analysis of initial conditions and trajectories.

Command lines:
    qctpy-analyse RUN_DIR --pair 1-3 [--pair 2-3 ...] [--dissociated 10.0] [-o distances.dat]

writes, for every saved time, the ensemble-average distance of each pair (as in
Fig. 4 of Shu and Truhlar 2024) and, with --dissociated, the fraction of trajectories
in which that pair is farther apart than the given distance.

    qctpy-modes INITIAL_CONDITIONS.xyz --reference MOLECULE.fchk [-o mode_energies.dat]

measures the harmonic energy that each sample actually holds in each normal mode,
after removing its overall translation and rotation. It checks whether a sampling
scheme gave every mode the energy it was meant to have.
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

_TIME = re.compile(r"t_fs=([-+0-9.eE]+)")


def read_trajectory(path):
    """Times (fs), symbols and coordinates (frames x N x 3, Angstrom) of a traj_NNNNN.xyz file."""
    with open(path) as f:
        lines = f.read().splitlines()
    times, frames, symbols, i = [], [], None, 0
    while i < len(lines) and lines[i].strip():
        n = int(lines[i].split()[0])
        match = _TIME.search(lines[i + 1])
        times.append(float(match.group(1)) if match else float(len(times)))
        rows = [line.split() for line in lines[i + 2:i + 2 + n]]
        symbols = [r[0] for r in rows]
        frames.append([[float(v) for v in r[1:4]] for r in rows])
        i += n + 2
    return np.array(times), symbols, np.array(frames)


def pair_distances(run_dir, pairs):
    """
    Distances of atom pairs (numbered from 1) in every trajectory of a run directory.

    Returns (times, distances) with distances of shape (n_trajectories, n_pairs, n_times),
    on the time grid of the longest trajectory; a trajectory that stopped early keeps
    its last value afterwards.
    """
    files = sorted(glob.glob(os.path.join(run_dir, "traj_[0-9][0-9][0-9][0-9][0-9].xyz")))
    if not files:
        raise FileNotFoundError(f"No traj_NNNNN.xyz files in {run_dir}.")
    series, grid = [], None
    for path in files:
        times, _, xyz = read_trajectory(path)
        d = np.array([np.linalg.norm(xyz[:, a - 1] - xyz[:, b - 1], axis=1) for a, b in pairs])
        series.append((times, d))
        if grid is None or times.size > grid.size:
            grid = times
    out = np.empty((len(series), len(pairs), grid.size))
    for k, (times, d) in enumerate(series):
        n = times.size
        out[k, :, :n] = d
        out[k, :, n:] = d[:, -1:]
    return grid, out


def align_to_reference(coordinates, velocities, reference, masses):
    """
    Remove centre-of-mass motion and the overall rotation that best fits `reference`.

    The rotation minimises the mass-weighted distance to the reference (Kabsch); the
    same rotation is applied to the velocities. Returns (coordinates, velocities).
    """
    m = np.asarray(masses, dtype=float)[:, None]
    x = np.asarray(coordinates, dtype=float)
    v = np.asarray(velocities, dtype=float)
    ref = np.asarray(reference, dtype=float)
    x = x - (m * x).sum(axis=0) / m.sum()
    v = v - (m * v).sum(axis=0) / m.sum()
    ref_com = (m * ref).sum(axis=0) / m.sum()
    r = ref - ref_com
    u, _, vt = np.linalg.svd((m * x).T @ r)
    d = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, d]) @ vt
    return x @ rotation + ref_com, v @ rotation


def mode_energies(coordinates, velocities, equilibrium, masses, mode_data, indices=None):
    """
    Harmonic energy in each normal mode, Hartree: E_k = P_k^2 / (2 mu_k) + mu_k omega_k^2 Q_k^2 / 2.

    The sample is first aligned to the equilibrium geometry (align_to_reference).
    The energies add up to the harmonic energy of the sample; for a harmonic sample
    each one equals the energy it was given.
    """
    from .core import constants as c
    from .core import phase_space as ps
    x, v = align_to_reference(coordinates, velocities, equilibrium, masses)
    q, p = ps.normal_coordinates(x, v, equilibrium, masses, mode_data)
    if indices is None:
        indices = ps.real_mode_indices(mode_data["frequencies_cm1"])
    mu = mode_data["reduced_masses"][indices] * c.AMU_TO_AU
    omega = mode_data["frequencies_cm1"][indices] * c.CM1_TO_OMEGA_AU
    q, p = q[indices], p[indices]
    return p ** 2 / (2.0 * mu) + 0.5 * mu * omega ** 2 * q ** 2


def modes_main(argv=None, out=sys.stdout):
    """Command line: qctpy-modes INITIAL_CONDITIONS.xyz --reference MOLECULE.fchk."""
    from .cli import _load_system
    from .core import constants as c
    from .core import io
    from .core import normal_modes as nm
    from .core import phase_space as ps
    parser = argparse.ArgumentParser(
        prog="qctpy-modes",
        description="Measure the harmonic energy each sample holds in each normal mode.")
    parser.add_argument("initial_conditions", help="file written by qctpy-sample")
    parser.add_argument("--reference", required=True,
                        help="equilibrium structure: Gaussian .fchk, or .xyz with --potential")
    parser.add_argument("--potential", metavar="FILE.py", default=None,
                        help="Python potential, to compute the Hessian of an .xyz reference")
    parser.add_argument("--bond", action="append", default=[],
                        help="also report bond A-H (numbered from 1): its length and the kinetic "
                             "energy along it and across it (repeat for several)")
    parser.add_argument("-o", "--output", default="mode_energies.dat",
                        help="per-sample mode energies (default mode_energies.dat)")
    args = parser.parse_args(argv)
    bonds = [tuple(int(x) - 1 for x in b.split("-")) for b in args.bond]

    system = _load_system(argparse.Namespace(input=args.reference, potential=args.potential))
    symbols, samples = io.read_initial_conditions(args.initial_conditions)
    if len(symbols) != len(system["symbols"]):
        raise SystemExit("The initial conditions and the reference have different numbers of atoms.")
    masses = samples[0].get("masses", system["masses"])
    mode_data = nm.compute_normal_modes(system["coordinates"], masses, system["hessian"])
    indices = ps.real_mode_indices(mode_data["frequencies_cm1"])
    freqs = mode_data["frequencies_cm1"][indices]
    zpe = 0.5 * freqs * c.CM1_TO_HARTREE * c.HARTREE_TO_KJMOL
    e = np.array([mode_energies(s["coordinates"], s["velocities"], system["coordinates"],
                                masses, mode_data, indices) for s in samples]) * c.HARTREE_TO_KJMOL

    with open(args.output, "w") as f:
        f.write("# sample  " + "  ".join(f"E_{w:.0f}cm-1_kJmol" for w in freqs) + "  total_kJmol\n")
        for k, row in enumerate(e):
            f.write(f"{k:6d} " + " ".join(f"{x:12.4f}" for x in row) + f" {row.sum():12.4f}\n")

    out.write(f"{len(samples)} samples. Harmonic energy per mode (kJ/mol), against its zero-point "
              "energy:\n")
    out.write(f"{'mode (cm-1)':>12s} {'ZPE':>8s} {'mean':>8s} {'median':>8s} {'10%':>8s} {'90%':>8s}"
              f" {'below ZPE/2':>12s} {'above 2 ZPE':>12s}\n")
    for j, w in enumerate(freqs):
        col = e[:, j]
        out.write(f"{w:12.1f} {zpe[j]:8.3f} {col.mean():8.3f} {np.median(col):8.3f} "
                  f"{np.quantile(col, 0.1):8.3f} {np.quantile(col, 0.9):8.3f} "
                  f"{np.mean(col < 0.5 * zpe[j]):12.0%} {np.mean(col > 2 * zpe[j]):12.0%}\n")
    for a, h in bonds:
        stats = np.array([bond_report(s["coordinates"], s["velocities"], masses, a, h)
                          for s in samples])
        out.write(f"\nBond {a + 1}-{h + 1} ({symbols[a]}-{symbols[h]}):\n")
        for j, name in enumerate(("length (A)", "KE along the bond (kJ/mol)",
                                  "KE across the bond (kJ/mol)")):
            col = stats[:, j]
            out.write(f"  {name:28s} mean {col.mean():8.3f}  median {np.median(col):8.3f}  "
                      f"10% {np.quantile(col, 0.1):8.3f}  90% {np.quantile(col, 0.9):8.3f}\n")
    out.write(f"Written to {args.output}\n")
    return 0


def bond_report(coordinates, velocities, masses, a, h):
    """
    Length (Angstrom) of bond a-h, and the kinetic energy (kJ/mol) of the pair's relative
    motion along the bond and across it (rotation of the bond).
    """
    from .core import constants as c
    x = np.asarray(coordinates, dtype=float)
    v = np.asarray(velocities, dtype=float) * c.ANGSTROM_FS_TO_AU_VELOCITY
    d = x[a] - x[h]
    r = float(np.linalg.norm(d))
    u = d / r
    w = v[a] - v[h]
    mu = masses[a] * masses[h] / (masses[a] + masses[h]) * c.AMU_TO_AU
    along = 0.5 * mu * float(w @ u) ** 2
    across = 0.5 * mu * float(w @ w) - along
    return r, along * c.HARTREE_TO_KJMOL, across * c.HARTREE_TO_KJMOL


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(prog="qctpy-analyse",
                                     description="Follow interatomic distances over an ensemble.")
    parser.add_argument("run_dir", help="directory written by qctpy-dynamics")
    parser.add_argument("--pair", action="append", required=True,
                        help="atom pair numbered from 1, e.g. 1-3 (repeat for several)")
    parser.add_argument("--dissociated", type=float, default=None,
                        help="also report the fraction of trajectories beyond this distance, Angstrom")
    parser.add_argument("-o", "--output", default=None,
                        help="output file (default RUN_DIR/distances.dat)")
    args = parser.parse_args(argv)
    pairs = [tuple(int(x) for x in p.split("-")) for p in args.pair]
    times, d = pair_distances(args.run_dir, pairs)
    mean = d.mean(axis=0)
    path = args.output or os.path.join(args.run_dir, "distances.dat")
    with open(path, "w") as f:
        header = ["time_fs"] + [f"mean_{a}-{b}" for a, b in pairs]
        if args.dissociated is not None:
            header += [f"fraction_{a}-{b}>{args.dissociated:g}" for a, b in pairs]
        f.write("# " + "  ".join(header) + "\n")
        for k, t in enumerate(times):
            row = [f"{t:10.2f}"] + [f"{mean[p, k]:10.4f}" for p in range(len(pairs))]
            if args.dissociated is not None:
                row += [f"{np.mean(d[:, p, k] > args.dissociated):8.3f}" for p in range(len(pairs))]
            f.write(" ".join(row) + "\n")
    out.write(f"{d.shape[0]} trajectories, {times.size} saved times up to {times[-1]:.1f} fs\n")
    for p, (a, b) in enumerate(pairs):
        line = f"pair {a}-{b}: mean {mean[p, 0]:.3f} A at start, {mean[p, -1]:.3f} A at the end"
        if args.dissociated is not None:
            beyond = np.mean(d[:, p, -1] > args.dissociated)
            line += f"; beyond {args.dissociated:g} A at the end: {beyond:.0%}"
        out.write(line + "\n")
    out.write(f"Written to {path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
