"""Reading trajectory files and following interatomic distances over an ensemble.

Command line:
    qctpy-analyse RUN_DIR --pair 1-3 [--pair 2-3 ...] [--dissociated 10.0] [-o distances.dat]

writes, for every saved time, the ensemble-average distance of each pair (as in
Fig. 4 of Shu and Truhlar 2024) and, with --dissociated, the fraction of trajectories
in which that pair is farther apart than the given distance.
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
