"""Command-line interface: qctpy-dynamics INITIAL_CONDITIONS --potential FILE.py [options].

Example
    qctpy-dynamics initial_conditions.xyz --potential water_model.py --dt 0.25 --steps 4000 \
        --stop "1-2 > 3.0" --workers 8 -o run
"""

import argparse
import sys

import numpy as np

from .runner import run_ensemble


def build_parser():
    parser = argparse.ArgumentParser(
        prog="qctpy-dynamics",
        description="Propagate classical trajectories from sampled initial conditions.")
    parser.add_argument("initial_conditions", help="file written by qctpy-sample")
    parser.add_argument("--potential", required=True, metavar="FILE.py",
                        help="Python file defining energy(symbols, coordinates) in Hartree, "
                             "and optionally gradient(symbols, coordinates) in Hartree/Bohr")
    parser.add_argument("--dt", type=float, required=True, help="time step, fs")
    parser.add_argument("--steps", type=int, required=True, help="number of steps")
    parser.add_argument("--stop", default=None,
                        help="stop condition, e.g. '1-3 > 6.0' (atoms numbered from 1, Angstrom)")
    parser.add_argument("--save-every", type=int, default=10,
                        help="write every n-th frame to the trajectory file (default 10)")
    parser.add_argument("--workers", type=int, default=1,
                        help="trajectories run at the same time (default 1)")
    parser.add_argument("--first", type=int, default=0,
                        help="index of the first initial condition to run (default 0)")
    parser.add_argument("--count", type=int, default=None,
                        help="number of initial conditions to run (default: all)")
    parser.add_argument("--skip-finished", action="store_true",
                        help="keep trajectories already finished in the output directory and run "
                             "only the others, e.g. after a job hit its time limit")
    parser.add_argument("-o", "--output", default="trajectories", help="output directory")
    return parser


def main(argv=None, out=sys.stdout):
    args = build_parser().parse_args(argv)
    results = run_ensemble(args.initial_conditions, args.potential, args.dt, args.steps,
                           args.output, stop=args.stop, save_every=args.save_every,
                           workers=args.workers, first=args.first, count=args.count,
                           skip_finished=args.skip_finished)
    deviation = np.array([r["max_deviation_kjmol"] for r in results])
    stopped = sum(r["stopped_by"] is not None for r in results)
    out.write(f"Ran {len(results)} trajectories; {stopped} met the stop condition.\n")
    out.write(f"Largest |E(t) - E(0)| per trajectory: median {np.median(deviation):.2e}, "
              f"worst {deviation.max():.2e} kJ/mol\n")
    out.write(f"Files written to {args.output}/ (summary.dat, traj_*.xyz, traj_*_energies.dat)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
