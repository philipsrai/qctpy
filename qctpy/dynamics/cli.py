"""Command-line interface: qctpy-dynamics INITIAL_CONDITIONS --potential FILE.py [options].

Examples
    qctpy-dynamics initial_conditions.xyz --potential water_model.py --dt 0.25 --steps 4000 \
        --stop "1-2 > 3.0" --workers 8 -o run

    # NE...HF WITH ILP-ZPE AS IN SHU AND TRUHLAR (2024): H-F BOND, ZPE 0.259 EV, TAU 8 FS
    qctpy-dynamics nehf_ic.xyz --potential nehf_mn15.py --dt 0.5 --steps 10000 --workers 20 \
        --ilpzpe --ah-bonds 1-2 --zpe 0.259 --tau 8 --threshold 0.0005 -o run_ilpzpe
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

    zpe = parser.add_argument_group(
        "iLP-ZPE correction (Shu and Truhlar 2024); defaults follow SHARC-MN 3.0")
    zpe.add_argument("--ilpzpe", action="store_true", help="apply the iLP-ZPE correction")
    zpe.add_argument("--ah-bonds", metavar="A-H,...",
                     help="bonds to protect, atoms numbered from 1, e.g. '2-1' or '1-4,2-5'")
    zpe.add_argument("--zpe", metavar="E,...",
                     help="zero-point energy of each bond (one value for all, or one per bond)")
    zpe.add_argument("--zpe-unit", default="ev", help="unit of --zpe (default ev)")
    zpe.add_argument("--tau", metavar="FS,...",
                     help="averaging interval of each bond in fs (one value for all, or one per bond)")
    zpe.add_argument("--threshold", type=float, default=0.0005,
                     help="epsilon of eq 6 (default 0.0005)")
    zpe.add_argument("--threshold-unit", default="hartree", help="unit of --threshold (default hartree)")
    zpe.add_argument("--f", type=float, nargs=4, default=[100.0, 100.0, 1.0, 1.0],
                     metavar=("F1", "F2", "F3", "F4"),
                     help="weights of the restraint cost in atomic units (default 100 100 1 1)")
    zpe.add_argument("--root", default="published", choices=["published", "sign-matched"],
                     help="root of eq 12 (default published, the + sign)")
    zpe.add_argument("--averaging", default="sharc", choices=["sharc", "mean"],
                     help="time average of the bond energy (default sharc)")
    zpe.add_argument("--initial-guess", default="sharc", choices=["sharc", "zero"],
                     help="start of the L-BFGS optimisation (default sharc: random)")
    zpe.add_argument("--max-cost", type=float, default=float("inf"),
                     help="reject corrections whose final cost is larger (default: never)")
    zpe.add_argument("--zpe-convergence", default="sharc", choices=["sharc", "tight"],
                     help="sharc: SHARC's optimiser tolerances (default); tight: restraints met "
                          "to machine precision")
    zpe.add_argument("--zpe-seed", type=int, default=None,
                     help="seed for the random initial guesses (reproducible runs)")
    return parser


def _numbers(text):
    return [float(x) for x in text.replace(",", " ").split()]


def _ilpzpe_options(args, parser):
    if not args.ilpzpe:
        return None
    if not (args.ah_bonds and args.zpe and args.tau):
        parser.error("--ilpzpe needs --ah-bonds, --zpe and --tau.")
    bonds = []
    for part in args.ah_bonds.split(","):
        try:
            a, h = (int(x) for x in part.split("-"))
        except ValueError:
            parser.error(f"Cannot read the bond {part!r}; use e.g. '2-1'.")
        bonds.append((a, h))
    zpe, tau = _numbers(args.zpe), _numbers(args.tau)
    for name, values in (("--zpe", zpe), ("--tau", tau)):
        if len(values) not in (1, len(bonds)):
            parser.error(f"{name} needs one value or one per bond ({len(bonds)}).")
    return {"ah_bonds": bonds, "zpe": zpe if len(zpe) > 1 else zpe[0],
            "tau_fs": tau if len(tau) > 1 else tau[0], "zpe_unit": args.zpe_unit,
            "threshold": args.threshold, "threshold_unit": args.threshold_unit,
            "f": tuple(args.f), "root": args.root, "averaging": args.averaging,
            "initial_guess": args.initial_guess, "max_cost": args.max_cost,
            "convergence": args.zpe_convergence, "seed": args.zpe_seed}


def main(argv=None, out=sys.stdout):
    parser = build_parser()
    args = parser.parse_args(argv)
    ilpzpe = _ilpzpe_options(args, parser)
    results = run_ensemble(args.initial_conditions, args.potential, args.dt, args.steps,
                           args.output, stop=args.stop, save_every=args.save_every,
                           workers=args.workers, first=args.first, count=args.count,
                           skip_finished=args.skip_finished, ilpzpe=ilpzpe)
    deviation = np.array([r["max_deviation_kjmol"] for r in results])
    stopped = sum(r["stopped_by"] is not None for r in results)
    out.write(f"Ran {len(results)} trajectories; {stopped} met the stop condition.\n")
    out.write(f"Largest |E(t) - E(0)| per trajectory: median {np.median(deviation):.2e}, "
              f"worst {deviation.max():.2e} kJ/mol\n")
    if ilpzpe:
        totals = {k: sum(r.get(k, 0) for r in results)
                  for k in ("zpe_checkpoints", "zpe_leaking", "zpe_corrections", "zpe_rejected")}
        out.write(f"iLP-ZPE: {totals['zpe_checkpoints']} checkpoints, {totals['zpe_leaking']} leaking, "
                  f"{totals['zpe_corrections']} corrections applied, {totals['zpe_rejected']} rejected\n")
    out.write(f"Files written to {args.output}/ (summary.dat, traj_*.xyz, traj_*_energies.dat"
              + (", traj_*_zpe.dat" if ilpzpe else "") + ")\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
