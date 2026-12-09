"""Command-line interface: qctpy-sample METHOD INPUT [options].

Example
    qctpy-sample microcanonical water.fchk --energy 50 --unit kjmol -n 100 --seed 1
"""

import argparse
import sys

import numpy as np

from .core import constants as c
from .core import io
from .core import normal_modes as nm
from .sampling.microcanonical import sample_microcanonical


def _load_system(path):
    """Geometry, masses and Hessian from a Gaussian .fchk file."""
    if not path.lower().endswith((".fchk", ".fch")):
        raise SystemExit("INPUT must be a Gaussian .fchk file from a frequency calculation.")
    data = io.read_fchk(path)
    if data["hessian"] is None:
        raise SystemExit(f"{path} contains no Hessian. Run a Gaussian 'freq' job and formchk it.")
    return data


def _print_modes(mode_data, out):
    freqs = mode_data["frequencies_cm1"]
    out.write(f"Normal modes ({'linear' if mode_data['linear'] else 'non-linear'} molecule):\n")
    for i, (f, mu) in enumerate(zip(freqs, mode_data["reduced_masses"]), start=1):
        label = f"{abs(f):10.2f}i" if f < 0 else f"{f:10.2f} "
        out.write(f"  mode {i:3d}  {label} cm^-1   reduced mass {mu:8.4f} amu\n")
    zpe = nm.zero_point_energy(freqs)
    out.write(f"Harmonic zero-point energy: {zpe * c.HARTREE_TO_KJMOL:.4f} kJ/mol "
              f"({zpe * c.HARTREE_TO_EV:.4f} eV)\n")


def _run_microcanonical(args, out):
    system = _load_system(args.input)
    result = sample_microcanonical(system["coordinates"], system["masses"], system["hessian"],
                                   total_energy=args.energy, unit=args.unit,
                                   n_samples=args.n_samples, seed=args.seed)
    _print_modes(result["modes"], out)
    out.write(f"Total vibrational energy per sample: {result['total_energy_kjmol']:.4f} kJ/mol\n")
    mean = np.mean([s["mode_energies_kjmol"] for s in result["samples"]], axis=0)
    out.write("Mean energy per sampled mode (kJ/mol): "
              + " ".join(f"{e:.3f}" for e in mean) + "\n")
    io.write_initial_conditions(args.output, system["symbols"], result["samples"],
                                comment="method=microcanonical")
    out.write(f"Wrote {len(result['samples'])} initial conditions to {args.output}\n")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="qctpy-sample",
        description="Generate initial conditions for quasiclassical trajectories.")
    sub = parser.add_subparsers(dest="method", required=True)

    micro = sub.add_parser("microcanonical",
                           help="fixed total vibrational energy, uniform over all partitions")
    micro.add_argument("input", help="Gaussian .fchk file from a frequency calculation")
    micro.add_argument("--energy", type=float, required=True,
                       help="total vibrational energy to distribute")
    micro.add_argument("--unit", default="kjmol",
                       help="energy unit: kjmol (default), kcalmol, ev, cm-1, hartree")
    micro.add_argument("-n", "--n-samples", type=int, default=1,
                       help="number of initial conditions (default 1)")
    micro.add_argument("--seed", type=int, default=None,
                       help="random seed for reproducible results")
    micro.add_argument("-o", "--output", default="initial_conditions.xyz",
                       help="output file (default initial_conditions.xyz)")
    micro.set_defaults(run=_run_microcanonical)
    return parser


def main(argv=None, out=sys.stdout):
    args = build_parser().parse_args(argv)
    args.run(args, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
