"""Command-line interface: qctpy-sample METHOD INPUT [options].

INPUT is either
    a Gaussian .fchk file from a frequency calculation (geometry, masses, Hessian), or
    an .xyz file together with --potential FILE.py, whose energy(symbols, coordinates)
    function supplies energies; the Hessian is then computed numerically.

Examples
    qctpy-sample microcanonical water.fchk --energy 50 -n 100 --seed 1
    qctpy-sample fixed-normal-mode water.fchk --quanta 0 0 1 -n 100
    qctpy-sample fixed-normal-mode water.xyz --potential water_model.py --quanta 0 2 0
    qctpy-sample thermal water.fchk --temperature 300 -n 100
    qctpy-sample wigner water.fchk -n 100
    qctpy-sample thermal water.fchk --temperature 300 --rotational-temperature 300 -n 100
    qctpy-sample ebk-diatomic hf.xyz --morse 590 0.9168 2.2266 --v 2 --J 5 -n 100 -o hf_states.xyz
    qctpy-sample bimolecular --reactant-a h.xyz --reactant-b hf_states.xyz \
        --separation 8 --b-max 3 --energy 20 -n 100

Every normal-mode method accepts --rotational-temperature T to add thermal rotation.
"""

import argparse
import sys

import numpy as np

from .core import constants as c
from .core import elements as el
from .core import io
from .core import normal_modes as nm
from .core import potential as pot
from .sampling import ebk_diatomic
from .sampling.bimolecular import sample_bimolecular
from .sampling.fixed_normal_mode import sample_fixed_normal_mode
from .sampling.microcanonical import sample_microcanonical
from .sampling.thermal import sample_thermal
from .sampling.rotation import mean_rotational_energy, sample_rotation
from .sampling.wigner import sample_wigner


def _load_system(args):
    """Symbols, coordinates, masses, Hessian and (optionally) the potential."""
    potential = pot.load_potential(args.potential) if args.potential else None
    path = args.input.lower()
    if path.endswith((".fchk", ".fch")):
        system = io.read_fchk(args.input)
        if system["hessian"] is None:
            raise SystemExit(f"{args.input} contains no Hessian. Run a Gaussian 'freq' job "
                             "and formchk it.")
    elif path.endswith(".xyz"):
        if potential is None:
            raise SystemExit("An .xyz input needs --potential FILE.py to compute the Hessian.")
        symbols, coordinates = io.read_xyz(args.input)
        system = {"symbols": symbols, "coordinates": coordinates,
                  "masses": np.array([el.mass_of(s) for s in symbols])}
        system["hessian"] = pot.numerical_hessian(potential, symbols, coordinates)
    else:
        raise SystemExit("INPUT must be a .fchk file, or an .xyz file with --potential.")
    system["potential"] = potential
    return system


def _print_modes(mode_data, out):
    freqs = mode_data["frequencies_cm1"]
    out.write(f"Normal modes ({'linear' if mode_data['linear'] else 'non-linear'} molecule):\n")
    for i, (f, mu) in enumerate(zip(freqs, mode_data["reduced_masses"]), start=1):
        label = f"{abs(f):10.2f}i" if f < 0 else f"{f:10.2f} "
        out.write(f"  mode {i:3d}  {label} cm^-1   reduced mass {mu:8.4f} amu\n")
    zpe = nm.zero_point_energy(freqs)
    out.write(f"Harmonic zero-point energy: {zpe * c.HARTREE_TO_KJMOL:.4f} kJ/mol "
              f"({zpe * c.HARTREE_TO_EV:.4f} eV)\n")


def _write(args, system, result, method, out):
    if args.rotational_temperature is not None:
        # A SEPARATE RANDOM STREAM, SO ADDING ROTATION LEAVES THE VIBRATIONAL SAMPLES UNCHANGED.
        rng = np.random.default_rng(None if args.seed is None else [args.seed, 1])
        linear = result["modes"]["linear"]
        result["samples"] = sample_rotation(result["samples"], system["masses"],
                                            args.rotational_temperature, seed=rng, linear=linear)
        sampled = np.mean([s["rotational_energy_kjmol"] for s in result["samples"]])
        out.write(f"Rotation at {args.rotational_temperature:g} K "
                  f"({'linear' if linear else 'non-linear'} rotor): mean energy "
                  f"{sampled:.3f} kJ/mol, exact "
                  f"{mean_rotational_energy(args.rotational_temperature, linear):.3f} kJ/mol\n")
        method += f" rotation T={args.rotational_temperature:g}K"
    io.write_initial_conditions(args.output, system["symbols"], result["samples"],
                                comment=f"method={method}", masses=system.get("masses"))
    out.write(f"Wrote {len(result['samples'])} initial conditions to {args.output}\n")


def _run_microcanonical(args, out):
    system = _load_system(args)
    result = sample_microcanonical(system["coordinates"], system["masses"], system["hessian"],
                                   total_energy=args.energy, unit=args.unit,
                                   n_samples=args.n_samples, seed=args.seed)
    _print_modes(result["modes"], out)
    out.write(f"Total vibrational energy per sample: {result['total_energy_kjmol']:.4f} kJ/mol\n")
    mean = np.mean([s["mode_energies_kjmol"] for s in result["samples"]], axis=0)
    out.write("Mean energy per sampled mode (kJ/mol): "
              + " ".join(f"{e:.3f}" for e in mean) + "\n")
    _write(args, system, result, "microcanonical", out)


def _run_fixed_normal_mode(args, out):
    system = _load_system(args)
    anharmonic = system["potential"] is not None and not args.harmonic
    result = sample_fixed_normal_mode(
        system["coordinates"], system["masses"], system["hessian"],
        quanta=" ".join(args.quanta), n_samples=args.n_samples, seed=args.seed,
        include_zero_point=not args.no_zero_point,
        potential=system["potential"] if anharmonic else None, symbols=system["symbols"],
        mode_order=args.mode_order)
    _print_modes(result["modes"], out)
    out.write(f"Scheme: {result['method']}\n")
    out.write("Quantum numbers: " + " ".join(f"{n:g}" for n in result["quanta"]) + "\n")
    out.write(f"Vibrational energy per sample: {result['total_energy_kjmol']:.4f} kJ/mol\n")
    if anharmonic:
        shrinks = sum(s["n_shrinks"] for s in result["samples"])
        out.write(f"Displacements shortened by 10 % to fit the surface: {shrinks} times\n")
    _write(args, system, result, f"fixed-normal-mode ({result['method']})", out)


def _run_thermal(args, out):
    system = _load_system(args)
    anharmonic = system["potential"] is not None and not args.harmonic
    result = sample_thermal(system["coordinates"], system["masses"], system["hessian"],
                            temperature=args.temperature, n_samples=args.n_samples,
                            seed=args.seed,
                            potential=system["potential"] if anharmonic else None,
                            symbols=system["symbols"], mode_order=args.mode_order)
    _print_modes(result["modes"], out)
    out.write(f"Scheme: {result['method']}, vibrational temperature {args.temperature:g} K\n")
    sampled = np.mean([s["mode_energies_kjmol"] for s in result["samples"]], axis=0)
    out.write("Mean energy per mode (kJ/mol), sampled: "
              + " ".join(f"{e:.3f}" for e in sampled) + "\n")
    out.write("Mean energy per mode (kJ/mol), exact:   "
              + " ".join(f"{e:.3f}" for e in result["mean_energy_per_mode_kjmol"]) + "\n")
    _write(args, system, result, f"thermal T={args.temperature:g}K ({result['method']})", out)


def _run_wigner(args, out):
    system = _load_system(args)
    result = sample_wigner(system["coordinates"], system["masses"], system["hessian"],
                           temperature=args.temperature, n_samples=args.n_samples,
                           seed=args.seed, potential=system["potential"],
                           symbols=system["symbols"])
    _print_modes(result["modes"], out)
    state = "ground state" if args.temperature == 0 else f"temperature {args.temperature:g} K"
    out.write(f"Wigner distribution, {state}\n")
    sampled = np.mean([s["mode_energies_kjmol"] for s in result["samples"]], axis=0)
    out.write("Mean energy per mode (kJ/mol), sampled: "
              + " ".join(f"{e:.3f}" for e in sampled) + "\n")
    out.write("Mean energy per mode (kJ/mol), exact:   "
              + " ".join(f"{e:.3f}" for e in result["mean_energy_per_mode_kjmol"]) + "\n")
    _write(args, system, result, f"wigner T={args.temperature:g}K", out)


def _run_ebk_diatomic(args, out):
    symbols, coordinates = io.read_xyz(args.input)
    if len(symbols) != 2:
        raise SystemExit("ebk-diatomic needs an .xyz file with exactly two atoms.")
    if (args.morse is None) == (args.potential is None):
        raise SystemExit("Give exactly one of --morse D_E R_E A or --potential FILE.py.")
    if args.morse is not None:
        curve = ebk_diatomic.morse(*args.morse)
    else:
        curve = ebk_diatomic.curve_from_potential(pot.load_potential(args.potential), symbols)
    r0 = float(np.linalg.norm(coordinates[1] - coordinates[0]))
    result = ebk_diatomic.sample_ebk_diatomic(symbols, args.v, args.J, curve,
                                              n_samples=args.n_samples, seed=args.seed,
                                              r_guess_angstrom=r0)
    out.write(f"{symbols[0]}{symbols[1]}: r_e = {result['r_e_angstrom']:.5f} A, harmonic "
              f"frequency {result['harmonic_frequency_cm1']:.2f} cm^-1, reduced mass "
              f"{result['reduced_mass_amu']:.5f} amu\n")
    out.write(f"State v = {args.v:g}, J = {args.J:g}: EBK energy {result['energy_kjmol']:.4f} kJ/mol "
              f"above the minimum, turning points {result['r_inner_angstrom']:.4f} to "
              f"{result['r_outer_angstrom']:.4f} A, |L| = {result['angular_momentum']:.4f} hbar\n")
    args.rotational_temperature = None
    masses = np.array([el.mass_of(s) for s in symbols])
    _write(args, {"symbols": symbols, "masses": masses}, result,
           f"ebk-diatomic v={args.v:g} J={args.J:g}", out)


def _load_reactant(path):
    """Symbols, masses and the list of states in an initial-conditions or plain .xyz file."""
    symbols, states = io.read_initial_conditions(path)
    masses = states[0].get("masses")
    if masses is None:
        masses = np.array([el.mass_of(s) for s in symbols])
    return symbols, masses, states


def _run_bimolecular(args, out):
    sym_a, m_a, states_a = _load_reactant(args.reactant_a)
    sym_b, m_b, states_b = _load_reactant(args.reactant_b)
    result = sample_bimolecular(states_a, states_b, m_a, m_b, args.separation,
                                n_samples=args.n_samples, b_max=args.b_max,
                                impact_parameter=args.b, energy=args.energy, unit=args.unit,
                                temperature=args.temperature, seed=args.seed)
    b = np.array([s["impact_parameter_angstrom"] for s in result["samples"]])
    e = np.array([s["collision_energy_kjmol"] for s in result["samples"]])
    out.write(f"Reactant A: {''.join(sym_a)} ({len(states_a)} state(s)), "
              f"reactant B: {''.join(sym_b)} ({len(states_b)} state(s))\n")
    out.write(f"Reduced mass {result['reduced_mass_amu']:.5f} amu, separation "
              f"{args.separation:g} A\n")
    out.write(f"Impact parameter: mean {b.mean():.4f} A"
              + (f" (expected 2/3 b_max = {2 * args.b_max / 3:.4f})" if args.b_max is not None else "")
              + "\n")
    out.write(f"Collision energy: mean {e.mean():.4f} kJ/mol"
              + (f" (expected 2 kT = {2 * c.BOLTZMANN_HARTREE_K * args.temperature * c.HARTREE_TO_KJMOL:.4f})"
                 if args.temperature is not None else "") + "\n")
    io.write_initial_conditions(args.output, sym_a + sym_b, result["samples"],
                                comment="method=bimolecular", masses=np.concatenate([m_a, m_b]))
    out.write(f"Wrote {len(result['samples'])} initial conditions to {args.output}\n")


def _common_arguments(parser):
    parser.add_argument("input", help="Gaussian .fchk file, or .xyz file with --potential")
    parser.add_argument("--potential", metavar="FILE.py",
                        help="Python file defining energy(symbols, coordinates) in Hartree")
    parser.add_argument("-n", "--n-samples", type=int, default=1,
                        help="number of initial conditions (default 1)")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed for reproducible results")
    parser.add_argument("-o", "--output", default="initial_conditions.xyz",
                        help="output file (default initial_conditions.xyz)")
    parser.add_argument("--rotational-temperature", type=float, default=None, metavar="T",
                        help="add thermal rotation at T kelvin (default: no rotation)")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="qctpy-sample",
        description="Generate initial conditions for quasiclassical trajectories.")
    sub = parser.add_subparsers(dest="method", required=True)

    micro = sub.add_parser("microcanonical",
                           help="fixed total vibrational energy, uniform over all partitions")
    _common_arguments(micro)
    micro.add_argument("--energy", type=float, required=True,
                       help="total vibrational energy to distribute")
    micro.add_argument("--unit", default="kjmol",
                       help="energy unit: kjmol (default), kcalmol, ev, cm-1, hartree")
    micro.set_defaults(run=_run_microcanonical)

    fixed = sub.add_parser("fixed-normal-mode",
                           help="chosen vibrational quantum numbers (state-selected)")
    _common_arguments(fixed)
    fixed.add_argument("--quanta", nargs="+", required=True,
                       help="one quantum number per mode in ascending frequency, "
                            "or one number for all modes")
    fixed.add_argument("--no-zero-point", action="store_true",
                       help="leave out the 1/2 hbar omega of each mode")
    fixed.add_argument("--harmonic", action="store_true",
                       help="use the harmonic scheme even when --potential is given")
    fixed.add_argument("--mode-order", choices=("random", "ascending"), default="random",
                       help="anharmonic scheme: order of placing the modes. random "
                       "(ANT, SHARC; default) can move energy from stiff modes into "
                       "soft ones; ascending places the softest first")
    fixed.set_defaults(run=_run_fixed_normal_mode)

    thermal = sub.add_parser("thermal",
                             help="Boltzmann-populated vibrational quanta at a temperature")
    _common_arguments(thermal)
    thermal.add_argument("--temperature", type=float, required=True,
                         help="vibrational temperature in K")
    thermal.add_argument("--harmonic", action="store_true",
                         help="use the harmonic scheme even when --potential is given")
    thermal.add_argument("--mode-order", choices=("random", "ascending"), default="random",
                         help="anharmonic scheme: order of placing the modes. random "
                         "(ANT, SHARC; default) can move energy from stiff modes into "
                         "soft ones; ascending places the softest first")
    thermal.set_defaults(run=_run_thermal)

    wigner = sub.add_parser("wigner",
                            help="Wigner distribution of the ground state or a thermal ensemble")
    _common_arguments(wigner)
    wigner.add_argument("--temperature", type=float, default=0.0,
                        help="temperature in K (default 0: vibrational ground state)")
    wigner.set_defaults(run=_run_wigner)

    ebk = sub.add_parser("ebk-diatomic",
                         help="semiclassical (EBK) rovibrational state of a diatomic")
    ebk.add_argument("input", help=".xyz file with the two atoms near their bond length")
    ebk.add_argument("--v", type=float, required=True, help="vibrational quantum number")
    ebk.add_argument("--J", type=float, default=0.0, help="rotational quantum number (default 0)")
    ebk.add_argument("--morse", type=float, nargs=3, metavar=("D_E", "R_E", "A"),
                     help="Morse curve: D_e in kJ/mol, r_e in Angstrom, a in 1/Angstrom")
    ebk.add_argument("--potential", metavar="FILE.py",
                     help="Python file defining energy(symbols, coordinates) in Hartree")
    ebk.add_argument("-n", "--n-samples", type=int, default=1,
                     help="number of initial conditions (default 1)")
    ebk.add_argument("--seed", type=int, default=None, help="random seed")
    ebk.add_argument("-o", "--output", default="initial_conditions.xyz",
                     help="output file (default initial_conditions.xyz)")
    ebk.set_defaults(run=_run_ebk_diatomic)

    bim = sub.add_parser("bimolecular", help="collision of two separately sampled reactants")
    bim.add_argument("--reactant-a", required=True, metavar="FILE",
                     help="initial conditions of reactant A (output of qctpy-sample), "
                          "or a plain .xyz file for an atom or a molecule at rest")
    bim.add_argument("--reactant-b", required=True, metavar="FILE", help="the same for reactant B")
    bim.add_argument("--separation", type=float, required=True,
                     help="initial centre-of-mass distance, Angstrom")
    impact = bim.add_mutually_exclusive_group(required=True)
    impact.add_argument("--b-max", type=float, help="sample b uniformly over a disc of this radius, Angstrom")
    impact.add_argument("--b", type=float, help="fixed impact parameter, Angstrom")
    collision = bim.add_mutually_exclusive_group(required=True)
    collision.add_argument("--energy", type=float, help="fixed relative collision energy")
    collision.add_argument("--temperature", type=float,
                           help="flux-weighted thermal collision energies at this temperature, K")
    bim.add_argument("--unit", default="kjmol",
                     help="unit of --energy: kjmol (default), kcalmol, ev, cm-1, hartree")
    bim.add_argument("-n", "--n-samples", type=int, default=1,
                     help="number of collisions (default 1)")
    bim.add_argument("--seed", type=int, default=None, help="random seed")
    bim.add_argument("-o", "--output", default="initial_conditions.xyz",
                     help="output file (default initial_conditions.xyz)")
    bim.set_defaults(run=_run_bimolecular)
    return parser


def main(argv=None, out=sys.stdout):
    args = build_parser().parse_args(argv)
    args.run(args, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
