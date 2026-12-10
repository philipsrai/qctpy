import io as stringio

import numpy as np
import pytest

from qctpy import cli
from qctpy.core import constants as c
from qctpy.core import elements as el
from qctpy.core import io
from qctpy.core import phase_space as ps
from qctpy.core import potential as pot
from qctpy.sampling.ebk_diatomic import (curve_from_potential, morse, sample_ebk_diatomic,
                                         solve_ebk)

from conftest import DATA

HF = (590.0, 0.9168, 2.2266)                     # KJ/MOL, ANGSTROM, 1/ANGSTROM
SYMBOLS = ["H", "F"]


def reduced_mass_au():
    m = np.array([el.mass_of(s) for s in SYMBOLS]) * c.AMU_TO_AU
    return m.prod() / m.sum()


def ks_distance(sorted_values, cdf):
    n = len(sorted_values)
    return np.max(np.abs(np.arange(1, n + 1) / n - cdf(sorted_values)))


# QUANTISATION

def test_every_morse_level_is_exact():
    # EBK IS EXACT FOR A MORSE OSCILLATOR WITH J = 0.
    mu = reduced_mass_au()
    d = HF[0] * c.KJMOL_TO_HARTREE
    alpha = HF[2] / c.ANGSTROM_TO_BOHR
    omega = alpha * np.sqrt(2 * d / mu)
    v_max = int(np.floor(2 * d / omega - 0.5))
    curve = morse(*HF)
    for v in range(v_max + 1):
        state = solve_ebk(curve, mu, v, 0, HF[1] * c.ANGSTROM_TO_BOHR)
        exact = omega * (v + 0.5) - (omega * (v + 0.5)) ** 2 / (4 * d)
        assert state["energy"] == pytest.approx(exact, abs=1e-9 * omega)
    with pytest.raises(RuntimeError):
        solve_ebk(curve, mu, v_max + 1, 0, HF[1] * c.ANGSTROM_TO_BOHR)


def test_rotation_raises_the_energy_and_stretches_the_bond():
    mu = reduced_mass_au()
    curve = morse(*HF)
    r0 = HF[1] * c.ANGSTROM_TO_BOHR
    j0, j20 = solve_ebk(curve, mu, 1, 0, r0), solve_ebk(curve, mu, 1, 20, r0)
    assert j20["energy"] > j0["energy"]
    assert j20["r_outer"] > j0["r_outer"]
    assert j20["angular_momentum"] == pytest.approx(np.sqrt(20 * 21))


def test_negative_quanta_are_refused():
    with pytest.raises(ValueError):
        solve_ebk(morse(*HF), reduced_mass_au(), -1, 0, 1.7)


# THE SAMPLED MOLECULES

@pytest.fixture(scope="module")
def excited():
    return sample_ebk_diatomic(SYMBOLS, 3, 12, morse(*HF), n_samples=4000, seed=1,
                               r_guess_angstrom=HF[1])


def test_each_sample_has_exactly_the_ebk_energy(excited):
    curve = morse(*HF)
    masses = np.array([el.mass_of(s) for s in SYMBOLS])
    for s in excited["samples"][:300]:
        r = np.linalg.norm(s["coordinates"][1] - s["coordinates"][0]) * c.ANGSTROM_TO_BOHR
        e = (curve(r) + ps.kinetic_energy(masses, s["velocities"])) * c.HARTREE_TO_KJMOL
        assert e == pytest.approx(excited["energy_kjmol"], rel=1e-10)


def test_angular_momentum_centre_of_mass_and_momentum(excited):
    masses = np.array([el.mass_of(s) for s in SYMBOLS])
    for s in excited["samples"][:300]:
        l = ps.angular_momentum(s["coordinates"], masses, s["velocities"])
        bond = s["coordinates"][1] - s["coordinates"][0]
        assert np.linalg.norm(l) == pytest.approx(np.sqrt(12 * 13), rel=1e-9)
        assert abs(np.dot(l, bond)) < 1e-8 * np.linalg.norm(l) * np.linalg.norm(bond)
        assert np.allclose(masses @ s["coordinates"], 0.0, atol=1e-10)
        assert np.allclose(ps.linear_momentum(masses, s["velocities"]), 0.0, atol=1e-10)


def test_orientations_are_uniform(excited):
    bonds = np.array([s["coordinates"][1] - s["coordinates"][0] for s in excited["samples"]])
    cos_theta = np.sort(bonds[:, 2] / np.linalg.norm(bonds, axis=1))
    phi = np.sort(np.arctan2(bonds[:, 1], bonds[:, 0]))
    critical = 1.63 / np.sqrt(len(bonds))
    assert ks_distance(cos_theta, lambda x: (x + 1) / 2) < critical
    assert ks_distance(phi, lambda x: (x + np.pi) / (2 * np.pi)) < critical


def test_bond_length_follows_the_classical_density_of_a_harmonic_oscillator():
    # FOR V = K (r - r_e)^2 / 2 AND J = 0 THE BOND LENGTH HAS THE ARCSINE DISTRIBUTION.
    k, r_e = 0.4, 1.8

    def harmonic(r):
        return 0.5 * k * (np.asarray(r) - r_e) ** 2

    result = sample_ebk_diatomic(SYMBOLS, 2, 0, harmonic, n_samples=20000, seed=2,
                                 r_guess_angstrom=r_e * c.BOHR_TO_ANGSTROM)
    r = np.sort([s["bond_length_angstrom"] for s in result["samples"]])
    lo, hi = result["r_inner_angstrom"], result["r_outer_angstrom"]
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    cdf = lambda x: 0.5 + np.arcsin(np.clip((x - mid) / half, -1, 1)) / np.pi
    assert ks_distance(r, cdf) < 1.63 / np.sqrt(r.size)


@pytest.mark.parametrize("shift", [-0.5, 3.0])
def test_results_do_not_depend_on_the_zero_of_energy(shift):
    # THE OLD ACCEPTANCE TEST FAILED FOR A NEGATIVE WELL AND WENT UNIFORM FOR A RAISED ONE.
    base = morse(*HF)
    shifted = lambda r: base(r) + shift
    a = sample_ebk_diatomic(SYMBOLS, 4, 6, base, n_samples=50, seed=3, r_guess_angstrom=HF[1])
    b = sample_ebk_diatomic(SYMBOLS, 4, 6, shifted, n_samples=50, seed=3, r_guess_angstrom=HF[1])
    assert b["energy_kjmol"] == pytest.approx(a["energy_kjmol"], rel=1e-9)
    for x, y in zip(a["samples"], b["samples"]):
        assert np.allclose(x["coordinates"], y["coordinates"], atol=1e-8)


def test_python_potential_gives_the_same_curve():
    curve = curve_from_potential(pot.load_potential(DATA / "hf_morse.py"), SYMBOLS)
    reference = morse(*HF)
    for r in (1.2, 1.73, 2.5, 4.0):
        assert curve(r) == pytest.approx(reference(r), rel=1e-12)


def test_two_atoms_required():
    with pytest.raises(ValueError):
        sample_ebk_diatomic(["H", "F", "H"], 0, 0, morse(*HF))


def test_command_line(tmp_path):
    out_file, log = tmp_path / "ic.xyz", stringio.StringIO()
    cli.main(["ebk-diatomic", str(DATA.parent.parent / "examples" / "hf" / "hf.xyz"),
              "--morse", "590", "0.9168", "2.2266", "--v", "1", "--J", "3",
              "-n", "5", "--seed", "1", "-o", str(out_file)], out=log)
    assert "State v = 1, J = 3" in log.getvalue()
    symbols, samples = io.read_initial_conditions(out_file)
    assert symbols == SYMBOLS and len(samples) == 5


def test_command_line_needs_one_curve(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["ebk-diatomic", str(DATA.parent.parent / "examples" / "hf" / "hf.xyz"),
                  "--v", "0"], out=stringio.StringIO())
