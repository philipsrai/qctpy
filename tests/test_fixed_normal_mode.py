import io as stringio

import numpy as np
import pytest

from qctpy import cli
from qctpy.core import constants as c
from qctpy.core import elements as el
from qctpy.core import io
from qctpy.core import normal_modes as nm
from qctpy.core import phase_space as ps
from qctpy.core import potential as pot
from qctpy.sampling.fixed_normal_mode import (parse_quanta, quanta_to_energies,
                                              sample_fixed_normal_mode)

from conftest import DATA

SYMBOLS = ["O", "H", "H"]


@pytest.fixture(scope="module")
def model():
    """Anharmonic water model: equilibrium, masses, potential and numerical Hessian."""
    energy = pot.load_potential(DATA / "water_model.py")
    xyz = pot.load_potential(DATA / "water_model.py", function="equilibrium")()
    masses = np.array([el.mass_of(s) for s in SYMBOLS])
    return {"energy": energy, "coordinates": xyz, "masses": masses,
            "hessian": pot.numerical_hessian(energy, SYMBOLS, xyz)}


def project_mode_energies(sample, equilibrium, masses, mode_data):
    """Harmonic energy found in each normal mode of a sample (Hartree)."""
    m = np.repeat(masses * c.AMU_TO_AU, 3)
    dx = ((sample["coordinates"] - equilibrium) * c.ANGSTROM_TO_BOHR).ravel()
    v = (sample["velocities"] * c.ANGSTROM_FS_TO_AU_VELOCITY).ravel()
    out = []
    for ck, mu, f in zip(mode_data["modes"], mode_data["reduced_masses"], mode_data["frequencies_cm1"]):
        mu_au, omega, u = mu * c.AMU_TO_AU, f * c.CM1_TO_OMEGA_AU, ck.ravel()
        q, qdot = np.sum(m * dx * u) / mu_au, np.sum(m * v * u) / mu_au
        out.append(0.5 * mu_au * (qdot ** 2 + omega ** 2 * q ** 2))
    return np.array(out)


# QUANTUM NUMBERS AND ENERGIES

def test_quanta_to_energies():
    e = quanta_to_energies([0, 1, 2], [1000.0, 2000.0, 3000.0])
    assert e * c.HARTREE_TO_CM1 == pytest.approx([500.0, 3000.0, 7500.0])
    e = quanta_to_energies([0, 1, 2], [1000.0, 2000.0, 3000.0], include_zero_point=False)
    assert e * c.HARTREE_TO_CM1 == pytest.approx([0.0, 2000.0, 6000.0])


def test_parse_quanta_formats_and_errors():
    assert np.array_equal(parse_quanta(0, 3), [0, 0, 0])
    assert np.array_equal(parse_quanta("0, 0 3", 3), [0, 0, 3])
    assert np.array_equal(parse_quanta([1, 2, 3], 3), [1, 2, 3])
    with pytest.raises(ValueError):
        parse_quanta([1, 2], 3)
    with pytest.raises(ValueError):
        quanta_to_energies([-1, 0, 0], [1.0, 2.0, 3.0])


# HARMONIC SCHEME

def test_harmonic_ground_state_carries_the_zero_point_energy(water):
    result = sample_fixed_normal_mode(water["coordinates"], water["masses"], water["hessian"],
                                      quanta=0, n_samples=100, seed=1)
    zpe = nm.zero_point_energy(result["modes"]["frequencies_cm1"])
    assert result["total_energy_kjmol"] == pytest.approx(zpe * c.HARTREE_TO_KJMOL, rel=1e-12)
    for s in result["samples"]:
        e = ps.harmonic_energy(s["coordinates"], water["coordinates"], water["masses"],
                               s["velocities"], water["hessian"])
        assert e == pytest.approx(zpe, rel=1e-6)


def test_harmonic_puts_the_requested_energy_in_each_mode(water):
    result = sample_fixed_normal_mode(water["coordinates"], water["masses"], water["hessian"],
                                      quanta=[0, 0, 2], n_samples=50, seed=2)
    expected = quanta_to_energies([0, 0, 2], result["modes"]["frequencies_cm1"])
    for s in result["samples"]:
        found = project_mode_energies(s, water["coordinates"], water["masses"], result["modes"])
        assert found == pytest.approx(expected, rel=1e-6)


# ANHARMONIC STATE-SELECTED SCHEME

@pytest.mark.parametrize("quanta", [[0, 0, 0], [0, 1, 0], [0, 3, 0], [2, 0, 4]])
def test_anharmonic_energy_on_the_real_surface_is_exact(model, quanta):
    result = sample_fixed_normal_mode(model["coordinates"], model["masses"], model["hessian"],
                                      quanta=quanta, n_samples=40, seed=3,
                                      potential=model["energy"], symbols=SYMBOLS)
    v0 = model["energy"](SYMBOLS, model["coordinates"])
    target = result["total_energy_kjmol"] / c.HARTREE_TO_KJMOL
    for s in result["samples"]:
        e = model["energy"](SYMBOLS, s["coordinates"]) - v0 + ps.kinetic_energy(model["masses"],
                                                                                s["velocities"])
        assert e == pytest.approx(target, rel=1e-10)
        assert s["energy_on_surface_kjmol"] == pytest.approx(result["total_energy_kjmol"], rel=1e-10)


def test_harmonic_sampling_misses_the_real_surface_energy(model):
    result = sample_fixed_normal_mode(model["coordinates"], model["masses"], model["hessian"],
                                      quanta=[0, 3, 0], n_samples=200, seed=4)
    v0 = model["energy"](SYMBOLS, model["coordinates"])
    target = result["total_energy_kjmol"] / c.HARTREE_TO_KJMOL
    errors = [model["energy"](SYMBOLS, s["coordinates"]) - v0
              + ps.kinetic_energy(model["masses"], s["velocities"]) - target
              for s in result["samples"]]
    assert np.max(np.abs(errors)) * c.HARTREE_TO_KJMOL > 1.0


def test_anharmonic_scheme_reduces_to_harmonic_on_a_quadratic_surface(water):
    # ON AN EXACTLY QUADRATIC SURFACE EVERY MODE MUST END UP WITH EXACTLY ITS OWN ENERGY.
    x0 = water["coordinates"].ravel() * c.ANGSTROM_TO_BOHR

    def quadratic(symbols, coordinates):
        dx = np.asarray(coordinates).ravel() * c.ANGSTROM_TO_BOHR - x0
        return 0.5 * dx @ water["hessian"] @ dx

    result = sample_fixed_normal_mode(water["coordinates"], water["masses"], water["hessian"],
                                      quanta=[1, 0, 2], n_samples=30, seed=5,
                                      potential=quadratic, symbols=SYMBOLS)
    expected = quanta_to_energies([1, 0, 2], result["modes"]["frequencies_cm1"])
    for s in result["samples"]:
        assert s["n_shrinks"] == 0
        found = project_mode_energies(s, water["coordinates"], water["masses"], result["modes"])
        assert found == pytest.approx(expected, rel=1e-6)


def test_anharmonic_samples_have_no_net_momentum_and_fixed_centre_of_mass(model):
    result = sample_fixed_normal_mode(model["coordinates"], model["masses"], model["hessian"],
                                      quanta=[1, 2, 1], n_samples=30, seed=6,
                                      potential=model["energy"], symbols=SYMBOLS)
    m = model["masses"]
    com0 = m @ model["coordinates"] / m.sum()
    for s in result["samples"]:
        assert np.allclose(ps.linear_momentum(m, s["velocities"]), 0.0, atol=1e-10)
        assert np.allclose(m @ s["coordinates"] / m.sum(), com0, atol=1e-10)


def test_seed_makes_anharmonic_results_reproducible(model):
    runs = [sample_fixed_normal_mode(model["coordinates"], model["masses"], model["hessian"],
                                     quanta=[0, 2, 0], n_samples=3, seed=7,
                                     potential=model["energy"], symbols=SYMBOLS)
            for _ in range(2)]
    for a, b in zip(runs[0]["samples"], runs[1]["samples"]):
        assert np.array_equal(a["coordinates"], b["coordinates"])
        assert np.array_equal(a["velocities"], b["velocities"])


def test_anharmonic_needs_symbols(model):
    with pytest.raises(ValueError):
        sample_fixed_normal_mode(model["coordinates"], model["masses"], model["hessian"],
                                 quanta=0, potential=model["energy"])


# POTENTIAL INTERFACE

def test_numerical_hessian_is_exact_for_a_quadratic_surface(water):
    x0 = water["coordinates"].ravel() * c.ANGSTROM_TO_BOHR

    def quadratic(symbols, coordinates):
        dx = np.asarray(coordinates).ravel() * c.ANGSTROM_TO_BOHR - x0
        return 0.5 * dx @ water["hessian"] @ dx

    h = pot.numerical_hessian(quadratic, SYMBOLS, water["coordinates"])
    assert np.allclose(h, water["hessian"], atol=1e-7)


def test_model_frequencies_are_realistic(model):
    f = nm.compute_normal_modes(model["coordinates"], model["masses"], model["hessian"])
    assert f["frequencies_cm1"] == pytest.approx([1658.7, 3867.9, 3924.2], abs=0.5)


# COMMAND LINE

def test_command_line_harmonic_from_fchk(tmp_path):
    out_file, log = tmp_path / "ic.xyz", stringio.StringIO()
    cli.main(["fixed-normal-mode", str(DATA / "water.fchk"), "--quanta", "0", "0", "1",
              "-n", "4", "--seed", "1", "-o", str(out_file)], out=log)
    assert "Scheme: harmonic" in log.getvalue()
    assert len(io.read_initial_conditions(out_file)[1]) == 4


def test_command_line_anharmonic_from_xyz_and_potential(tmp_path):
    xyz = tmp_path / "w.xyz"
    eq = pot.load_potential(DATA / "water_model.py", function="equilibrium")()
    io.write_initial_conditions(xyz, SYMBOLS, [{"coordinates": eq, "velocities": 0 * eq}])
    out_file, log = tmp_path / "ic.xyz", stringio.StringIO()
    cli.main(["fixed-normal-mode", str(xyz), "--potential", str(DATA / "water_model.py"),
              "--quanta", "0", "2", "0", "-n", "3", "--seed", "2", "-o", str(out_file)], out=log)
    assert "Scheme: anharmonic state-selected" in log.getvalue()
    assert len(io.read_initial_conditions(out_file)[1]) == 3


def test_command_line_xyz_without_potential_is_refused(tmp_path):
    xyz = tmp_path / "w.xyz"
    xyz.write_text("1\n\nH 0 0 0\n")
    with pytest.raises(SystemExit):
        cli.main(["fixed-normal-mode", str(xyz), "--quanta", "0"], out=stringio.StringIO())


# MODE ORDER: A WEAKLY BOUND COMPLEX WITH A STIFF BOND AND LARGE-AMPLITUDE BENDS

NEHF_MODEL = DATA.parent.parent / "examples" / "nehf_model" / "nehf_model.py"


@pytest.fixture(scope="module")
def nehf():
    module = pot.load_module(NEHF_MODEL)
    symbols = ["F", "H", "Ne"]
    x_eq = module.equilibrium()
    masses = np.array([el.mass_of(s) for s in symbols])
    return module.energy, symbols, x_eq, masses, pot.numerical_hessian(module.energy, symbols, x_eq)


def _kinetic_energy_across_hf(sample, masses):
    from qctpy.analysis import bond_report
    return bond_report(sample["coordinates"], sample["velocities"], masses, 0, 1)[2]


def test_random_mode_order_moves_stretch_energy_into_the_bends(nehf):
    energy, symbols, x_eq, masses, hessian = nehf
    result = sample_fixed_normal_mode(x_eq, masses, hessian, 0, n_samples=40, seed=1,
                                      potential=energy, symbols=symbols)
    across = [_kinetic_energy_across_hf(s, masses) for s in result["samples"]]
    # THE TWO BENDS HAVE 0.95 KJ/MOL OF ZPE BETWEEN THEM; SOME SAMPLES GET TEN TIMES MORE.
    assert max(across) > 9.5


def test_ascending_mode_order_keeps_the_energy_in_place(nehf):
    energy, symbols, x_eq, masses, hessian = nehf
    result = sample_fixed_normal_mode(x_eq, masses, hessian, 0, n_samples=40, seed=1,
                                      potential=energy, symbols=symbols, mode_order="ascending")
    across = [_kinetic_energy_across_hf(s, masses) for s in result["samples"]]
    assert max(across) < 2.5
    assert result["method"] == "anharmonic state-selected, ascending mode order"
    total = result["total_energy_kjmol"]
    assert all(abs(s["energy_on_surface_kjmol"] - total) < 1e-8 for s in result["samples"])


def test_invalid_mode_order(nehf):
    energy, symbols, x_eq, masses, hessian = nehf
    with pytest.raises(ValueError, match="mode_order"):
        sample_fixed_normal_mode(x_eq, masses, hessian, 0, potential=energy, symbols=symbols,
                                 mode_order="descending")


def test_command_line_mode_order(tmp_path):
    out = stringio.StringIO()
    cli.main(["fixed-normal-mode", str(NEHF_MODEL.with_suffix(".xyz")), "--potential", str(NEHF_MODEL),
              "--quanta", "0", "-n", "2", "--seed", "1", "--mode-order", "ascending",
              "-o", str(tmp_path / "ic.xyz")], out=out)
    assert "ascending mode order" in out.getvalue()
