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
from qctpy.sampling.thermal import (boltzmann_ratio, mean_thermal_energy, sample_quanta,
                                    sample_thermal)

from conftest import DATA

SYMBOLS = ["O", "H", "H"]


def kelvin_for_ratio(frequency_cm1, hw_over_kt):
    """Temperature at which hbar omega / k_B T takes the given value."""
    return frequency_cm1 * c.CM1_TO_HARTREE / (c.BOLTZMANN_HARTREE_K * hw_over_kt)


@pytest.mark.parametrize("hw_over_kt", [0.3, 1.0, 3.0])
def test_quanta_follow_the_boltzmann_distribution(hw_over_kt):
    rng = np.random.default_rng(1)
    f = 1000.0
    t = kelvin_for_ratio(f, hw_over_kt)
    n = np.array([sample_quanta([f], t, rng)[0] for _ in range(100000)])
    x = np.exp(-hw_over_kt)
    for level in range(4):
        expected = (1 - x) * x ** level
        sigma = np.sqrt(expected * (1 - expected) / n.size)
        assert np.mean(n == level) == pytest.approx(expected, abs=5 * sigma)
    assert n.mean() == pytest.approx(x / (1 - x), rel=0.03)


def test_shifted_formula_used_by_sharc_mn_fails_the_same_check():
    # SHARC-MN 3.0 STATE_SELECTED.PY (VIBSELECT = 2) DRAWS n = INT(-LN(R) KT / HW) - 1, CLAMPED AT 0.
    # ITS MEAN IS x^2/(1-x), A FACTOR x TOO SMALL. GUARD THAT OUR CHECK WOULD CATCH IT.
    rng = np.random.default_rng(2)
    x = np.exp(-1.0)
    n = np.maximum(np.floor(-np.log(1.0 - rng.random(100000))) - 1, 0)
    assert n.mean() == pytest.approx(x * x / (1 - x), rel=0.03)
    assert abs(n.mean() - x / (1 - x)) > 0.3


def test_zero_temperature_gives_the_ground_state(water):
    result = sample_thermal(water["coordinates"], water["masses"], water["hessian"],
                            temperature=0.0, n_samples=20, seed=3)
    zpe = nm.zero_point_energy(result["modes"]["frequencies_cm1"]) * c.HARTREE_TO_KJMOL
    for s in result["samples"]:
        assert np.all(s["quanta"] == 0)
        assert s["vibrational_energy_kjmol"] == pytest.approx(zpe, rel=1e-12)


def test_mean_energy_matches_the_exact_thermal_average(water):
    result = sample_thermal(water["coordinates"], water["masses"], water["hessian"],
                            temperature=2500.0, n_samples=20000, seed=4)
    sampled = np.mean([s["mode_energies_kjmol"] for s in result["samples"]], axis=0)
    assert sampled == pytest.approx(result["mean_energy_per_mode_kjmol"], rel=0.02)


def test_mean_energy_limits():
    f = np.array([100.0, 1000.0, 3000.0])
    assert mean_thermal_energy(f, 0.0) == pytest.approx(0.5 * f * c.CM1_TO_HARTREE)
    # HIGH TEMPERATURE: <E> -> K_B T, THE CLASSICAL EQUIPARTITION VALUE.
    t = 1.0e6
    assert mean_thermal_energy(f, t) == pytest.approx(c.BOLTZMANN_HARTREE_K * t, rel=1e-5)


def test_each_sample_has_the_harmonic_energy_of_its_quanta(water):
    result = sample_thermal(water["coordinates"], water["masses"], water["hessian"],
                            temperature=3000.0, n_samples=100, seed=5)
    for s in result["samples"]:
        e = ps.harmonic_energy(s["coordinates"], water["coordinates"], water["masses"],
                               s["velocities"], water["hessian"]) * c.HARTREE_TO_KJMOL
        assert e == pytest.approx(s["vibrational_energy_kjmol"], rel=1e-6)
        assert np.allclose(ps.linear_momentum(water["masses"], s["velocities"]), 0.0, atol=1e-10)


def test_anharmonic_thermal_samples_are_exact_on_the_surface():
    energy = pot.load_potential(DATA / "water_model.py")
    xyz = pot.load_potential(DATA / "water_model.py", function="equilibrium")()
    masses = np.array([el.mass_of(s) for s in SYMBOLS])
    hessian = pot.numerical_hessian(energy, SYMBOLS, xyz)
    result = sample_thermal(xyz, masses, hessian, temperature=4000.0, n_samples=60, seed=6,
                            potential=energy, symbols=SYMBOLS)
    v0 = energy(SYMBOLS, xyz)
    for s in result["samples"]:
        e = (energy(SYMBOLS, s["coordinates"]) - v0
             + ps.kinetic_energy(masses, s["velocities"])) * c.HARTREE_TO_KJMOL
        assert e == pytest.approx(s["vibrational_energy_kjmol"], rel=1e-10)


def test_seed_makes_results_reproducible(water):
    runs = [sample_thermal(water["coordinates"], water["masses"], water["hessian"],
                           temperature=1500.0, n_samples=5, seed=7) for _ in range(2)]
    for a, b in zip(runs[0]["samples"], runs[1]["samples"]):
        assert np.array_equal(a["quanta"], b["quanta"])
        assert np.array_equal(a["coordinates"], b["coordinates"])


def test_invalid_input_is_refused():
    with pytest.raises(ValueError):
        boltzmann_ratio([1000.0], -5.0)
    with pytest.raises(ValueError):
        boltzmann_ratio([-200.0, 1000.0], 300.0)


def test_command_line(tmp_path):
    out_file, log = tmp_path / "ic.xyz", stringio.StringIO()
    cli.main(["thermal", str(DATA / "water.fchk"), "--temperature", "300", "-n", "6",
              "--seed", "1", "-o", str(out_file)], out=log)
    assert "vibrational temperature 300 K" in log.getvalue()
    assert len(io.read_initial_conditions(out_file)[1]) == 6
