import io as stringio

import numpy as np
import pytest

from qctpy import cli
from qctpy.core import constants as c
from qctpy.core import io
from qctpy.core import phase_space as ps
from qctpy.sampling.microcanonical import partition_energy, sample_microcanonical

from conftest import DATA


def test_partition_sums_exactly_and_is_non_negative():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 7, 30):
        e = partition_energy(5.0, n, rng)
        assert e.sum() == pytest.approx(5.0, rel=1e-14)
        assert np.all(e >= 0)


def test_partition_is_uniform_on_the_simplex():
    # EACH MODE'S SHARE x = E_i/E MUST FOLLOW BETA(1, s-1): CDF 1 - (1 - x)^(s-1).
    rng = np.random.default_rng(1)
    s, n = 5, 40000
    shares = np.array([partition_energy(1.0, s, rng) for _ in range(n)])
    for i in range(s):
        x = np.sort(shares[:, i])
        empirical = np.arange(1, n + 1) / n
        ks = np.max(np.abs(empirical - (1 - (1 - x) ** (s - 1))))
        assert ks < 1.63 / np.sqrt(n)                    # KOLMOGOROV-SMIRNOV AT 1 %
        assert x.mean() == pytest.approx(1 / s, abs=4e-3)


def test_rescaling_random_numbers_would_fail_the_same_test():
    # GUARD THAT THE TEST ABOVE CAN DETECT THE COMMON MISTAKE OF NORMALISING UNIFORM DRAWS.
    rng = np.random.default_rng(2)
    s, n = 5, 40000
    draws = rng.random((n, s))
    x = np.sort((draws / draws.sum(axis=1, keepdims=True))[:, 0])
    ks = np.max(np.abs(np.arange(1, n + 1) / n - (1 - (1 - x) ** (s - 1))))
    assert ks > 1.63 / np.sqrt(n)


def test_every_sample_has_exactly_the_requested_harmonic_energy(water):
    result = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                                   total_energy=50.0, n_samples=200, seed=4)
    for s in result["samples"]:
        e = ps.harmonic_energy(s["coordinates"], water["coordinates"], water["masses"],
                               s["velocities"], water["hessian"])
        assert e * c.HARTREE_TO_KJMOL == pytest.approx(50.0, rel=1e-6)
        assert s["mode_energies_kjmol"].sum() == pytest.approx(50.0, rel=1e-12)


def test_samples_carry_no_net_momentum_and_keep_the_centre_of_mass(water):
    result = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                                   total_energy=100.0, n_samples=50, seed=5)
    m = water["masses"]
    com0 = m @ water["coordinates"] / m.sum()
    for s in result["samples"]:
        assert np.allclose(ps.linear_momentum(m, s["velocities"]), 0.0, atol=1e-10)
        assert np.allclose(m @ s["coordinates"] / m.sum(), com0, atol=1e-10)


def test_mean_mode_energy_is_equal_sharing(water):
    result = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                                   total_energy=30.0, n_samples=20000, seed=6)
    mean = np.mean([s["mode_energies_kjmol"] for s in result["samples"]], axis=0)
    assert mean == pytest.approx([10.0, 10.0, 10.0], rel=0.02)


def test_seed_makes_results_reproducible(water):
    a = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                              total_energy=40.0, n_samples=3, seed=7)
    b = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                              total_energy=40.0, n_samples=3, seed=7)
    for x, y in zip(a["samples"], b["samples"]):
        assert np.array_equal(x["coordinates"], y["coordinates"])
        assert np.array_equal(x["velocities"], y["velocities"])


def test_energy_units(water):
    ev = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                               total_energy=0.5, unit="eV", n_samples=1, seed=8)
    assert ev["total_energy_kjmol"] == pytest.approx(0.5 * c.EV_TO_HARTREE * c.HARTREE_TO_KJMOL)


def test_zero_energy_returns_the_equilibrium_at_rest(water):
    result = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                                   total_energy=0.0, n_samples=2, seed=9)
    for s in result["samples"]:
        assert np.allclose(s["coordinates"], water["coordinates"])
        assert np.allclose(s["velocities"], 0.0)


def test_command_line_writes_initial_conditions(tmp_path):
    out_file = tmp_path / "ic.xyz"
    log = stringio.StringIO()
    cli.main(["microcanonical", str(DATA / "water.fchk"), "--energy", "50",
              "-n", "5", "--seed", "1", "-o", str(out_file)], out=log)
    symbols, samples = io.read_initial_conditions(out_file)
    assert symbols == ["O", "H", "H"]
    assert len(samples) == 5
    assert "Wrote 5 initial conditions" in log.getvalue()
