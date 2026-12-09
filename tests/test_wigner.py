import io as stringio

import numpy as np
import pytest

from qctpy import cli
from qctpy.core import constants as c
from qctpy.core import elements as el
from qctpy.core import io
from qctpy.core import phase_space as ps
from qctpy.core import potential as pot
from qctpy.sampling.wigner import mean_wigner_energy, sample_wigner, width_factor

from conftest import DATA, diatomic_hessian


@pytest.fixture(scope="module")
def ground(water):
    return sample_wigner(water["coordinates"], water["masses"], water["hessian"],
                         n_samples=40000, seed=1)


@pytest.fixture(scope="module")
def water():
    return io.read_fchk(DATA / "water.fchk")


def projections(result, water):
    qp = [ps.normal_coordinates(s["coordinates"], s["velocities"], water["coordinates"],
                                water["masses"], result["modes"]) for s in result["samples"]]
    return np.array([q for q, _ in qp]), np.array([p for _, p in qp])


def test_ground_state_widths_are_the_quantum_ones(ground, water):
    q, p = projections(ground, water)
    mu = ground["modes"]["reduced_masses"] * c.AMU_TO_AU
    omega = ground["modes"]["frequencies_cm1"] * c.CM1_TO_OMEGA_AU
    assert q.std(axis=0) == pytest.approx(np.sqrt(1 / (2 * mu * omega)), rel=0.02)
    assert p.std(axis=0) == pytest.approx(np.sqrt(mu * omega / 2), rel=0.02)
    assert q.mean(axis=0) == pytest.approx(0.0, abs=0.03 * q.std(axis=0).max())


def test_position_and_momentum_are_uncorrelated(ground, water):
    q, p = projections(ground, water)
    for k in range(q.shape[1]):
        assert abs(np.corrcoef(q[:, k], p[:, k])[0, 1]) < 0.02


def test_ground_state_mean_energy_is_the_zero_point_energy(ground):
    sampled = np.mean([s["mode_energies_kjmol"] for s in ground["samples"]], axis=0)
    zpe = 0.5 * ground["modes"]["frequencies_cm1"] * c.CM1_TO_HARTREE * c.HARTREE_TO_KJMOL
    assert ground["mean_energy_per_mode_kjmol"] == pytest.approx(zpe, rel=1e-12)
    assert sampled == pytest.approx(zpe, rel=0.02)


def test_ground_state_mode_energy_is_exponential(ground):
    # E / ZPE IS EXPONENTIAL WITH MEAN 1: 1 - 1/E OF MODES START BELOW THEIR ZPE.
    e = np.array([s["mode_energies_kjmol"] for s in ground["samples"]])
    ratio = e / ground["mean_energy_per_mode_kjmol"]
    assert np.mean(ratio < 1.0) == pytest.approx(1 - np.exp(-1), abs=0.01)
    assert np.mean(ratio < 2.0) == pytest.approx(1 - np.exp(-2), abs=0.01)


def test_mode_energies_match_the_cartesian_state(ground, water):
    for s in ground["samples"][:50]:
        e = ps.harmonic_energy(s["coordinates"], water["coordinates"], water["masses"],
                               s["velocities"], water["hessian"]) * c.HARTREE_TO_KJMOL
        assert e == pytest.approx(s["vibrational_energy_kjmol"], rel=1e-6)
        assert np.allclose(ps.linear_momentum(water["masses"], s["velocities"]), 0.0, atol=1e-10)


@pytest.mark.parametrize("temperature", [500.0, 3000.0])
def test_thermal_wigner_gives_the_exact_quantum_mean_energy(water, temperature):
    result = sample_wigner(water["coordinates"], water["masses"], water["hessian"],
                           temperature=temperature, n_samples=30000, seed=2)
    sampled = np.mean([s["mode_energies_kjmol"] for s in result["samples"]], axis=0)
    quantum = result["modes"]["frequencies_cm1"] * c.CM1_TO_HARTREE
    x = np.exp(-quantum / (c.BOLTZMANN_HARTREE_K * temperature))
    exact = quantum * (0.5 + x / (1 - x)) * c.HARTREE_TO_KJMOL
    assert result["mean_energy_per_mode_kjmol"] == pytest.approx(exact, rel=1e-10)
    assert sampled == pytest.approx(exact, rel=0.02)


def test_width_factor_limits():
    f = np.array([100.0, 3000.0])
    assert width_factor(f, 0.0) == pytest.approx([1.0, 1.0])
    t = 1.0e6
    assert mean_wigner_energy(f, t) == pytest.approx(c.BOLTZMANN_HARTREE_K * t, rel=1e-5)
    with pytest.raises(ValueError):
        width_factor(f, -1.0)


def test_saddle_points_are_refused():
    masses = np.array([1.00782503223, 34.968852682])
    coords = np.array([[0, 0, 0], [0, 0, 1.27]])
    with pytest.raises(ValueError):
        sample_wigner(coords, masses, diatomic_hessian(-0.3), n_samples=1, seed=0)


def test_energy_on_the_surface_is_reported():
    symbols = ["O", "H", "H"]
    energy = pot.load_potential(DATA / "water_model.py")
    xyz = pot.load_potential(DATA / "water_model.py", function="equilibrium")()
    masses = np.array([el.mass_of(s) for s in symbols])
    result = sample_wigner(xyz, masses, pot.numerical_hessian(energy, symbols, xyz),
                           n_samples=5, seed=3, potential=energy, symbols=symbols)
    for s in result["samples"]:
        e = (energy(symbols, s["coordinates"]) - energy(symbols, xyz)
             + ps.kinetic_energy(masses, s["velocities"])) * c.HARTREE_TO_KJMOL
        assert s["energy_on_surface_kjmol"] == pytest.approx(e, rel=1e-12)


def test_seed_makes_results_reproducible(water):
    runs = [sample_wigner(water["coordinates"], water["masses"], water["hessian"],
                          n_samples=3, seed=4) for _ in range(2)]
    for a, b in zip(runs[0]["samples"], runs[1]["samples"]):
        assert np.array_equal(a["coordinates"], b["coordinates"])
        assert np.array_equal(a["velocities"], b["velocities"])


def test_command_line(tmp_path):
    out_file, log = tmp_path / "ic.xyz", stringio.StringIO()
    cli.main(["wigner", str(DATA / "water.fchk"), "-n", "7", "--seed", "1",
              "-o", str(out_file)], out=log)
    assert "Wigner distribution, ground state" in log.getvalue()
    assert len(io.read_initial_conditions(out_file)[1]) == 7
