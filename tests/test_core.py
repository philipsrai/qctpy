import numpy as np
import pytest

from qctpy.core import constants as c
from qctpy.core import io
from qctpy.core import normal_modes as nm

from conftest import block_rotation, diatomic_hessian, random_rotation


# UNITS

def test_energy_conversions_match_codata():
    assert c.HARTREE_TO_KJMOL == pytest.approx(2625.4996394799, rel=1e-10)
    assert c.HARTREE_TO_CM1 == pytest.approx(219474.6313632, rel=1e-10)
    assert c.to_hartree(1.0, "eV") == pytest.approx(1 / 27.211386245988, rel=1e-12)
    assert c.to_hartree(1.0, "kcal/mol") == pytest.approx(1 / 627.5094740631, rel=1e-9)


def test_wavenumber_to_angular_frequency_equals_quantum_energy():
    # WITH HBAR = 1, OMEGA IN ATOMIC UNITS IS THE QUANTUM ENERGY IN HARTREE.
    assert c.CM1_TO_OMEGA_AU == pytest.approx(c.CM1_TO_HARTREE, rel=1e-10)


def test_unknown_unit_is_rejected():
    with pytest.raises(ValueError):
        c.to_hartree(1.0, "furlongs")


# FILE INPUT AND OUTPUT

def test_read_fchk_water(water):
    assert water["symbols"] == ["O", "H", "H"]
    assert water["masses"] == pytest.approx([15.9949146, 1.00782504, 1.00782504])
    h = water["hessian"]
    assert h.shape == (9, 9)
    assert np.allclose(h, h.T)
    oh = np.linalg.norm(water["coordinates"][1] - water["coordinates"][0])
    assert oh == pytest.approx(0.9600, abs=1e-3)


def test_fchk_keeps_isotope_masses(tmp_path):
    from conftest import DATA
    text = (DATA / "water.fchk").read_text()
    text = text.replace("1.00782504E+00  1.00782504E+00", "2.01410178E+00  2.01410178E+00")
    path = tmp_path / "d2o.fchk"
    path.write_text(text)
    assert io.read_fchk(path)["masses"][1:] == pytest.approx([2.01410178, 2.01410178])


def test_unpack_lower_triangle_order():
    m = io.unpack_lower_triangle([1, 2, 3, 4, 5, 6], 3)
    assert np.array_equal(m, [[1, 2, 4], [2, 3, 5], [4, 5, 6]])


def test_xyz_and_initial_conditions_round_trip(tmp_path):
    xyz = tmp_path / "m.xyz"
    xyz.write_text("2\ncomment\nh 0 0 0\nCL 0 0 1.27\n")
    symbols, coords = io.read_xyz(xyz)
    assert symbols == ["H", "Cl"]
    assert coords[1, 2] == 1.27

    rng = np.random.default_rng(0)
    samples = [{"coordinates": rng.normal(size=(2, 3)), "velocities": rng.normal(size=(2, 3)),
                "vibrational_energy_kjmol": 1.0} for _ in range(3)]
    out = tmp_path / "ic.xyz"
    io.write_initial_conditions(out, symbols, samples)
    read_symbols, read_samples = io.read_initial_conditions(out)
    assert read_symbols == symbols
    for a, b in zip(samples, read_samples):
        assert np.allclose(a["coordinates"], b["coordinates"], atol=1e-9)
        assert np.allclose(a["velocities"], b["velocities"], atol=1e-9)


# NORMAL MODES

def test_harmonic_diatomic_frequency_is_exact():
    k = 0.5                                        # HARTREE / BOHR^2
    masses = np.array([1.00782503223, 34.968852682])
    coords = np.array([[0, 0, 0], [0, 0, 1.27]])
    modes = nm.compute_normal_modes(coords, masses, diatomic_hessian(k))
    mu = masses.prod() / masses.sum()
    expected = np.sqrt(k / (mu * c.AMU_TO_AU)) / c.CM1_TO_OMEGA_AU
    assert modes["linear"]
    assert modes["frequencies_cm1"] == pytest.approx([expected], rel=1e-10)
    # REDUCED MASS OF A UNIT CARTESIAN MODE VECTOR (GAUSSIAN'S CONVENTION), NOT THE BOND MU.
    expected_mu = mu * masses.sum() ** 2 / np.sum(masses ** 2)
    assert modes["reduced_masses"] == pytest.approx([expected_mu], rel=1e-10)


def test_water_frequencies_and_zero_point_energy(water):
    modes = nm.compute_normal_modes(water["coordinates"], water["masses"], water["hessian"])
    assert not modes["linear"]
    assert modes["frequencies_cm1"] == pytest.approx([1621.0, 3822.0, 3986.0], abs=1.0)
    zpe_cm1 = nm.zero_point_energy(modes["frequencies_cm1"]) * c.HARTREE_TO_CM1
    assert zpe_cm1 == pytest.approx(0.5 * modes["frequencies_cm1"].sum(), rel=1e-12)


def test_mode_vectors_reproduce_reduced_mass_and_curvature(water):
    # FOR x = Q c_k:  KE = MU QDOT^2 / 2  AND  V = MU OMEGA^2 Q^2 / 2.
    modes = nm.compute_normal_modes(water["coordinates"], water["masses"], water["hessian"])
    m = np.repeat(water["masses"] * c.AMU_TO_AU, 3)
    for ck, f, mu in zip(modes["modes"], modes["frequencies_cm1"], modes["reduced_masses"]):
        v = ck.ravel()
        assert np.sum(m * v ** 2) == pytest.approx(mu * c.AMU_TO_AU, rel=1e-10)
        omega = f * c.CM1_TO_OMEGA_AU
        assert v @ water["hessian"] @ v == pytest.approx(mu * c.AMU_TO_AU * omega ** 2, rel=1e-6)


def test_modes_are_free_of_translation(water):
    modes = nm.compute_normal_modes(water["coordinates"], water["masses"], water["hessian"])
    for ck in modes["modes"]:
        assert np.allclose(water["masses"] @ ck, 0.0, atol=1e-10)


def test_frequencies_do_not_depend_on_orientation(water):
    rng = np.random.default_rng(3)
    rotation = random_rotation(rng)
    big = block_rotation(rotation, 3)
    reference = nm.compute_normal_modes(water["coordinates"], water["masses"], water["hessian"])
    rotated = nm.compute_normal_modes(water["coordinates"] @ rotation.T + 5.0, water["masses"],
                                      big @ water["hessian"] @ big.T)
    assert rotated["frequencies_cm1"] == pytest.approx(reference["frequencies_cm1"], rel=1e-8)


def test_linear_triatomic_has_four_modes():
    # SYMMETRIC LINEAR A-B-A WITH STRETCH AND BEND FORCE CONSTANTS.
    masses = np.array([15.99491461957, 12.0, 15.99491461957])
    coords = np.array([[0, 0, -1.16], [0, 0, 0], [0, 0, 1.16]])
    k_stretch, k_bend = 1.0, 0.05
    h = np.zeros((9, 9))
    for a, b in ((0, 1), (1, 2)):
        i, j = 3 * a + 2, 3 * b + 2
        h[i, i] += k_stretch; h[j, j] += k_stretch; h[i, j] -= k_stretch; h[j, i] -= k_stretch
    for axis in (0, 1):
        d = np.zeros(9)
        d[axis], d[3 + axis], d[6 + axis] = 1.0, -2.0, 1.0
        h += k_bend * np.outer(d, d)
    modes = nm.compute_normal_modes(coords, masses, h)
    assert modes["linear"]
    assert len(modes["frequencies_cm1"]) == 4
    f = modes["frequencies_cm1"]
    assert f[0] == pytest.approx(f[1], rel=1e-8)       # DEGENERATE BEND
