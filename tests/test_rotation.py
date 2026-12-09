import io as stringio

import numpy as np
import pytest

from qctpy import cli
from qctpy.core import constants as c
from qctpy.core import io
from qctpy.core import phase_space as ps
from qctpy.sampling import (sample_fixed_normal_mode, sample_microcanonical, sample_rotation,
                            sample_thermal)
from qctpy.sampling.rotation import (inertia_tensor, mean_rotational_energy,
                                     remove_angular_momentum)

from conftest import DATA, linear_triatomic


def kt_kjmol(t):
    return c.BOLTZMANN_HARTREE_K * t * c.HARTREE_TO_KJMOL


def test_non_linear_rotor_gets_three_halves_kt(water):
    vib = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                                total_energy=40.0, n_samples=30000, seed=1)
    rot = sample_rotation(vib["samples"], water["masses"], 500.0, seed=2,
                          equilibrium=water["coordinates"])
    e = np.array([s["rotational_energy_kjmol"] for s in rot])
    assert e.mean() == pytest.approx(1.5 * kt_kjmol(500.0), rel=0.02)
    assert mean_rotational_energy(500.0, linear=False) == pytest.approx(1.5 * kt_kjmol(500.0))


def test_principal_components_have_variance_i_kt(water):
    samples = [{"coordinates": water["coordinates"], "velocities": np.zeros((3, 3))}] * 30000
    rot = sample_rotation(samples, water["masses"], 300.0, seed=3, linear=False)
    tensor, _ = inertia_tensor(water["coordinates"], water["masses"])
    moments, axes = np.linalg.eigh(tensor)
    l_pa = np.array([axes.T @ s["angular_momentum_au"] for s in rot])
    assert l_pa.var(axis=0) == pytest.approx(moments * c.BOLTZMANN_HARTREE_K * 300.0, rel=0.03)


def test_linear_molecule_gets_kt_even_when_bent():
    # THE BEND DISPLACES THE ATOMS OFF THE AXIS; THE ROTOR MUST STILL HAVE ONLY TWO DEGREES OF FREEDOM.
    coords, masses, hessian = linear_triatomic()
    vib = sample_fixed_normal_mode(coords, masses, hessian, quanta=[3, 3, 0, 0],
                                   n_samples=30000, seed=4)
    bent = [s for s in vib["samples"][:50]]
    assert max(np.linalg.norm(np.cross(s["coordinates"][0] - s["coordinates"][1],
                                       s["coordinates"][2] - s["coordinates"][1])) for s in bent) > 0.01
    rot = sample_rotation(vib["samples"], masses, 1000.0, seed=5, equilibrium=coords)
    e = np.array([s["rotational_energy_kjmol"] for s in rot])
    assert e.mean() == pytest.approx(kt_kjmol(1000.0), rel=0.02)


def test_vibrational_angular_momentum_is_removed_exactly(water):
    vib = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                                total_energy=150.0, n_samples=50, seed=6)
    for s in vib["samples"]:
        assert np.linalg.norm(ps.angular_momentum(s["coordinates"], water["masses"],
                                                  s["velocities"])) > 1e-3
        cleaned = remove_angular_momentum(s["coordinates"], water["masses"], s["velocities"])
        assert np.allclose(ps.angular_momentum(s["coordinates"], water["masses"], cleaned), 0,
                           atol=1e-10)
        assert ps.kinetic_energy(water["masses"], cleaned) == pytest.approx(
            ps.kinetic_energy(water["masses"], s["velocities"]), rel=1e-12)
        assert np.allclose(ps.linear_momentum(water["masses"], cleaned), 0, atol=1e-10)


def test_total_angular_momentum_and_energy_are_exact(water):
    vib = sample_thermal(water["coordinates"], water["masses"], water["hessian"],
                         temperature=2000.0, n_samples=100, seed=7)
    rot = sample_rotation(vib["samples"], water["masses"], 300.0, seed=8,
                          equilibrium=water["coordinates"])
    for before, after in zip(vib["samples"], rot):
        l_total = ps.angular_momentum(after["coordinates"], water["masses"], after["velocities"])
        assert np.allclose(l_total, after["angular_momentum_au"], atol=1e-9)
        e_total = ps.harmonic_energy(after["coordinates"], water["coordinates"], water["masses"],
                                     after["velocities"], water["hessian"]) * c.HARTREE_TO_KJMOL
        assert e_total == pytest.approx(before["vibrational_energy_kjmol"]
                                        + after["rotational_energy_kjmol"], rel=1e-6)
        assert np.allclose(ps.linear_momentum(water["masses"], after["velocities"]), 0, atol=1e-10)


def test_linear_molecule_keeps_its_vibrational_angular_momentum():
    coords, masses, hessian = linear_triatomic()
    vib = sample_fixed_normal_mode(coords, masses, hessian, quanta=[2, 2, 0, 0],
                                   n_samples=200, seed=9)
    rot = sample_rotation(vib["samples"], masses, 300.0, seed=10, linear=True)
    for before, after in zip(vib["samples"], rot):
        tensor, _ = inertia_tensor(after["coordinates"], masses)
        axis = np.linalg.eigh(tensor)[1][:, 0]
        l_before = ps.angular_momentum(before["coordinates"], masses, before["velocities"])
        l_after = ps.angular_momentum(after["coordinates"], masses, after["velocities"])
        # KEPT UP TO THE KINETIC-ENERGY RESCALING THAT FOLLOWS THE REMOVAL (MEDIAN 0.05 %, AT MOST 0.5 %).
        assert np.dot(l_after, axis) == pytest.approx(np.dot(l_before, axis), rel=1e-2, abs=1e-8)


def test_rotation_with_no_vibrational_energy(water):
    vib = sample_fixed_normal_mode(water["coordinates"], water["masses"], water["hessian"],
                                   quanta=0, include_zero_point=False, n_samples=5, seed=11)
    rot = sample_rotation(vib["samples"], water["masses"], 300.0, seed=12,
                          equilibrium=water["coordinates"])
    for s in rot:
        assert ps.kinetic_energy(water["masses"], s["velocities"]) * c.HARTREE_TO_KJMOL == \
            pytest.approx(s["rotational_energy_kjmol"], rel=1e-10)


def test_zero_temperature_adds_nothing(water):
    vib = sample_thermal(water["coordinates"], water["masses"], water["hessian"],
                         temperature=0.0, n_samples=3, seed=13)
    rot = sample_rotation(vib["samples"], water["masses"], 0.0, seed=14, linear=False)
    for s in rot:
        assert s["rotational_energy_kjmol"] == 0.0


def test_linearity_must_come_from_the_equilibrium(water):
    with pytest.raises(ValueError):
        sample_rotation([], water["masses"], 300.0)
    with pytest.raises(ValueError):
        sample_rotation([{"coordinates": water["coordinates"], "velocities": np.zeros((3, 3))}],
                        water["masses"], -1.0, linear=False)


def test_command_line_adds_rotation_to_any_method(tmp_path):
    out_file, log = tmp_path / "ic.xyz", stringio.StringIO()
    cli.main(["microcanonical", str(DATA / "water.fchk"), "--energy", "30",
              "--rotational-temperature", "300", "-n", "4", "--seed", "1",
              "-o", str(out_file)], out=log)
    assert "Rotation at 300 K (non-linear rotor)" in log.getvalue()
    assert "E_rot_kJmol=" in out_file.read_text()
    assert len(io.read_initial_conditions(out_file)[1]) == 4


def test_command_line_rotation_does_not_change_the_vibrational_samples(tmp_path):
    files = []
    for extra in ([], ["--rotational-temperature", "300"]):
        out_file = tmp_path / f"ic{len(extra)}.xyz"
        cli.main(["thermal", str(DATA / "water.fchk"), "--temperature", "500", "-n", "3",
                  "--seed", "5", "-o", str(out_file)] + extra, out=stringio.StringIO())
        files.append(io.read_initial_conditions(out_file)[1])
    for a, b in zip(*files):
        assert np.allclose(a["coordinates"], b["coordinates"])
