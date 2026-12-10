import io as stringio

import numpy as np
import pytest

from qctpy import cli
from qctpy.core import constants as c
from qctpy.core import elements as el
from qctpy.core import io
from qctpy.core import phase_space as ps
from qctpy.sampling import sample_bimolecular, sample_microcanonical
from qctpy.sampling.bimolecular import (collision_geometry, sample_collision_energy,
                                        sample_impact_parameter)
from qctpy.sampling.ebk_diatomic import morse, sample_ebk_diatomic

from conftest import DATA

H_ATOM = [{"coordinates": np.zeros((1, 3)), "velocities": np.zeros((1, 3))}]
M_H = np.array([el.mass_of("H")])
M_HF = np.array([el.mass_of("H"), el.mass_of("F")])


def ks_distance(sorted_values, cdf):
    n = len(sorted_values)
    return np.max(np.abs(np.arange(1, n + 1) / n - cdf(sorted_values)))


@pytest.fixture(scope="module")
def hf_states():
    return sample_ebk_diatomic(["H", "F"], 1, 3, morse(590.0, 0.9168, 2.2266), n_samples=3000,
                               seed=1, r_guess_angstrom=0.9168)["samples"]


# DISTRIBUTIONS

def test_impact_parameter_is_uniform_over_the_disc():
    rng = np.random.default_rng(1)
    b = np.array([sample_impact_parameter(3.0, rng) for _ in range(40000)])
    assert ks_distance(np.sort(b), lambda x: (x / 3.0) ** 2) < 1.63 / np.sqrt(b.size)
    assert b.mean() == pytest.approx(2.0, rel=0.01)


def test_thermal_collision_energy_is_flux_weighted():
    # P(E) ~ E EXP(-E/KT): CDF 1 - (1 + E/KT) EXP(-E/KT), MEAN 2 KT.
    rng = np.random.default_rng(2)
    t = 500.0
    kt = c.BOLTZMANN_HARTREE_K * t
    e = np.sort([sample_collision_energy(rng, temperature=t) for _ in range(40000)]) / kt
    assert ks_distance(e, lambda x: 1 - (1 + x) * np.exp(-x)) < 1.63 / np.sqrt(e.size)
    assert e.mean() == pytest.approx(2.0, rel=0.02)


def test_energy_arguments_are_checked():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_collision_energy(rng)
    with pytest.raises(ValueError):
        sample_collision_energy(rng, energy=1.0, temperature=300.0)
    with pytest.raises(ValueError):
        sample_impact_parameter(-1.0, rng)


# THE ASSEMBLED COLLISION

def test_measured_geometry_matches_the_request(hf_states):
    result = sample_bimolecular(H_ATOM, hf_states, M_H, M_HF, separation=8.0, n_samples=500,
                                b_max=3.0, energy=20.0, seed=3)
    masses = np.concatenate([M_H, M_HF])
    for s in result["samples"]:
        g = collision_geometry(s, masses, 1)
        assert g["separation_angstrom"] == pytest.approx(8.0, rel=1e-10)
        assert g["impact_parameter_angstrom"] == pytest.approx(s["impact_parameter_angstrom"],
                                                                abs=1e-9)
        assert g["collision_energy_kjmol"] == pytest.approx(20.0, rel=1e-9)
        assert np.allclose(g["total_momentum"], 0.0, atol=1e-10)
        assert np.allclose(masses @ s["coordinates"], 0.0, atol=1e-9)
        assert g["approaching"]


def test_internal_states_survive_the_assembly(hf_states):
    # ROTATING A REACTANT AS A WHOLE KEEPS ITS INTERNAL ENERGY, BOND LENGTH AND |L|.
    result = sample_bimolecular(H_ATOM, hf_states, M_H, M_HF, separation=10.0, n_samples=300,
                                b_max=2.0, energy=15.0, seed=4)
    for before, after in zip(hf_states, result["samples"]):
        x, v = after["coordinates"][1:], after["velocities"][1:]
        v_internal = v - M_HF @ v / M_HF.sum()
        assert ps.kinetic_energy(M_HF, v_internal) == pytest.approx(
            ps.kinetic_energy(M_HF, before["velocities"]), rel=1e-9)
        assert np.linalg.norm(x[1] - x[0]) == pytest.approx(
            np.linalg.norm(before["coordinates"][1] - before["coordinates"][0]), rel=1e-12)
        assert np.linalg.norm(ps.angular_momentum(x, M_HF, v_internal)) == pytest.approx(
            np.linalg.norm(ps.angular_momentum(before["coordinates"], M_HF, before["velocities"])),
            rel=1e-9)


def test_reactant_orientations_are_uniform(hf_states):
    result = sample_bimolecular(H_ATOM, hf_states, M_H, M_HF, separation=8.0, n_samples=3000,
                                impact_parameter=0.0, energy=10.0, seed=5)
    bonds = np.array([s["coordinates"][2] - s["coordinates"][1] for s in result["samples"]])
    cos_theta = np.sort(bonds[:, 0] / np.linalg.norm(bonds, axis=1))
    assert ks_distance(cos_theta, lambda x: (x + 1) / 2) < 1.63 / np.sqrt(len(bonds))


def test_hard_sphere_cross_section():
    # FOR A HARD SPHERE OF RADIUS d, P(b < d) * PI B_MAX^2 = PI d^2.
    result = sample_bimolecular(H_ATOM, H_ATOM, M_H, M_H, separation=6.0, n_samples=40000,
                                b_max=4.0, energy=10.0, seed=6)
    b = np.array([s["impact_parameter_angstrom"] for s in result["samples"]])
    sigma = np.pi * 4.0 ** 2 * np.mean(b < 1.5)
    assert sigma == pytest.approx(np.pi * 1.5 ** 2, rel=0.03)


def test_microcanonical_reactant_and_seed(water):
    vib = sample_microcanonical(water["coordinates"], water["masses"], water["hessian"],
                                total_energy=30.0, n_samples=4, seed=7)["samples"]
    runs = [sample_bimolecular(vib, H_ATOM, water["masses"], M_H, separation=9.0, n_samples=4,
                               b_max=2.5, temperature=300.0, seed=8) for _ in range(2)]
    for a, b in zip(runs[0]["samples"], runs[1]["samples"]):
        assert np.array_equal(a["coordinates"], b["coordinates"])
        assert a["collision_energy_kjmol"] == b["collision_energy_kjmol"]


def test_invalid_set_ups_are_refused(hf_states):
    with pytest.raises(ValueError):
        sample_bimolecular(H_ATOM, hf_states, M_H, M_HF, separation=2.0, b_max=3.0, energy=1.0)
    with pytest.raises(ValueError):
        sample_bimolecular(H_ATOM, hf_states, M_H, M_HF, separation=8.0, energy=1.0)
    with pytest.raises(ValueError):
        sample_bimolecular(H_ATOM, hf_states[:2], M_H, M_HF, separation=8.0, n_samples=5,
                           b_max=1.0, energy=1.0)


# FILES AND COMMAND LINE

def test_masses_survive_the_file_round_trip(tmp_path):
    path = tmp_path / "d2.xyz"
    sample = {"coordinates": np.array([[0, 0, 0], [0, 0, 0.74]]), "velocities": np.zeros((2, 3))}
    io.write_initial_conditions(path, ["H", "H"], [sample], masses=[2.0141, 2.0141])
    symbols, states = io.read_initial_conditions(path)
    assert states[0]["masses"] == pytest.approx([2.0141, 2.0141])


def test_plain_xyz_reads_as_a_molecule_at_rest(tmp_path):
    path = tmp_path / "h.xyz"
    path.write_text("1\natom\nH 0 0 0\n")
    symbols, states = io.read_initial_conditions(path)
    assert symbols == ["H"] and np.all(states[0]["velocities"] == 0.0)


def test_command_line_h_plus_hf(tmp_path):
    hf_file, out_file = tmp_path / "hf.xyz", tmp_path / "collisions.xyz"
    cli.main(["ebk-diatomic", str(DATA.parent.parent / "examples" / "hf" / "hf.xyz"),
              "--morse", "590", "0.9168", "2.2266", "--v", "0", "-n", "6", "--seed", "1",
              "-o", str(hf_file)], out=stringio.StringIO())
    log = stringio.StringIO()
    cli.main(["bimolecular", "--reactant-a", str(DATA.parent.parent / "examples" / "collision" / "h.xyz"),
              "--reactant-b", str(hf_file), "--separation", "8", "--b-max", "3",
              "--temperature", "300", "-n", "6", "--seed", "2", "-o", str(out_file)], out=log)
    assert "Reactant A: H (1 state(s)), reactant B: HF (6 state(s))" in log.getvalue()
    symbols, samples = io.read_initial_conditions(out_file)
    assert symbols == ["H", "H", "F"] and len(samples) == 6
    assert "b_A=" in out_file.read_text()
