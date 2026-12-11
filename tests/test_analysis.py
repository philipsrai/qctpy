import io as stringio

import numpy as np
import pytest

from qctpy import analysis


def write_run(tmp_path, separations):
    """ONE TRAJECTORY PER LIST OF SEPARATIONS, ATOM 2 MOVING ALONG Z."""
    for k, seps in enumerate(separations):
        with open(tmp_path / f"traj_{k:05d}.xyz", "w") as f:
            for i, z in enumerate(seps):
                f.write(f"2\nt_fs={10.0 * i:.2f} E=0\nH 0 0 0\nNe 0 0 {z}\n")


def test_pair_distances_pads_short_trajectories(tmp_path):
    write_run(tmp_path, [[1.0, 2.0, 3.0], [1.0, 5.0]])
    times, d = analysis.pair_distances(tmp_path, [(1, 2)])
    assert np.allclose(times, [0.0, 10.0, 20.0])
    assert np.allclose(d[0, 0], [1.0, 2.0, 3.0])
    assert np.allclose(d[1, 0], [1.0, 5.0, 5.0])


def test_cli_writes_means_and_fractions(tmp_path):
    write_run(tmp_path, [[1.0, 2.0, 3.0], [1.0, 5.0, 9.0]])
    out = stringio.StringIO()
    assert analysis.main([str(tmp_path), "--pair", "1-2", "--dissociated", "4"], out=out) == 0
    rows = np.loadtxt(tmp_path / "distances.dat")
    assert np.allclose(rows[:, 1], [1.0, 3.5, 6.0])
    assert np.allclose(rows[:, 2], [0.0, 0.5, 0.5])
    assert "2 trajectories" in out.getvalue()


# MODE ENERGIES OF SAMPLED INITIAL CONDITIONS

from qctpy.core import constants as c
from qctpy.core import normal_modes as nm
from qctpy.core import phase_space as ps
from qctpy.sampling import sample_fixed_normal_mode

from conftest import DATA, random_rotation


def test_mode_energies_recover_the_sampled_energies_after_any_rotation(water):
    x_eq, masses, hessian = water["coordinates"], water["masses"], water["hessian"]
    result = sample_fixed_normal_mode(x_eq, masses, hessian, [0, 1, 2], n_samples=5, seed=3)
    mode_data = nm.compute_normal_modes(x_eq, masses, hessian)
    expected = result["samples"][0]["mode_energies_kjmol"] / c.HARTREE_TO_KJMOL
    rng = np.random.default_rng(7)
    for s in result["samples"]:
        rotation = random_rotation(rng)
        moved = s["coordinates"] @ rotation.T + np.array([3.0, -1.0, 2.0])
        e = analysis.mode_energies(moved, s["velocities"] @ rotation.T, x_eq, masses, mode_data)
        assert np.allclose(e, expected, rtol=1e-4)


def test_bond_report():
    masses = np.array([1.0, 1.0])
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    v = np.array([[0.0, 0.01, 0.02], [0.0, 0.0, 0.0]])
    r, along, across = analysis.bond_report(x, v, masses, 0, 1)
    mu = 0.5 * c.AMU_TO_AU
    to_au = c.ANGSTROM_FS_TO_AU_VELOCITY
    assert r == pytest.approx(1.0)
    assert along == pytest.approx(0.5 * mu * (0.02 * to_au) ** 2 * c.HARTREE_TO_KJMOL)
    assert across == pytest.approx(0.5 * mu * (0.01 * to_au) ** 2 * c.HARTREE_TO_KJMOL)


def test_modes_command_line(tmp_path):
    out = stringio.StringIO()
    from qctpy import cli
    cli.main(["fixed-normal-mode", str(DATA / "water.fchk"), "--quanta", "0", "-n", "4",
              "--seed", "1", "-o", str(tmp_path / "ic.xyz")], out=stringio.StringIO())
    assert analysis.modes_main([str(tmp_path / "ic.xyz"), "--reference", str(DATA / "water.fchk"),
                                "--bond", "1-2", "-o", str(tmp_path / "modes.dat")], out=out) == 0
    rows = np.loadtxt(tmp_path / "modes.dat")
    assert rows.shape == (4, 5)
    assert "Bond 1-2" in out.getvalue() and "below ZPE/2" in out.getvalue()
