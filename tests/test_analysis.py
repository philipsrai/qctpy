import io as stringio

import numpy as np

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
