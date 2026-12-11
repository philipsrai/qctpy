import io as stringio

import numpy as np
import pytest

from qctpy.core import constants as c
from qctpy.core import elements as el
from qctpy.core import io
from qctpy.core import phase_space as ps
from qctpy.dynamics import (force_field_from_file, make_force_field, numerical_gradient,
                            parse_stop, propagate, run_ensemble)
from qctpy.dynamics import cli as dyn_cli
from qctpy.core import potential as pot

from conftest import DATA

M_H2 = np.array([1.00782503223, 1.00782503223])
R0_ANGSTROM = 1.4 * c.BOHR_TO_ANGSTROM


def stretched_bond(extra_bohr=0.1):
    return np.array([[0.0, 0.0, 0.0], [0.0, 0.0, (1.4 + extra_bohr) * c.BOHR_TO_ANGSTROM]])


def test_harmonic_bond_has_the_exact_period():
    ff = force_field_from_file(DATA / "harmonic_bond.py", ["H", "H"])
    traj = propagate(M_H2, stretched_bond(), np.zeros((2, 3)), ff, dt_fs=0.01, n_steps=4000)
    r = np.array([np.linalg.norm(x[1] - x[0]) for x in traj.coordinates])
    t = np.array(traj.time_fs)
    # TIMES OF MINIMUM BOND LENGTH ARE HALF A PERIOD APART FROM EACH START AT A MAXIMUM.
    minima = [t[i] for i in range(1, len(r) - 1) if r[i] < r[i - 1] and r[i] <= r[i + 1]]
    mu = M_H2.prod() / M_H2.sum() * c.AMU_TO_AU
    period = 2 * np.pi / np.sqrt(0.35 / mu) * c.AU_TIME_TO_FS
    assert minima[0] == pytest.approx(period / 2, rel=1e-3)


def test_energy_error_is_second_order_in_the_time_step(water):
    energy = pot.load_potential(DATA / "water_model.py")
    xyz = pot.load_potential(DATA / "water_model.py", function="equilibrium")()
    masses = np.array([el.mass_of(s) for s in "OHH"])
    ff = make_force_field(energy, ["O", "H", "H"])
    v0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.03, 0.02], [0.0, -0.02, 0.03]])
    v0 -= masses @ v0 / masses.sum()
    errors = [propagate(masses, xyz, v0, ff, dt, int(40 / dt)).energy_drift() for dt in (0.2, 0.1)]
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)


def test_numerical_gradient_matches_the_analytic_one():
    energy = pot.load_potential(DATA / "harmonic_bond.py")
    gradient = pot.load_potential(DATA / "harmonic_bond.py", function="gradient")
    x = np.array([[0.1, -0.2, 0.05], [0.3, 0.4, 0.9]])
    assert numerical_gradient(energy, ["H", "H"], x) == pytest.approx(gradient(["H", "H"], x), abs=1e-8)


def test_analytic_gradient_is_used_when_available(tmp_path):
    # A FILE WHOSE GRADIENT IS DELIBERATELY ZERO: IF IT IS USED, NOTHING MOVES.
    path = tmp_path / "flat_gradient.py"
    path.write_text((DATA / "harmonic_bond.py").read_text()
                    + "\n\ndef gradient(symbols, coordinates):\n    return np.zeros((2, 3))\n")
    traj = propagate(M_H2, stretched_bond(), np.zeros((2, 3)),
                     force_field_from_file(path, ["H", "H"]), 0.1, 20)
    assert np.allclose(traj.coordinates[-1], traj.coordinates[0])


def test_momentum_and_angular_momentum_are_conserved():
    energy = pot.load_potential(DATA / "water_model.py")
    xyz = pot.load_potential(DATA / "water_model.py", function="equilibrium")()
    masses = np.array([el.mass_of(s) for s in "OHH"])
    rng = np.random.default_rng(0)
    v0 = rng.normal(0, 0.02, (3, 3))
    v0 -= masses @ v0 / masses.sum()
    traj = propagate(masses, xyz, v0, make_force_field(energy, ["O", "H", "H"]), 0.2, 300)
    l0 = ps.angular_momentum(traj.coordinates[0], masses, traj.velocities[0])
    for x, v in zip(traj.coordinates, traj.velocities):
        assert np.allclose(ps.linear_momentum(masses, v), 0.0, atol=1e-8)
        assert np.allclose(ps.angular_momentum(x, masses, v), l0, atol=1e-7)


def test_callback_can_change_velocities_and_positions():
    ff = force_field_from_file(DATA / "harmonic_bond.py", ["H", "H"])
    seen, state = [], {}

    def kick(step, t, x, v):
        seen.append(step)
        if step == 5:
            return x, v * 0.0                                  # STOP ALL MOTION
        if step == 10:
            moved = x + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.05]])
            state["x"], state["v"] = moved, v                  # STRETCH THE BOND
            return moved, v
        return None

    traj = propagate(M_H2, stretched_bond(), np.zeros((2, 3)), ff, 0.1, 30, callback=kick)
    assert seen == list(range(1, 31))
    assert traj.kinetic[5] == 0.0
    # AFTER THE MOVE THE RUN MUST CONTINUE EXACTLY LIKE A FRESH RUN FROM THE MOVED GEOMETRY,
    # WHICH NEEDS THE GRADIENT TO BE RECOMPUTED.
    fresh = propagate(M_H2, state["x"], state["v"], ff, 0.1, 20)
    assert np.allclose(traj.coordinates[-1], fresh.coordinates[-1], atol=1e-12)


def test_stop_condition():
    # THE BOND STARTS AT 0.90 A AND COMPRESSES TO 0.58 A; ONLY THE SECOND CONDITION CAN FIRE.
    stop = parse_stop("1-2 > 1.00, 1-2 < 0.60")
    ff = force_field_from_file(DATA / "harmonic_bond.py", ["H", "H"])
    traj = propagate(M_H2, stretched_bond(0.3), np.zeros((2, 3)), ff, 0.05, 2000, stop=stop)
    assert traj.stopped_by == "1-2 < 0.60"
    assert traj.time_fs[-1] < 100
    for bad in ("1-1 > 2", "a-b > 2", "1-2 = 3"):
        with pytest.raises(ValueError):
            parse_stop(bad)


@pytest.fixture
def initial_conditions(tmp_path):
    rng = np.random.default_rng(3)
    states = [{"coordinates": stretched_bond(rng.uniform(-0.1, 0.1)),
               "velocities": np.zeros((2, 3))} for _ in range(4)]
    path = tmp_path / "ic.xyz"
    io.write_initial_conditions(path, ["H", "H"], states, masses=M_H2)
    return path


def test_parallel_and_serial_ensembles_agree(tmp_path, initial_conditions):
    serial = run_ensemble(initial_conditions, DATA / "harmonic_bond.py", 0.1, 200,
                          tmp_path / "serial", workers=1)
    parallel = run_ensemble(initial_conditions, DATA / "harmonic_bond.py", 0.1, 200,
                            tmp_path / "parallel", workers=2)
    for a, b in zip(serial, parallel):
        assert a == b
    for name in ("summary.dat", "traj_00000.xyz", "traj_00003_energies.dat"):
        assert (tmp_path / "parallel" / name).exists()
    data = np.loadtxt(tmp_path / "serial" / "traj_00002_energies.dat")
    assert data.shape == (201, 4)


def test_command_line(tmp_path, initial_conditions):
    log = stringio.StringIO()
    dyn_cli.main([str(initial_conditions), "--potential", str(DATA / "harmonic_bond.py"),
                  "--dt", "0.1", "--steps", "50", "--count", "2", "--first", "1",
                  "-o", str(tmp_path / "run")], out=log)
    assert "Ran 2 trajectories" in log.getvalue()
    assert (tmp_path / "run" / "traj_00001.xyz").exists()
    assert (tmp_path / "run" / "traj_00002.xyz").exists()


def test_energy_file_is_written_while_the_trajectory_runs(tmp_path, initial_conditions):
    # A REPORTER SEES EVERY STEP AS IT HAPPENS; THE RUNNER USES IT TO WRITE THE FILE LIVE.
    lines = []
    ff = force_field_from_file(DATA / "harmonic_bond.py", ["H", "H"])
    traj = propagate(M_H2, stretched_bond(), np.zeros((2, 3)), ff, 0.1, 25,
                     reporter=lambda t, ep, ek: lines.append((t, ep, ek)))
    assert len(lines) == 26
    assert [x[0] for x in lines] == pytest.approx(traj.time_fs)
    run_ensemble(initial_conditions, DATA / "harmonic_bond.py", 0.1, 30, tmp_path / "live")
    data = np.loadtxt(tmp_path / "live" / "traj_00000_energies.dat")
    assert data.shape == (31, 4)
    assert "largest_energy_deviation_kJmol" in (tmp_path / "live" / "summary.dat").read_text()


def test_finished_trajectories_are_skipped_on_a_rerun(tmp_path, initial_conditions):
    out = tmp_path / "run"
    first = run_ensemble(initial_conditions, DATA / "harmonic_bond.py", 0.1, 40, out, count=2)
    # PRETEND THE JOB WAS KILLED: TRAJECTORY 1 NEVER FINISHED.
    (out / "traj_00001_done.json").unlink()
    marker = (out / "traj_00000.xyz").stat().st_mtime_ns
    again = run_ensemble(initial_conditions, DATA / "harmonic_bond.py", 0.1, 40, out,
                         skip_finished=True)
    assert (out / "traj_00000.xyz").stat().st_mtime_ns == marker      # NOT RERUN
    assert [r["index"] for r in again] == [0, 1, 2, 3]
    assert again[0] == first[0] and again[1] == first[1]
    assert len(np.loadtxt(out / "summary.dat", comments="#", dtype=str)) == 4
