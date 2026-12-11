import io as stringio

import numpy as np
import pytest

from qctpy.core import constants as c
from qctpy.core import elements as el
from qctpy.core import io
from qctpy.core import phase_space as ps
from qctpy.core import potential as pot
from qctpy.dynamics import cli as dyn_cli
from qctpy.dynamics import make_force_field, propagate, run_ensemble
from qctpy.sampling import sample_fixed_normal_mode
from qctpy.zpe.ilpzpe import ILPZPE, bond_kinetic_energy, redistribute, restraint_cost

from conftest import DATA

M_NEHF = np.array([el.mass_of(s) for s in ("F", "H", "Ne")]) * c.AMU_TO_AU
X_NEHF = np.array([[0.0, 0.0, 0.0], [0.1, 0.05, 1.74], [0.2, -0.1, 6.1]])     # BOHR


def thermal_velocities(seed, scale=1e-3):
    """Random velocities (au) with zero linear momentum."""
    v = np.random.default_rng(seed).normal(0, scale, (3, 3))
    return v - M_NEHF @ v / M_NEHF.sum()


def angular(x, v):
    r = x - M_NEHF @ x / M_NEHF.sum()
    return np.sum(M_NEHF[:, None] * np.cross(r, v), axis=0)


# THE REDISTRIBUTION STEP

def test_cost_gradient_is_exact():
    v = thermal_velocities(0)
    u = bond_kinetic_energy(X_NEHF, v, M_NEHF, 0, 1)[1]
    args = (X_NEHF, v, M_NEHF, 0, 1, u, 0.001, (100.0, 100.0, 1.0, 1.0))
    d = np.random.default_rng(1).normal(0, 1e-3, 9)
    grad = restraint_cost(d, *args)[1]
    numeric = np.zeros(9)
    for k in range(9):
        e = np.zeros(9)
        e[k] = 1e-7
        numeric[k] = (restraint_cost(d + e, *args)[0] - restraint_cost(d - e, *args)[0]) / 2e-7
    assert np.max(np.abs(grad - numeric)) < 1e-8 * np.max(np.abs(grad))


@pytest.mark.parametrize("guess", ["sharc", "zero"])
@pytest.mark.parametrize("deficit", [1e-4, 1e-3])
def test_correction_meets_the_paper_accuracy_with_sharc_settings(guess, deficit):
    # WITH SHARC'S OPTIMISER SETTINGS THE RESTRAINTS ARE MET WITHIN THE SPREAD SHOWN IN FIG. 6A OF
    # THE PAPER: TYPICALLY 0.0005 EV, UP TO ABOUT 0.0025 EV (9.2E-5 HARTREE) FROM A RANDOM START.
    limit = 9.2e-5 if guess == "sharc" else 3.7e-5
    v = thermal_velocities(2)
    e0 = bond_kinetic_energy(X_NEHF, v, M_NEHF, 0, 1)[0]
    delta, info = redistribute(X_NEHF, v, M_NEHF, 0, 1, deficit, initial_guess=guess,
                               rng=np.random.default_rng(3))
    v_new = v + delta
    gain = bond_kinetic_energy(X_NEHF, v_new, M_NEHF, 0, 1)[0] - e0
    kinetic = lambda vel: 0.5 * np.sum(M_NEHF[:, None] * vel ** 2)
    assert abs(gain - deficit) < limit
    assert abs(kinetic(v_new) - kinetic(v)) < limit
    assert np.allclose(M_NEHF @ delta, 0.0, atol=1e-4)
    assert np.allclose(angular(X_NEHF, v_new), angular(X_NEHF, v), atol=1e-3)


@pytest.mark.parametrize("deficit", [1e-4, 1e-3])
def test_tight_convergence_meets_the_restraints_exactly(deficit):
    v = thermal_velocities(2)
    e0 = bond_kinetic_energy(X_NEHF, v, M_NEHF, 0, 1)[0]
    delta, info = redistribute(X_NEHF, v, M_NEHF, 0, 1, deficit, initial_guess="zero",
                               convergence="tight")
    v_new = v + delta
    gain = bond_kinetic_energy(X_NEHF, v_new, M_NEHF, 0, 1)[0] - e0
    kinetic = lambda vel: 0.5 * np.sum(M_NEHF[:, None] * vel ** 2)
    assert gain == pytest.approx(deficit, rel=1e-8)
    assert abs(kinetic(v_new) - kinetic(v)) < 1e-12
    assert np.allclose(M_NEHF @ delta, 0.0, atol=1e-9)
    assert np.allclose(angular(X_NEHF, v_new), angular(X_NEHF, v), atol=1e-8)
    assert info["cost"] < 1e-20


def test_published_root_always_leaves_the_bond_stretching():
    # A COMPRESSING BOND (W < 0): THE + ROOT REVERSES IT, THE SIGN-MATCHED ROOT DOES NOT.
    for seed in range(20):
        v = thermal_velocities(seed)
        w = bond_kinetic_energy(X_NEHF, v, M_NEHF, 0, 1)[2]
        for root in ("published", "sign-matched"):
            delta = redistribute(X_NEHF, v, M_NEHF, 0, 1, 2e-4, root=root, initial_guess="zero")[0]
            w_new = bond_kinetic_energy(X_NEHF, v + delta, M_NEHF, 0, 1)[2]
            if root == "published":
                assert w_new > 0
            else:
                assert np.sign(w_new) == np.sign(w)


def test_impossible_correction_is_caught_by_the_guard():
    # MORE ENERGY REQUESTED THAN THE MOLECULE HAS: THE RESTRAINTS CANNOT ALL BE MET.
    v = thermal_velocities(0)
    total = 0.5 * np.sum(M_NEHF[:, None] * v ** 2)
    info = redistribute(X_NEHF, v, M_NEHF, 0, 1, 1.2 * total, initial_guess="zero")[1]
    assert info["cost"] > 1e-6
    x = X_NEHF * c.BOHR_TO_ANGSTROM
    vel = v * c.AU_VELOCITY_TO_ANGSTROM_FS
    masses = M_NEHF * c.AU_TO_AMU
    big_zpe = 2.0 * (1.2 * total) * c.HARTREE_TO_EV
    for max_cost, applied in ((1e-8, False), (np.inf, True)):
        corrector = ILPZPE(masses, [(1, 2)], zpe=big_zpe, tau_fs=1.0, dt_fs=0.5, averaging="mean",
                           initial_guess="zero", max_cost=max_cost)
        corrector(1, 0.5, x, vel)
        corrector(2, 1.0, x, vel)
        assert corrector.events[-1]["applied"] is applied


# CHECKPOINTS AND TIME AVERAGES

def run_constant(corrector, n_steps):
    """Call the corrector with a fixed geometry and velocities (constant bond energy)."""
    x = X_NEHF * c.BOHR_TO_ANGSTROM
    v = thermal_velocities(5) * c.AU_VELOCITY_TO_ANGSTROM_FS
    for step in range(1, n_steps + 1):
        corrector(step, 0.5 * step, x, v)
    return bond_kinetic_energy(X_NEHF, thermal_velocities(5), M_NEHF, 0, 1)[0]


def test_sharc_averaging_skips_one_step_and_divides_by_the_full_interval():
    masses = M_NEHF * c.AU_TO_AMU
    sharc = ILPZPE(masses, [(1, 2)], zpe=0.0, tau_fs=2.0, dt_fs=0.5, averaging="sharc")
    energy = run_constant(sharc, 15)
    # N = 4: STEP 1 SKIPPED, 2-4 ADDED, CHECKPOINT AT 5; NEXT WINDOW 6 (SKIPPED) ... CHECKPOINT AT 10.
    assert [e["step"] for e in sharc.events] == [5, 10, 15]
    for e in sharc.events:
        assert e["average"] == pytest.approx(0.75 * energy, rel=1e-12)

    mean = ILPZPE(masses, [(1, 2)], zpe=0.0, tau_fs=2.0, dt_fs=0.5, averaging="mean")
    run_constant(mean, 12)
    assert [e["step"] for e in mean.events] == [4, 8, 12]
    for e in mean.events:
        assert e["average"] == pytest.approx(energy, rel=1e-12)


def test_no_correction_when_the_bond_keeps_its_energy():
    masses = M_NEHF * c.AU_TO_AMU
    corrector = ILPZPE(masses, [(1, 2)], zpe=1e-6, tau_fs=2.0, dt_fs=0.5)
    run_constant(corrector, 20)
    assert corrector.n_checkpoints == 4 and corrector.n_leaking == 0
    assert not any(e["applied"] for e in corrector.events)


def test_invalid_settings():
    masses = M_NEHF * c.AU_TO_AMU
    with pytest.raises(ValueError):
        ILPZPE(masses, [], zpe=0.2, tau_fs=8, dt_fs=0.5)
    with pytest.raises(ValueError):
        ILPZPE(masses, [(1, 1)], zpe=0.2, tau_fs=8, dt_fs=0.5)
    with pytest.raises(ValueError):
        ILPZPE(masses, [(1, 2)], zpe=0.2, tau_fs=8, dt_fs=0.5, averaging="median")


# A CORRECTED TRAJECTORY

@pytest.fixture(scope="module")
def water_model():
    symbols = ["O", "H", "H"]
    energy = pot.load_potential(DATA / "water_model.py")
    xyz = pot.load_potential(DATA / "water_model.py", function="equilibrium")()
    masses = np.array([el.mass_of(s) for s in symbols])
    hessian = pot.numerical_hessian(energy, symbols, xyz)
    start = sample_fixed_normal_mode(xyz, masses, hessian, quanta=[3, 0, 0], n_samples=1, seed=4,
                                     potential=energy, symbols=symbols)["samples"][0]
    return symbols, masses, make_force_field(energy, symbols), start


def test_corrected_trajectory_conserves_energy_and_momenta(water_model):
    # A REALISTIC O-H ZPE (0.30 EV): THE BENT, EXCITED MOLECULE LEAKS AND IS CORRECTED, AND EVERY
    # CORRECTION CAN MEET ITS RESTRAINTS, SO THE ENERGY STAYS AS WELL CONSERVED AS WITHOUT ONE.
    symbols, masses, ff, start = water_model
    corrector = ILPZPE(masses, [(1, 2), (1, 3)], zpe=0.30, tau_fs=8.0, dt_fs=0.1,
                       initial_guess="zero", seed=6)
    traj = propagate(masses, start["coordinates"], start["velocities"], ff, 0.1, 800,
                     callback=corrector)
    plain = propagate(masses, start["coordinates"], start["velocities"], ff, 0.1, 800)
    assert corrector.n_corrections >= 1
    assert traj.energy_drift() < 2 * plain.energy_drift()
    l0 = ps.angular_momentum(traj.coordinates[0], masses, traj.velocities[0])
    for x, v in zip(traj.coordinates, traj.velocities):
        assert np.allclose(ps.linear_momentum(masses, v), 0.0, atol=1e-6)
        assert np.allclose(ps.angular_momentum(x, masses, v), l0, atol=1e-3)


def test_guard_stops_energy_injection_when_restraints_cannot_be_met(water_model):
    # ASKING FOR FAR MORE THAN THE ZPE (1.5 EV) MAKES MANY CORRECTIONS IMPOSSIBLE. AS PUBLISHED (NO GUARD)
    # THEY ADD ENERGY; THE GUARD REJECTS THEM AND KEEPS THE ENERGY.
    symbols, masses, ff, start = water_model
    deviations = {}
    for max_cost in (np.inf, 1e-8):
        corrector = ILPZPE(masses, [(1, 2), (1, 3)], zpe=1.5, tau_fs=8.0, dt_fs=0.1,
                           initial_guess="zero", max_cost=max_cost)
        traj = propagate(masses, start["coordinates"], start["velocities"], ff, 0.1, 800,
                         callback=corrector)
        deviations[max_cost] = traj.energy_drift()
        if max_cost < np.inf:
            assert corrector.n_rejected > 0
    plain = propagate(masses, start["coordinates"], start["velocities"], ff, 0.1, 800)
    assert deviations[np.inf] > 20 * plain.energy_drift()
    assert deviations[1e-8] < 5 * plain.energy_drift()


# ENSEMBLES AND THE COMMAND LINE

@pytest.fixture
def water_initial_conditions(tmp_path, water_model):
    symbols, masses, _, start = water_model
    path = tmp_path / "ic.xyz"
    io.write_initial_conditions(path, symbols, [start, start], masses=masses)
    return path


def test_ensemble_writes_zpe_files_and_counts(tmp_path, water_initial_conditions):
    options = {"ah_bonds": [(1, 2), (1, 3)], "zpe": 0.8, "tau_fs": 8.0, "seed": 11,
               "initial_guess": "zero"}
    serial = run_ensemble(water_initial_conditions, DATA / "water_model.py", 0.2, 300,
                          tmp_path / "a", ilpzpe=options)
    parallel = run_ensemble(water_initial_conditions, DATA / "water_model.py", 0.2, 300,
                            tmp_path / "b", ilpzpe=options, workers=2)
    assert serial == parallel
    assert serial[0]["zpe_corrections"] > 0
    lines = (tmp_path / "a" / "traj_00000_zpe.dat").read_text().splitlines()
    assert lines[0].startswith("# time_fs") and len(lines) == 1 + serial[0]["zpe_checkpoints"]
    assert "zpe_corrections" in (tmp_path / "a" / "summary.dat").read_text()


def test_command_line(tmp_path, water_initial_conditions):
    log = stringio.StringIO()
    dyn_cli.main([str(water_initial_conditions), "--potential", str(DATA / "water_model.py"),
                  "--dt", "0.2", "--steps", "200", "--count", "1", "--ilpzpe", "--ah-bonds", "1-2,1-3",
                  "--zpe", "0.8", "--tau", "8", "--zpe-seed", "1", "-o", str(tmp_path / "run")], out=log)
    assert "iLP-ZPE:" in log.getvalue()
    assert (tmp_path / "run" / "traj_00000_zpe.dat").exists()
    with pytest.raises(SystemExit):
        dyn_cli.main([str(water_initial_conditions), "--potential", str(DATA / "water_model.py"),
                      "--dt", "0.2", "--steps", "5", "--ilpzpe"], out=stringio.StringIO())


def test_trajectories_run_with_one_blas_thread(tmp_path, water_initial_conditions, monkeypatch):
    # SCIPY BRINGS ITS OWN BLAS; PARALLEL WORKERS WITH FULL THREAD POOLS RAN TEN TIMES SLOWER.
    from threadpoolctl import threadpool_info
    from qctpy.dynamics import runner

    seen = []
    real = runner.propagate

    def probe(*args, **kwargs):
        seen.extend(info["num_threads"] for info in threadpool_info())
        return real(*args, **kwargs)

    monkeypatch.setattr(runner, "propagate", probe)
    options = {"ah_bonds": [(1, 2)], "zpe": 0.8, "tau_fs": 8.0, "initial_guess": "zero"}
    run_ensemble(water_initial_conditions, DATA / "water_model.py", 0.2, 10, tmp_path / "a",
                 count=1, ilpzpe=options)
    assert seen and set(seen) == {1}
