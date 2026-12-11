import io as stringio
import os

import numpy as np
import pytest

from qctpy.core import constants as c
from qctpy.core import io
from qctpy.dynamics import cli as dyn_cli
from qctpy.dynamics import force_field_from_file, propagate
from qctpy.electronic.gaussian import GaussianPotential, normal_termination, parse_log_energy

from conftest import DATA

FAKE = DATA / "fake_gaussian"
H2 = ["H", "H"]


def potential(tmp_path, route="B3LYP/6-31G(d)", **kwargs):
    return GaussianPotential(route, g16=str(FAKE / "g16"), formchk=str(FAKE / "formchk"),
                             scratch_root=tmp_path, **kwargs)


def model(x_angstrom):
    """The stand-in's harmonic H-H bond: energy (Hartree) and gradient (Hartree/Bohr)."""
    x = np.asarray(x_angstrom) * c.ANGSTROM_TO_BOHR
    d = x[1] - x[0]
    r = np.linalg.norm(d)
    g1 = 0.35 * (r - 1.4) * d / r
    return -1.17 + 0.5 * 0.35 * (r - 1.4) ** 2, np.array([-g1, g1])


GEOMETRY = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.8]])


# READING GAUSSIAN OUTPUT

def test_log_energies_of_each_method():
    dft = " SCF Done:  E(RB3LYP) =  -76.4089453216     A.U. after   10 cycles\n"
    mp2 = dft + " E2 =    -0.2018D+00 EUMP2 =    -0.76228523221D+02\n"
    ccsd = mp2 + " DE(Corr)= -.21537470     E(CORR)=     -76.237612345     Delta=-1.24D-08\n"
    ccsd_t = ccsd + " CCSD(T)= -0.76241234567D+02\n"
    assert parse_log_energy(dft) == (pytest.approx(-76.4089453216), "SCF")
    assert parse_log_energy(mp2) == (pytest.approx(-76.228523221), "MP2")
    assert parse_log_energy(ccsd) == (pytest.approx(-76.237612345), "CCSD")
    assert parse_log_energy(ccsd_t) == (pytest.approx(-76.241234567), "CCSD(T)")
    # THE LAST VALUE OF A REPEATED LINE IS THE CONVERGED ONE.
    assert parse_log_energy(dft + dft.replace("-76.4089453216", "-76.5"))[0] == -76.5
    with pytest.raises(ValueError):
        parse_log_energy("nothing here")


def test_normal_termination():
    assert normal_termination(" Normal termination of Gaussian 16 at Thu Dec 10.")
    assert not normal_termination(" Error termination via Lnk1e in l502.exe")
    assert not normal_termination(" Normal termination of Gaussian 16\n Error termination via Lnk1e")
    assert not normal_termination("")


# RUNNING JOBS

@pytest.mark.parametrize("route", ["MN15/def2TZVP Int=UltraFine", "MP2/cc-pVTZ", "CCSD/cc-pVDZ",
                                   "CCSD(T)/cc-pVDZ"])
def test_energy_and_gradient_are_those_of_the_method(tmp_path, route):
    # FOR CORRELATED METHODS THE SCF ENERGY IN THE LOG DIFFERS; THE METHOD'S ENERGY MUST BE USED.
    g = potential(tmp_path, route)
    energy, gradient = g.energy_and_gradient(H2, GEOMETRY)
    e_ref, g_ref = model(GEOMETRY)
    assert energy == pytest.approx(e_ref, abs=1e-10)
    assert gradient == pytest.approx(g_ref, abs=1e-7)


def test_one_job_per_geometry_and_guess_read_after_the_first(tmp_path):
    g = potential(tmp_path)
    g.energy_and_gradient(H2, GEOMETRY)
    g.energy(H2, GEOMETRY)                   # SAME GEOMETRY: NO NEW JOB
    g.gradient(H2, GEOMETRY)
    g.energy_and_gradient(H2, GEOMETRY * 1.01)
    routes = (g.workdir / "calls.txt").read_text().splitlines()
    assert g.n_jobs == 2 and len(routes) == 2
    assert "Force NoSymm" in routes[0] and "Guess=Read" not in routes[0]
    assert "Guess=Read" in routes[1]


def test_energy_only_jobs_use_sp(tmp_path):
    g = potential(tmp_path)
    g.energy(H2, GEOMETRY)
    assert " SP NoSymm" in (g.workdir / "calls.txt").read_text()


def test_isotopes_are_written_with_iso(tmp_path):
    g = potential(tmp_path)
    g.energy(["D", "T"], GEOMETRY)
    gjf = (g.workdir / "job.gjf").read_text()
    assert "H(Iso=2)" in gjf and "H(Iso=3)" in gjf


def test_every_potential_has_its_own_directory(tmp_path):
    a, b = potential(tmp_path), potential(tmp_path)
    assert a.workdir != b.workdir and a.workdir.parent == b.workdir.parent == tmp_path


def test_failed_job_is_reported(tmp_path):
    g = potential(tmp_path, "FAIL/route")
    with pytest.raises(RuntimeError, match="Gaussian failed"):
        g.energy(H2, GEOMETRY)


def test_fchk_and_log_disagreement_is_reported(tmp_path):
    g = potential(tmp_path, "MISMATCH/route")
    with pytest.raises(RuntimeError, match="disagree"):
        g.energy_and_gradient(H2, GEOMETRY)


def test_keep_logs(tmp_path):
    g = potential(tmp_path, keep_logs=True)
    g.energy_and_gradient(H2, GEOMETRY)
    g.energy_and_gradient(H2, GEOMETRY * 1.02)
    assert sorted(p.name for p in g.workdir.glob("job_*.log")) == ["job_000001.log", "job_000002.log"]


# DYNAMICS WITH GAUSSIAN

def potential_file(tmp_path):
    path = tmp_path / "gaussian_potential.py"
    path.write_text(
        "from qctpy.electronic.gaussian import GaussianPotential\n"
        f"g16 = GaussianPotential('HF/STO-3G', g16={str(FAKE / 'g16')!r}, "
        f"formchk={str(FAKE / 'formchk')!r}, scratch_root={str(tmp_path / 'scratch')!r})\n"
        "energy, gradient, energy_and_gradient = g16.energy, g16.gradient, g16.energy_and_gradient\n")
    return path


def test_trajectory_with_gaussian_matches_the_model(tmp_path):
    ff = force_field_from_file(potential_file(tmp_path), H2)
    masses = np.array([1.00782503223] * 2)
    start = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.85]])
    traj = propagate(masses, start, np.zeros((2, 3)), ff, 0.2, 40)
    dirs = list((tmp_path / "scratch").iterdir())
    assert len(dirs) == 1
    assert len((dirs[0] / "calls.txt").read_text().splitlines()) == 41     # ONE JOB PER STEP
    assert traj.energy_drift() < 1e-4
    assert traj.potential[0] == pytest.approx(model(start)[0], abs=1e-10)


def test_parallel_trajectories_use_separate_directories(tmp_path):
    states = [{"coordinates": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.8 + 0.02 * k]]),
               "velocities": np.zeros((2, 3))} for k in range(4)]
    ic = tmp_path / "ic.xyz"
    io.write_initial_conditions(ic, H2, states)
    dyn_cli.main([str(ic), "--potential", str(potential_file(tmp_path)), "--dt", "0.2",
                  "--steps", "10", "--workers", "2", "-o", str(tmp_path / "run")],
                 out=stringio.StringIO())
    dirs = sorted((tmp_path / "scratch").iterdir())
    assert len(dirs) == 4
    for d in dirs:
        assert len((d / "calls.txt").read_text().splitlines()) == 11
