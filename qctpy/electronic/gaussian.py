"""Gaussian 16 as a source of energies and gradients.

GaussianPotential runs one Gaussian job per geometry and offers the same
interface as any Python potential, so it plugs straight into sampling and
dynamics. A potential file for qctpy-sample or qctpy-dynamics needs only:

    from qctpy.electronic.gaussian import GaussianPotential
    g16 = GaussianPotential("MN15/def2TZVP Int=UltraFine", nproc=1, mem="2GB")
    energy, gradient = g16.energy, g16.gradient

HOW A STEP WORKS
    1. Write job.gjf with route  #P <method/basis and keywords> Force NoSymm
       (SP instead of Force when only the energy is needed). NoSymm keeps the
       input orientation, so the gradient matches the coordinates passed in.
       After the first step, Guess=Read restarts from the previous wavefunction.
    2. Run g16, check for "Normal termination", run formchk.
    3. Read "Total Energy" and "Cartesian Gradient" (Hartree/Bohr) from the .fchk.
       "Total Energy" holds the energy of the final method (MP2, CCSD, ...),
       not the SCF energy. The energy printed in the .log for the method is read
       as a cross-check, and a mismatch stops the run.

WORK DIRECTORIES
    Every GaussianPotential creates its own directory, so trajectories running at
    the same time never share .gjf, .chk or .log files. Gaussian's own scratch
    files (GAUSS_SCRDIR) are named by process and need no separation.
"""

import os
import pathlib
import re
import subprocess
import tempfile

import numpy as np

from ..core import constants as c
from ..core import io

ISOTOPE_LABELS = {"D": "H(Iso=2)", "T": "H(Iso=3)"}


# READING GAUSSIAN OUTPUT

_FLOAT = r"[-+]?\d*\.\d+(?:[EeDd][-+]?\d+)?"


def _number(text):
    return float(text.replace("D", "E").replace("d", "e"))


def parse_log_energy(text):
    """
    The final energy printed in a Gaussian .log, and the method it belongs to.

    Looks, from highest to lowest level, for CCSD(T)=, CCSD E(CORR)=, EUMP2 = and
    SCF Done, and returns the last value of the highest level found.
    """
    patterns = [
        ("CCSD(T)", rf"CCSD\(T\)=\s*({_FLOAT})"),
        ("CCSD", rf"E\(CORR\)=\s*({_FLOAT})"),
        ("MP2", rf"EUMP2\s*=\s*({_FLOAT})"),
        ("SCF", rf"SCF Done:\s+E\([^)]*\)\s*=\s*({_FLOAT})"),
    ]
    for method, pattern in patterns:
        values = re.findall(pattern, text)
        if values:
            return _number(values[-1]), method
    raise ValueError("No energy found in the Gaussian output.")


def normal_termination(text):
    """True if the last line mentioning termination reports normal termination."""
    lines = [line for line in text.splitlines() if "termination" in line]
    return bool(lines) and "Normal termination" in lines[-1]


def read_energy_and_gradient(fchk_path):
    """Total energy (Hartree) and Cartesian gradient (N, 3; Hartree/Bohr) from a .fchk file."""
    text = pathlib.Path(fchk_path).read_text()
    energy = io._fchk_block(text, "Total Energy")
    if energy is None:
        raise ValueError(f"{fchk_path} has no Total Energy.")
    gradient = io._fchk_block(text, "Cartesian Gradient")
    if gradient is not None:
        gradient = np.array([io._to_float(g) for g in gradient]).reshape(-1, 3)
    return io._to_float(energy[0]), gradient


# RUNNING GAUSSIAN

class GaussianPotential:
    """
    Energies and gradients from Gaussian 16.

    route        method, basis and keywords, e.g. "MN15/def2TZVP Int=UltraFine";
                 Force/SP, NoSymm and Guess=Read are added automatically
    charge, multiplicity
    nproc, mem   %NProcShared and %Mem for each job
    g16, formchk names or paths of the Gaussian executables
    workdir      directory for this potential's files; a new unique directory
                 under `scratch_root` (default: the current directory) if not given
    keep_logs    keep every job's .log as job_NNNNNN.log (default: keep only the last)
    """

    def __init__(self, route, charge=0, multiplicity=1, nproc=1, mem="1GB",
                 g16="g16", formchk="formchk", workdir=None, scratch_root=None,
                 keep_logs=False, check_log_energy=True):
        self.route = route.strip().lstrip("#").strip()
        self.charge, self.multiplicity = int(charge), int(multiplicity)
        self.nproc, self.mem = int(nproc), str(mem)
        self.g16, self.formchk = g16, formchk
        self.keep_logs, self.check_log_energy = keep_logs, check_log_energy
        if workdir is None:
            root = pathlib.Path(scratch_root or os.getcwd())
            root.mkdir(parents=True, exist_ok=True)
            workdir = tempfile.mkdtemp(prefix="g16_", dir=root)
        self.workdir = pathlib.Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.n_jobs = 0
        self._last = None

    def _input(self, symbols, coordinates, force):
        job = "Force" if force else "SP"
        guess = " Guess=Read" if (self.workdir / "job.chk").exists() else ""
        lines = [f"%Chk=job.chk", f"%NProcShared={self.nproc}", f"%Mem={self.mem}",
                 f"#P {self.route} {job} NoSymm{guess}", "", "qctpy step", "",
                 f"{self.charge} {self.multiplicity}"]
        for s, r in zip(symbols, np.asarray(coordinates, dtype=float)):
            lines.append(f"{ISOTOPE_LABELS.get(s, s):<9s} {r[0]:18.12f} {r[1]:18.12f} {r[2]:18.12f}")
        return "\n".join(lines) + "\n\n"

    def run(self, symbols, coordinates, force=True):
        """Run one job. Returns (energy in Hartree, gradient in Hartree/Bohr or None)."""
        (self.workdir / "job.gjf").write_text(self._input(symbols, coordinates, force))
        result = subprocess.run([self.g16, "job.gjf"], cwd=self.workdir,
                                capture_output=True, text=True)
        log_path = self.workdir / "job.log"
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        if result.returncode != 0 or not normal_termination(log):
            tail = "\n".join(log.splitlines()[-15:])
            raise RuntimeError(f"Gaussian failed in {self.workdir}.\n{tail}\n{result.stderr[-500:]}")
        conversion = subprocess.run([self.formchk, "job.chk", "job.fchk"], cwd=self.workdir,
                                    capture_output=True, text=True)
        if conversion.returncode != 0:
            raise RuntimeError(f"formchk failed in {self.workdir}: {conversion.stderr[-500:]}")
        energy, gradient = read_energy_and_gradient(self.workdir / "job.fchk")
        if self.check_log_energy:
            log_energy, method = parse_log_energy(log)
            if abs(log_energy - energy) > 1e-6:
                raise RuntimeError(
                    f"The .fchk Total Energy ({energy:.10f}) and the {method} energy in the "
                    f".log ({log_energy:.10f}) disagree in {self.workdir}. Check the route.")
        if force and gradient is None:
            raise RuntimeError(f"No Cartesian Gradient in {self.workdir}/job.fchk.")
        self.n_jobs += 1
        if self.keep_logs:
            log_path.rename(self.workdir / f"job_{self.n_jobs:06d}.log")
        return energy, gradient

    def _evaluate(self, symbols, coordinates, force):
        key = (tuple(symbols), np.asarray(coordinates, dtype=float).round(12).tobytes())
        if self._last is not None and self._last[0] == key and (self._last[2] is not None or not force):
            return self._last[1], self._last[2]
        energy, gradient = self.run(symbols, coordinates, force=force)
        self._last = (key, energy, gradient)
        return energy, gradient

    def energy(self, symbols, coordinates):
        """Energy in Hartree. Reuses the last job if it was at the same geometry."""
        return self._evaluate(symbols, coordinates, force=False)[0]

    def gradient(self, symbols, coordinates):
        """Gradient in Hartree/Bohr. Reuses the last job if it was a Force job at this geometry."""
        return self._evaluate(symbols, coordinates, force=True)[1]

    def energy_and_gradient(self, symbols, coordinates):
        """Both from a single Force job."""
        return self._evaluate(symbols, coordinates, force=True)
