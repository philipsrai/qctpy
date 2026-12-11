"""Running ensembles of trajectories, in parallel, with files on disk.

Each trajectory runs in its own worker process, which builds its own force field.
For an external program this gives every running trajectory its own scratch
directory, so simultaneous jobs never share files.
"""

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from ..core import constants as c
from ..core import io
from .forces import force_field_from_file
from .verlet import propagate

_CRITERION = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*([<>])\s*([0-9.eE+-]+)\s*$")


def parse_stop(text):
    """
    A stop condition from text such as "1-3 > 6.0": the distance between atoms 1
    and 3 (numbered from 1) exceeds 6.0 Angstrom. Several conditions may be joined
    with commas; the trajectory stops at the first that holds.
    """
    if not text:
        return None
    criteria = []
    for part in text.split(","):
        match = _CRITERION.match(part)
        if match is None:
            raise ValueError(f"Cannot read the stop condition {part!r}. Use e.g. '1-3 > 6.0'.")
        i, j, sign, value = int(match[1]) - 1, int(match[2]) - 1, match[3], float(match[4])
        if i < 0 or j < 0 or i == j:
            raise ValueError(f"Atoms in {part!r} must be two different numbers from 1 upwards.")
        criteria.append((i, j, sign, value, part.strip()))

    def stop(time_fs, coordinates):
        for i, j, sign, value, label in criteria:
            d = float(np.linalg.norm(coordinates[i] - coordinates[j]))
            if (sign == ">" and d > value) or (sign == "<" and d < value):
                return label
        return None
    return stop


def write_trajectory(path, symbols, traj, save_every):
    """Multi-frame .xyz file of the saved frames, with time and energies in each comment line."""
    with open(path, "w") as f:
        for k, x in enumerate(traj.coordinates):
            step = min(k * save_every, len(traj.time_fs) - 1)
            f.write(f"{len(symbols)}\n")
            f.write(f"t_fs={traj.time_fs[step]:.4f} E_pot_Eh={traj.potential[step]:.10f} "
                    f"E_kin_Eh={traj.kinetic[step]:.10f}\n")
            for s, r in zip(symbols, x):
                f.write(f"{s:<3s} {r[0]:16.10f} {r[1]:16.10f} {r[2]:16.10f}\n")


ENERGY_HEADER = "# time_fs  E_pot_Eh  E_kin_Eh  E_total_Eh\n"


def _energy_line(t, e_pot, e_kin):
    return f"{t:12.4f} {e_pot:20.12f} {e_kin:20.12f} {e_pot + e_kin:20.12f}\n"


def write_energies(path, traj):
    """Time (fs) and potential, kinetic and total energy (Hartree) at every step."""
    with open(path, "w") as f:
        f.write(ENERGY_HEADER)
        for t, ep, ek in zip(traj.time_fs, traj.potential, traj.kinetic):
            f.write(_energy_line(t, ep, ek))


def write_zpe_events(path, events):
    """One line per checkpoint of the ZPE correction: bond, averaged energy, deficit, outcome."""
    k = c.HARTREE_TO_KJMOL
    with open(path, "w") as f:
        f.write("# time_fs  bond  average_bond_KE_kJmol  deficit_kJmol  applied  "
                "bond_gain_kJmol  final_cost  note\n")
        for e in events:
            gain = f"{e['gain'] * k:14.6f}" if "gain" in e else f"{'-':>14s}"
            cost = f"{e['cost']:12.3e}" if "cost" in e else f"{'-':>12s}"
            f.write(f"{e['time_fs']:10.3f} {e['bond']:4d} {e['average'] * k:14.6f} "
                    f"{e['deficit'] * k:14.6f} {'yes' if e['applied'] else 'no':>4s} {gain} {cost}  "
                    f"{e.get('reason', '-')}\n")


def _done_path(output, index):
    return os.path.join(output, f"traj_{index:05d}_done.json")


def _run_one(job):
    """Worker: one trajectory from one initial condition; writes its files and returns a summary."""
    index, symbols, masses, state, settings = job
    done = _done_path(settings["output"], index)
    if settings.get("skip_finished") and os.path.exists(done):
        with open(done) as f:
            return json.load(f)
    force_field = force_field_from_file(settings["potential"], symbols)
    stop = parse_stop(settings.get("stop"))
    name = os.path.join(settings["output"], f"traj_{index:05d}")
    corrector = None
    if settings.get("ilpzpe"):
        from ..zpe.ilpzpe import ILPZPE
        options = dict(settings["ilpzpe"])
        base_seed = options.pop("seed", None)
        # ONE RANDOM STREAM PER TRAJECTORY, REPRODUCIBLE FROM THE BASE SEED AND THE INDEX.
        seed = None if base_seed is None else np.random.default_rng([base_seed, index])
        corrector = ILPZPE(masses, dt_fs=settings["dt_fs"], seed=seed, **options)
    # ONE BLAS THREAD PER TRAJECTORY: THE ARRAYS ARE TINY, AND THE THREAD POOLS OF PARALLEL
    # WORKERS COMPETE FOR THE SAME PROCESSORS (A TENFOLD SLOWDOWN WAS MEASURED). THE LIMIT
    # REACHES ONLY LIBRARIES ALREADY LOADED, SO IT IS SET AFTER THE POTENTIAL AND SCIPY.
    with threadpool_limits(limits=1), open(name + "_energies.dat", "w", buffering=1) as live:
        # THE ENERGY FILE IS WRITTEN LINE BY LINE AS THE TRAJECTORY RUNS, SO PROGRESS CAN BE FOLLOWED.
        live.write(ENERGY_HEADER)
        traj = propagate(masses, state["coordinates"], state["velocities"], force_field,
                         settings["dt_fs"], settings["n_steps"], stop=stop,
                         save_every=settings["save_every"], callback=corrector,
                         reporter=lambda t, ep, ek: live.write(_energy_line(t, ep, ek)))
    write_trajectory(name + ".xyz", symbols, traj, settings["save_every"])
    result = {"index": index, "time_fs": traj.time_fs[-1], "stopped_by": traj.stopped_by,
              "max_deviation_kjmol": traj.energy_drift() * c.HARTREE_TO_KJMOL}
    if corrector is not None:
        write_zpe_events(name + "_zpe.dat", corrector.events)
        result.update({"zpe_checkpoints": corrector.n_checkpoints,
                       "zpe_leaking": corrector.n_leaking,
                       "zpe_corrections": corrector.n_corrections,
                       "zpe_rejected": corrector.n_rejected})
    # WRITTEN LAST: ITS PRESENCE MEANS THE TRAJECTORY FINISHED AND ALL ITS FILES ARE COMPLETE.
    with open(done, "w") as f:
        json.dump(result, f)
    return result


def run_ensemble(initial_conditions, potential, dt_fs, n_steps, output, stop=None,
                 save_every=10, workers=1, first=0, count=None, skip_finished=False,
                 ilpzpe=None):
    """
    Propagate the trajectories of an initial-conditions file.

    initial_conditions   file written by qctpy-sample
    potential            Python file with energy() and optionally gradient()
    output               directory for traj_NNNNN.xyz, traj_NNNNN_energies.dat, summary.dat
    first, count         which initial conditions to run (default: all)
    workers              number of trajectories run at the same time
    ilpzpe               None, or a dict of ILPZPE options (ah_bonds, zpe, tau_fs, ...; see
                         qctpy.zpe.ilpzpe) to apply the iLP-ZPE correction to every trajectory
    skip_finished        reuse trajectories that finished in an earlier run into the same
                         output directory (each leaves traj_NNNNN_done.json), so an
                         interrupted run can simply be started again
    Returns the list of per-trajectory summaries, also written to output/summary.dat.
    """
    symbols, states = io.read_initial_conditions(initial_conditions)
    states = states[first:first + count if count is not None else None]
    os.makedirs(output, exist_ok=True)
    parse_stop(stop)
    settings = {"potential": os.path.abspath(potential), "dt_fs": float(dt_fs),
                "n_steps": int(n_steps), "output": output, "stop": stop,
                "save_every": int(save_every), "skip_finished": bool(skip_finished),
                "ilpzpe": ilpzpe}
    jobs = []
    for k, state in enumerate(states):
        masses = state.get("masses")
        if masses is None:
            from ..core import elements as el
            masses = np.array([el.mass_of(s) for s in symbols])
        jobs.append((first + k, symbols, masses, state, settings))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_one, jobs))
    else:
        results = [_run_one(job) for job in jobs]

    zpe = bool(ilpzpe)
    with open(os.path.join(output, "summary.dat"), "w") as f:
        f.write("# trajectory  final_time_fs  largest_energy_deviation_kJmol"
                + ("  zpe_checkpoints  zpe_leaking  zpe_corrections  zpe_rejected" if zpe else "")
                + "  stopped_by\n")
        for r in results:
            counts = "".join(f" {r.get(key, 0):8d}" for key in
                             ("zpe_checkpoints", "zpe_leaking", "zpe_corrections", "zpe_rejected")) if zpe else ""
            f.write(f"{r['index']:6d} {r['time_fs']:14.4f} {r['max_deviation_kjmol']:16.6e}{counts}  "
                    f"{r['stopped_by'] or '-'}\n")
    return results
