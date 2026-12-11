# QCTpy

Initial-condition sampling for quasiclassical trajectory (QCT) simulations.


| Module | Status | Notebook |
|---|---|---|
| Microcanonical normal-mode sampling | available | [01_microcanonical.ipynb](notebooks/01_microcanonical.ipynb) |
| Fixed normal-mode (quantum-state-selected) sampling, harmonic and anharmonic | available | [02_fixed_normal_mode.ipynb](notebooks/02_fixed_normal_mode.ipynb) |
| Thermal (quantum-Boltzmann) sampling, harmonic and anharmonic | available | [03_thermal.ipynb](notebooks/03_thermal.ipynb) |
| Wigner sampling, ground state and thermal | available | [04_wigner.ipynb](notebooks/04_wigner.ipynb) |
| Thermal rotational sampling, added to any method | available | [05_rotation.ipynb](notebooks/05_rotation.ipynb) |
| EBK (semiclassical) rovibrational sampling of diatomics | available | [06_ebk_diatomic.ipynb](notebooks/06_ebk_diatomic.ipynb) |
| Bimolecular collisions from any two sampled reactants | available | [07_bimolecular.ipynb](notebooks/07_bimolecular.ipynb) |

| Dynamics | Status | Notebook |
|---|---|---|
| Velocity Verlet trajectories and parallel ensembles (`qctpy-dynamics`) | available | [08_dynamics.ipynb](notebooks/08_dynamics.ipynb) |
| Gaussian 16 energies and gradients (DFT, MP2, CCSD, CCSD(T)) | available | [examples/nehf](examples/nehf/README.md) |
| iLP-ZPE zero-point-energy leakage correction (Shu and Truhlar 2024) | available | [09_ilpzpe.ipynb](notebooks/09_ilpzpe.ipynb), [examples/nehf](examples/nehf/README.md) |
| Ensemble-average distances and dissociated fractions (`qctpy-analyse`) | available | [09_ilpzpe.ipynb](notebooks/09_ilpzpe.ipynb) |
| Energy per normal mode and per bond of sampled initial conditions (`qctpy-modes`) | available | |

## Install

```bash
git clone https://github.com/philipsrai/qctpy.git
cd qctpy
pip install -e ".[test]"
```

To run the notebooks you also need `pip install -e ".[notebooks]"`.

## Quick start

From the command line, with a Gaussian `.fchk` file from a frequency calculation:

```bash
qctpy-sample microcanonical examples/water/water.fchk --energy 50 --unit kjmol -n 100 --seed 1
```

Without a Gaussian calculation, give an `.xyz` file and a Python potential instead (a file defining `energy(symbols, coordinates)` that returns Hartree; the Hessian is computed numerically). Fixed normal-mode sampling then uses the anharmonic state-selected scheme, which puts every sample exactly on the requested energy on the real surface:

```bash
qctpy-sample fixed-normal-mode examples/water/water_model.xyz \
    --potential examples/water/water_model.py --quanta 0 3 0 -n 100 --seed 1
```

The anharmonic scheme places the modes one after another, in random order as in ANT and SHARC. Each mode is charged with any change of the potential, including changes caused by its coupling to modes already placed. In floppy molecules this can move energy out of stiff modes before the trajectory starts. `--mode-order ascending` places the softest modes first, which avoids that. To see how much energy each sample actually holds in each mode, and the kinetic energy along and across a chosen bond:

```bash
qctpy-modes initial_conditions.xyz --reference examples/water/water_model.xyz \
    --potential examples/water/water_model.py --bond 1-2
```

Every normal-mode method accepts `--rotational-temperature T` to add thermal rotation on top of the vibrational state. For a diatomic in a chosen state (v, J) on an anharmonic curve:

```bash
qctpy-sample ebk-diatomic examples/hf/hf.xyz --morse 590 0.9168 2.2266 --v 2 --J 5 -n 100 --seed 1
```

To set up collisions, sample each reactant on its own and combine the files (a plain `.xyz` file is an atom or a molecule at rest):

```bash
qctpy-sample ebk-diatomic examples/hf/hf.xyz --morse 590 0.9168 2.2266 --v 1 --J 3 -n 1000 -o hf_states.xyz
qctpy-sample bimolecular --reactant-a examples/collision/h.xyz --reactant-b hf_states.xyz \
    --separation 8 --b-max 3 --temperature 300 -n 1000 -o collisions.xyz
```

To propagate the initial conditions (here 8 trajectories at a time):

```bash
qctpy-dynamics initial_conditions.xyz --potential examples/water/water_model.py \
    --dt 0.1 --steps 2000 --workers 8 -o water_run
```

To correct zero-point-energy leakage of chosen A–H bonds with iLP-ZPE, and then follow interatomic distances over the ensemble:

```bash
qctpy-dynamics nehf_ic.xyz --potential examples/nehf_model/nehf_model.py --dt 0.5 --steps 10000 \
    --workers 4 --ilpzpe --ah-bonds 1-2 --zpe 0.259 --tau 8 -o corrected
qctpy-analyse corrected --pair 1-3 --pair 2-3 --dissociated 6
```

To use Gaussian 16 instead of an analytic surface, the potential file is three lines:

```python
from qctpy.electronic.gaussian import GaussianPotential
g16 = GaussianPotential("MN15/def2TZVP Int=UltraFine", nproc=1, mem="1GB")
energy, gradient, energy_and_gradient = g16.energy, g16.gradient, g16.energy_and_gradient
```

Each step is one Gaussian job, read from its `.fchk` (the final method's energy, so MP2 and CCSD runs get the correlated energy). Every trajectory has its own work directory. See [examples/nehf](examples/nehf/README.md) for a complete workflow.

Each sampling command writes `initial_conditions.xyz`, an extended `.xyz` file with one frame per initial condition. Each atom line contains the symbol, position (Å), velocity (Å/fs) and mass (amu).

From Python:

```python
from qctpy.core import io
from qctpy.sampling import sample_microcanonical

system = io.read_fchk("examples/water/water.fchk")
result = sample_microcanonical(system["coordinates"], system["masses"], system["hessian"],
                               total_energy=50.0, unit="kjmol", n_samples=100, seed=1)
first = result["samples"][0]        # coordinates (Å), velocities (Å/fs), mode energies
```

## Units

| Quantity | Unit |
|---|---|
| Coordinates | Å |
| Velocities | Å/fs |
| Masses | amu (isotope masses; read from the `.fchk` file when available, and carried in every output file) |
| Energies | kJ/mol by default; kcal/mol, eV, cm⁻¹ and Hartree accepted |
| Hessian | Hartree/Bohr² |

## Tests

```bash
pytest
```

The tests check results against exact theory, for example:
- the harmonic frequency of a diatomic;
- the Beta(1, s−1) distribution of mode energies under microcanonical sampling;
- that every sample has exactly the requested harmonic energy.

## References

- W. L. Hase and D. G. Buckowski, *Chem. Phys. Lett.* **74**, 284 (1980): microcanonical normal-mode sampling.
- G. H. Peslherbe, H. Wang and W. L. Hase, *Adv. Chem. Phys.* **105**, 171 (1999): Monte Carlo sampling for classical trajectory simulations.
- W. L. Hase, "Classical trajectory simulations: initial conditions", in *Encyclopedia of Computational Chemistry*, Vol. 1, p. 402 (Wiley, 1998): thermal normal-mode sampling as in VENUS.
- E. Wigner, *Phys. Rev.* **40**, 749 (1932); M. Hillery, R. F. O'Connell, M. O. Scully and E. P. Wigner, *Phys. Rep.* **106**, 121 (1984): the Wigner distribution.
- R. N. Porter, L. M. Raff and W. H. Miller, *J. Chem. Phys.* **63**, 2214 (1975): quasiclassical selection of initial rovibrational states of a diatomic, as used in VENUS.
- Y. Shu and D. G. Truhlar, *J. Phys. Chem. A* **128**, 3625 (2024), Appendix: anharmonic vibrational state-selected sampling, as in ANT and SHARC.

## Licence

MIT. See [LICENSE](LICENSE).
