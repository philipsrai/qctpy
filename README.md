# QCTpy

Initial-condition sampling for quasiclassical trajectory (QCT) simulations.

QCTpy is released one sampling method at a time. Every method is a standalone module with a Python function, a command-line tool, automated tests against exact results, and a worked Jupyter notebook.

| Module | Status | Notebook |
|---|---|---|
| Microcanonical normal-mode sampling | available | [01_microcanonical.ipynb](notebooks/01_microcanonical.ipynb) |
| Fixed normal-mode (quantum-state-selected) sampling | planned | |
| Thermal (quantum Boltzmann) sampling | planned | |
| Wigner sampling | planned | |
| Thermal rotational sampling | planned | |
| EBK diatomic sampling | planned | |
| Bimolecular collisions | planned | |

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

This writes `initial_conditions.xyz`, an extended `.xyz` file with one frame per initial condition. Each atom line contains the symbol, position (Å) and velocity (Å/fs).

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
| Masses | amu (isotope masses; read from the `.fchk` file when available) |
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

## Licence

MIT. See [LICENSE](LICENSE).
