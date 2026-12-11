"""MN15/def2-TZVP (ultrafine grid) energies and gradients from Gaussian 16, as in
Shu and Truhlar, J. Phys. Chem. A 128, 3625 (2024).

Each trajectory (and each sampling run) creates its own work directory under
./g16_scratch. With 28 cores, run 28 trajectories at a time with nproc=1 each:
for a three-atom molecule that is faster than fewer jobs with more cores.
"""

from qctpy.electronic.gaussian import GaussianPotential

g16 = GaussianPotential("MN15/def2TZVP Int=UltraFine", charge=0, multiplicity=1,
                        nproc=1, mem="1GB", scratch_root="g16_scratch")

energy = g16.energy
gradient = g16.gradient
energy_and_gradient = g16.energy_and_gradient
