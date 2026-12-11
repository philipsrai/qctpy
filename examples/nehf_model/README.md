# Analytic Ne⋯HF model

`nehf_model.py` is a fast stand-in for the MN15/def2-TZVP surface used by Shu and Truhlar,
*J. Phys. Chem. A* **128**, 3625 (2024). It reproduces the linear Ne⋯H–F structure, the
0.018 eV binding energy and the harmonic frequencies (61, 79, 79 and about 4150 cm⁻¹).
The atom order is F, H, Ne. The model lets the zero-point-energy leakage and its iLP-ZPE
correction be studied with hundreds of trajectories in minutes. For the MN15 reproduction
itself, see [../nehf](../nehf/README.md).

`results/` holds the model ensemble shown in
[notebooks/09_ilpzpe.ipynb](../../notebooks/09_ilpzpe.ipynb): 100 initial conditions (`nehf_ic.xyz`) and,
for each treatment (uncorrected; iLP-ZPE with the published root; with the sign-matched
root; with plain-mean averaging), the ensemble-average distances from `qctpy-analyse` (`*_distances.dat`),
the per-trajectory summary (`*_summary.dat`), the ensemble-mean energy change
(`*_energy.dat`) and every leaking checkpoint (`*_leaking.dat`).
They were made with

```bash
qctpy-sample fixed-normal-mode examples/nehf_model/nehf_model.xyz \
    --potential examples/nehf_model/nehf_model.py --quanta 0 -n 100 --seed 1 -o nehf_ic.xyz
qctpy-dynamics nehf_ic.xyz --potential examples/nehf_model/nehf_model.py --dt 0.5 --steps 10000 \
    --save-every 20 --workers 4 -o uncorrected
qctpy-dynamics nehf_ic.xyz --potential examples/nehf_model/nehf_model.py --dt 0.5 --steps 10000 \
    --save-every 20 --workers 4 --ilpzpe --ah-bonds 1-2 --zpe 0.259 --tau 8 --zpe-seed 1 \
    --root published -o published
qctpy-analyse published --pair 1-3 --pair 2-3 --pair 1-2 --dissociated 6
```

with `--root sign-matched -o signmatched` and `--averaging mean -o meanavg` for the other two.
