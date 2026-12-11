# Ne···HF at the level of Shu and Truhlar (2024)

The van der Waals complex Ne···HF is the test case of the iLP-ZPE paper
(Y. Shu and D. G. Truhlar, *J. Phys. Chem. A* **128**, 3625 (2024)). Its
dissociation energy (0.018 eV) is far below the zero-point energy of the HF
stretch (0.259 eV), so any leak of HF zero-point energy breaks the complex.

Everything below uses MN15/def2-TZVP with an ultrafine grid in Gaussian 16, as in
the paper. Run it in this directory; `g16` and `formchk` must be on the path.

## 1. Optimise and compute the Hessian

```bash
g16 nehf_opt_freq.gjf
formchk nehf.chk nehf.fchk
```

Check in `nehf_opt_freq.log` that the optimisation converged with no imaginary
frequency. The paper reports H–F 0.923 Å, Ne–F 3.239 Å and frequencies 4177
(H–F), 61 (Ne–CoMB) and 79 cm⁻¹ (degenerate bend).

## 2. Sample the initial conditions

Zero-point energy in every mode, placed on the real MN15 surface with the
anharmonic state-selected scheme, as in the paper (100 initial conditions):

```bash
qctpy-sample fixed-normal-mode nehf.fchk --potential nehf_mn15.py --quanta 0 -n 100 --seed 1 \
    -o nehf_ic.xyz
```

## 3. Propagate

0.5 fs steps for 5 ps, 28 trajectories at a time:

```bash
qctpy-dynamics nehf_ic.xyz --potential nehf_mn15.py --dt 0.5 --steps 10000 --workers 28 \
    --save-every 20 -o run_uncorrected
```

Add `--skip-finished` to resume a run that was interrupted.

## 4. Propagate with the iLP-ZPE correction

The same initial conditions, with the H–F bond (atoms 1-2) protected exactly as in
the paper: ZPE 0.259 eV, averaging interval 8 fs, threshold 0.0005 Hartree,
f1 = f2 = 100 and f3 = f4 = 1 (the defaults), published root:

```bash
qctpy-dynamics nehf_ic.xyz --potential nehf_mn15.py --dt 0.5 --steps 10000 --workers 28 \
    --save-every 20 --ilpzpe --ah-bonds 1-2 --zpe 0.259 --tau 8 --threshold 0.0005 \
    --zpe-seed 1 -o run_ilpzpe
```

Every option defaults to SHARC-MN 3.0, the code behind the published results (see
`qctpy/zpe/ilpzpe.py`). Each trajectory writes `traj_NNNNN_zpe.dat`, one line per
checkpoint, and `summary.dat` counts the checkpoints, leaks, applied corrections and
rejected corrections of every trajectory.
