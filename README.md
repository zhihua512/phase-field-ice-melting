# Three-phase phase-field ice melting

MPI-parallel solver for the AC–CH–NS–energy model with phase-change-induced velocity divergence, latent heat, wall wettability and rigid-body ice motion. The default example is a short execution and performance test for the measured axisymmetric droplet profile, a 75 × 50 × 75 physical grid, a 5 × 5 MPI process grid, a time step of 1e-6 s, and 10,000 time steps (0.01 s). VTK snapshots are written to `data/` at step 0, every 1,000 time steps.

## Build and run

Requirements: GNU Fortran, an MPI implementation providing `mpif90` and `mpirun`, and GNU Make. Build the bundled FFT libraries and solver using:

```sh
make libraries
make
mpirun -np 25 ./PFMICE
```

The default example uses the measured axisymmetric droplet profile, a 75 × 50 × 75 physical grid, a 5 × 5 MPI process grid, a time step of 1e-6 s, and 10,000 time steps (0.01 s). VTK snapshots are written to `data/` at step 0, every 1,000 time steps, and at the final step. The example is a short execution and performance test, not a full melting simulation or a verified reproduction of a published figure. 

Runtime settings can be overridden without recompiling. For example, to run 10,000 steps without periodic output:

```sh
SIM_NSTEPS=10000 SIM_SAVE_EVERY=0 mpirun -np 25 ./PFMICE
```

The process grid is configured by `dims` in `constants.f90`. Its product must equal the number of MPI ranks; use compatible grid decompositions and rebuild after changing it.

## Dependencies

The bundled 2DECOMP&FFT and FFT sources retain their original attribution and documentation in `libs/`. Build them with the same compiler and MPI implementation used for the solver.
