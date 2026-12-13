# MPI master sends the next load case to workers signaling ready (ready/start/done/exit tags), results as per-case HDF5 (`mpi-dynamic-task-farm`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`
- Repositories: 1

Also known as: Dynamic distribution where the MPI master sends the next load case to whichever worker signals ready (ready/start/done/exit tags); results per case in HDF5

## Cases

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- Evidence: [loadskernel/program_flow.py · ProgramFlow.run_main_multiprocessing](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/program_flow.py)
- Use in training: For evaluations of varying length (per scenario/opponent episodes), ready-based work distribution instead of static splits reduces tail waiting.

