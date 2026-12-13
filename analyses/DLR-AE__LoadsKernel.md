# DLR-AE/LoadsKernel

## Overview
DLR's aircraft loads calculation tool (trim, maneuvers, gusts, landing, aero-structural coupling). Three parts are relevant to training: the integrator, noisy trim, and load-case distribution.

## Speed claims
None.

## Techniques
- **adams-bashforth-order-rampup** (`integrate.py::AdamsBashforth.time_step`)
  - Raises the order to 1st (Euler), 2nd, 3rd, 4th and 5th according to the amount of accumulated history.
  - Evaluates the right-hand-side function only once per step.
- **noisy-solver-fd-trim-settings** (`solution_sequences.py::iterative_trim`)
  - In trim calculations coupled with CFD, three fsolve options are changed.
  - `epsfcn=1e-3`: takes a large finite-difference step to secure the signal-to-noise ratio.
  - `xtol=1e-3`: loosens the tolerance because the residuals of the inner iterations accumulate.
  - `factor=0.1`: takes a small first step for robustness.
- **mpi-dynamic-task-farm** (`program_flow.py::run_main_multiprocessing`)
  - There are four tags: ready, start, done, exit.
  - The master sends the next sub-case to a worker that sent ready.
- **fd-linearization-state-space**: `approx_jacobian` builds the A, B, C, D matrices with epsilon 0.01.

## Verification and measurement
There is a test folder. Details were not checked.

## Use in training
- An AB integrator can be used for the right-hand side of an expensive flight model.
- Apply the FD step rule to trim or gradient calculations on a noisy simulation.
- Distribute evaluations of uneven length dynamically.

## Sources
- https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/integrate.py
- https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/solution_sequences.py
- https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/program_flow.py
