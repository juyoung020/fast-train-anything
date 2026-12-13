# OpenMDAO/dymos — multidisciplinary dynamic optimal control (relevance: partial)

## Overview
On top of OpenMDAO, trajectory optimization is solved with pseudospectral (Gauss-Lobatto, Radau), Birkhoff, explicit shooting and Picard shooting transcriptions. No speed numbers.

## Techniques
1. **Node-axis vectorized ODE**: the ODE takes arrays of size `num_nodes` and evaluates them at once. The diagonal Jacobian is declared with `rows=cols=arange` (`examples/brachistochrone/brachistochrone_ode.py`).
2. **Kronecker sparse defect Jacobian** (`radau_defect_comp.py`): the pattern and values are declared only once in setup with `sp.kron(D, I_size)`.
3. **Jacobian coloring** (`driver.declare_coloring()`): columns to be differentiated simultaneously are grouped, reducing the number of evaluations to the number of colors.
4. **ph adaptive mesh** (`grid_refinement/ph_adaptive/ph_adaptive.py`): the order increase is set as P = log(error/tolerance)/log(order), and the segment is split if it exceeds the upper limit. The next solve starts from the previous solution.

## Verification and measurement
- `benchmark/benchmark_*.py`: for each combination of transcription, compression and optimizer, the solution is verified with `assert_near_equal`.

## Use in training
- Vectorize the model along the time axis to reduce Python calls.
- Declare constant-block derivatives once by structure.
- Raise the resolution only in segments with large error.
- Use a coarse solution as a warm start.

## Sources
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/transcriptions/pseudospectral/components/radau_defect_comp.py
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/grid_refinement/ph_adaptive/ph_adaptive.py
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/dymos/examples/brachistochrone/brachistochrone_ode.py
- https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/benchmark/benchmark_brachistochrone.py
