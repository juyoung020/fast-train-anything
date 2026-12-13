# upb-lea/gym-electric-motor

## Overview
A Gymnasium RL environment that ties an electric drive train (power source → converter → motor → mechanical load) into an ODE. Continuous (cont) and switching (finite) control, with current, speed and torque control tasks. Single environment, numpy.

## Speed claims
None.

## Techniques
1. **Constant matrix × feature vector** (`permanent_magnet_synchronous_motor.py::_update_model`, `synchronous_motor.py::electrical_ode`): build the matrix once when parameters change, and evaluation is a single `np.matmul`. A form that suits batch and GPU porting.
2. **Automatic passing of the analytic Jacobian** (`physical_systems.py::SCMLSystem.__init__`): if `HAS_JACOBIAN`, jac is given to LSODA/Radau/BDF.
3. **Euler substeps + a dedicated nsteps==1 path** (`solvers.py::EulerSolver`).
4. **Reusing the derivative buffer** (`_system_eq_placeholder`).
5. **Batch generation of reference signals** (`subepisoded_reference_generator.py`).

## Verification and measurement
Per-module pytest. No benchmark.

## Anti-patterns
A Python list comprehension + an integrate call at every switching instant.

## Sources
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/physical_systems.py
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/solvers.py
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/physical_systems/electric_motors/permanent_magnet_synchronous_motor.py
- https://github.com/upb-lea/gym-electric-motor/blob/b474daf9cf1ef55e9161009cb06bb996072d0df0/src/gym_electric_motor/reference_generators/subepisoded_reference_generator.py
