# flight-test-engineering/PSim-RCAM analysis

## Overview
A Python simulator combining the GARTEUR RCAM nonlinear 6DOF civil-aircraft flight dynamics model with landing-gear ground reaction, first-order actuator lag, a turbofan engine deck and FlightGear UDP visualization. It aims at a 400 Hz real-time loop with Numba `@jit`/`@jitclass` and multirate asynchronous workers (processes and threads). relevance: partial.

## Speed claims
No measured benchmark numbers (the README gives a target loop rate of 400 Hz, engine deck 10 Hz, UDP output 60 Hz).

## Techniques
- **Numba `jitclass` + scalar expansion (`numba-jitclass-scalar-unpack`)**: the parameter specifications of `FDMState` in `psim/physics.py` and of `psim/config.py` are declared with Numba `jitclass`, aerodynamic coefficients are expanded into scalar fields instead of matrices, and `INV_INERTIA_TENSOR_b` is precomputed at initialization.
- **Dummy JIT warm-up before the loop (`jit-dummy-warmup`)**: `compile_numba_functions` of `main.py` pre-calls the physics and environment Numba functions with a dummy state to prevent compilation delay during the real-time loop.
- **Asynchronous multirate workers + latest-value queue (`async-multirate-worker-queue`)**: `engine_worker` of `psim/propulsion.py` runs at 10 Hz with a `mp.Process` + `maxsize=1` queue, and `disk_logging_worker` of `psim/helpers.py` is split into a separate thread so CSV I/O does not block the main loop.

## Verification and measurement method
There are no automated unit tests, reference-model comparisons or performance benchmark scripts.

## Anti-patterns
- **SciPy `integrate.ode` ↔ Numba Python wrapper bottleneck (`psim/physics.py`)**: `RCAM_model` is compiled with Numba, but the integrator (`dopri5`) is a SciPy object, so a `RCAM_model_wrapper` Python function must be passed through at every RK stage. Python overhead disappears completely only if the integrator loop itself is integrated into Numba.
- **Engine-deck `pandas.DataFrame.query()` interpolation (`psim/propulsion.py`)**: `_interp_altMNPC` calls 4 string queries and `to_numpy()` and `np.where` per interpolation. Replacing it with a static 3D array + uniform/bisection indexing (`table-interp-search`) would allow processing in the main loop without multiprocess isolation (estimated).
- **Unnecessary copies on the hot path (`psim/physics.py`)**: `array_interp` copies a read-only table with `np.copy(data_array)` every time.
- **Unexplained JIT bug left in place (`psim/physics.py`)**: when instability occurred with Numba enabled in `control_norm`, it was bypassed by commenting out and no test was left.

## Sources
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/main.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/physics.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/config.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/propulsion.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/environment.py
- https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/helpers.py
