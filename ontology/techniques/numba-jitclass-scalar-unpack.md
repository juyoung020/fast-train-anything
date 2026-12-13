# Numba @jitclass state/parameter structs, unpacked scalar aero derivatives, precomputed inverse inertia tensor (`numba-jitclass-scalar-unpack`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `python-overhead`
- Repositories: 1

Also known as: Numba @jitclass state/parameter structs with expanded scalar aero derivatives and precomputed inverse inertia tensor

## Cases

### [flight-test-engineering/PSim-RCAM](../../analyses/flight-test-engineering__PSim-RCAM.md)

- Evidence: [psim/physics.py · FDMState](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/physics.py), [psim/config.py · spec](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/config.py)
- Use in training: In Python-based dynamics kernels, cut per-step interpreter cost with statically typed fields and a precomputed inverse inertia matrix instead of dict/small-matrix lookups.
- Pitfalls: numba.experimental.jitclass is an experimental API and cannot be passed directly to SciPy integrate.ode callbacks; a Python wrapper halves the gain

```
@jitclass(state_spec)
class FDMState:
    ...
# Rate & Control Derivatives (Matrix/Array would be cleaner, but scalars are faster)
('INERTIA_TENSOR_b', float64[:,::1]),
('INV_INERTIA_TENSOR_b', float64[:,::1]),
```

