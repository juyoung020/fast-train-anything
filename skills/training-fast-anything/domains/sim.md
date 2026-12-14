# Simulators (physics, flight, robotics)

Contract shape: `sim` owns the state buffers (SoA `[n_env, …]`); integrate, contact, reset and observation run inside the step's one kernel with the state in registers and shared memory. Slot menus list integrator and contact-handling choices.

Pitfalls:
- fp64 in the reference: `spec.fp32_ok` says whether fp32 state stays within tolerance over the horizon; if false, keep fp64 state.
- Chaotic dynamics diverge after the horizon in `horizon.json`; L2 switches to distributions there — single-step L1 must still match.
- Contact and clamp branches: perturbing one env (`~env<e>`) exposes cross-env indexing and shared scratch.
- Substeps and integrator order are part of what is computed: read them from `step_fns` and `hyperparameters`, do not choose them.
- Termination checks run on the new state; reset draws are RNG sites that are injected under verification.
