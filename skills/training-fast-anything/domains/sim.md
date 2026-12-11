# Simulators (physics, flight, robotics)
- Port step functions CPU/Python -> C++/CUDA/Rust with a bit-exact or dtype-policy contract against the original (record single steps).
- Pillar `sim`: SoA layout, one thread per env, fixed-step integrators, branch-free contact code, codegen kernels from the original source instead of hand ports.
- fp64 -> fp32 is a result-changing optimization: gate it on training outcome, and keep per-step diff with an explicit, user-approved tolerance.
