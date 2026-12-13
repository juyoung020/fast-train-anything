# byuflowlab/FLOWUnsteady analysis

## Overview
An unsteady aerodynamics and noise (FW-H, BPM) framework based on rVPM (reformulated vortex particle method). Wings and rotors use VLM/actuator lines and surfaces, and the wake uses particles. Particle kernels and FMM are in FLOWVPM (a separate repository). commit 66d9866.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| ~100x vs. mesh LES | README | Qualitative, no measurement script |

## Techniques
1. **FMM interaction**: `src/FLOWUnsteady_simulation.jl` default `vpm.UJ_fmm`, `FMM(p=4, ncrit=50, theta=0.4)`; direct summation selectable.
2. **Compute only where there is vorticity**: no mesh.
3. **Variable fidelity**: quasi-steady type (`*_quasisteady.jl`) ↔ unsteady rVPM.
4. **Output decimation**: `nsteps_save`, `nsteps_restart`.
5. **Particle cap**: `max_particles=1e5`; static particles are removed each step in reverse order.

## Anti-patterns
None (only single-node OpenMP constraints).

## Sources
- https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/README.md
- https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl
- https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_vehicle_vlm_unsteady.jl
