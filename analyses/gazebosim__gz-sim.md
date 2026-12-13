# gazebosim/gz-sim analysis

## Overview
The latest Gazebo. EnTT-based ECM + system plugins, physics plugins (gz-physics: DART/Bullet). One world per process: not a massively parallel RL structure, but it has techniques for cutting step cost. commit b24cfea.

## Speed claims
None.

## Techniques
1. **Synchronize only changed links**: `src/systems/physics/Physics.cc` `ChangedLinks`: if the engine gives `ChangedWorldPoses`, only those; otherwise iterate over all links. Pose-invariant links are skipped with `linkWorldPoses`.
2. **Static entity set**: `staticEntities`.
3. **Buffer cache**: `batchRayCache` (input clear and refill, output capacity kept), `stepOutput` reuse.
4. **PostUpdate parallelism**: `src/SimulationRunner.cc`: a resident thread per system + start/end `Barrier`, world SDF `parallel_postupdates` policy.
5. **RTF 0 = no waiting**: `updatePeriod = stepSize / RTF`, 0 ms if RTF≈0.
6. **Snapshot reset**: `ResetTo(initialEntityCompMgr)`.

## Verification and measurement
Google Benchmark (`test/benchmark/each.cc`, `ecm_serialize.cc`, `server_run.cc`) → JSON → `compare.py`. Guidance to pin the CPU governor to performance.

## Sources
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/test/benchmark/README.md
- https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/test/benchmark/each.cc
