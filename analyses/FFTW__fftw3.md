# FFTW/fftw3

## Overview
Codelet generator (genfft, OCaml) + measurement-based planner + wisdom. The classic of "code generation + automatic selection by measurement".

## Techniques
1. **DAG-scheduled codelet generation** (`dag-scheduled-codelet-generator`): `genfft/algsimp.ml` (algebraic simplification, hash CSE), `genfft/schedule.ml` (instruction ordering by recursive partitioning of the dependency DAG → lower register pressure), `gen_notw.ml`.
2. **Measured plan search** (`measured-plan-search`): `kernel/planner.c` `evaluate_plan`: MEASURE uses real time, ESTIMATE uses operation counts, falls back to estimation when no cycle counter exists, timelimit. Reuse through wisdom (`api/import-wisdom.c`).
3. **ISA macro layer** (`isa-feature-tiered-kernels`): `simd-support/simd-avx.h`, `simd-neon.h`.

## Use in training
At training start, measure candidate kernels, pick, and cache per machine in a file; the next run is immediate.

## Pitfalls
The GitHub source has no generated codelets (use the distribution tarball).

## Sources
- https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/kernel/planner.c
- https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/schedule.ml
- https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/algsimp.ml
