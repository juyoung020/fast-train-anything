# Reference document: Agner Fog — Software optimization resources

Source: https://www.agner.org/optimize/

## Contents (dates as shown on the site)
1. Optimizing software in C++ (2026-09-10): caches, alignment, branches, using the vectorizing compiler, function multiversioning (CPU dispatch).
2. Optimizing subroutines in assembly (2025-12-18): register allocation, breaking dependency chains (several accumulators), loop unrolling.
3. The microarchitecture of Intel, AMD and VIA CPUs (2026-05-23): ports, μop cache, loop buffer, conditions for store-to-load forwarding.
4. Instruction tables (2025-09-20): latency, reciprocal throughput and ports per instruction. The source that fixes the number of FMA accumulators = latency × throughput.
5. Calling conventions (2023-07-01).
- The site recommends Compiler Explorer (Godbolt) for checking compiler output.

## Linked techniques
- register-blocked-microkernel (12 accumulators of a 16×6 microkernel = FMA latency × 2 ports) → salykova__matmul.c.yaml (URL evidence)
- fma-latency-multi-accumulator → ARM-software__acle.yaml
