# Predict per-iteration minimum cycles (throughput bound) by optimally distributing load over candidate execution ports per instruction (`static-port-pressure-throughput`)

- Category: `diagnose`
- Bottleneck: `compute-bound`, `instruction-throughput`
- Repositories: 1

Also known as: Optimally distribute load over each instruction's candidate execution ports to predict the minimum cycles per loop iteration (throughput lower bound)

## Cases

### [RRZE-HPC/OSACA](../../analyses/RRZE-HPC__OSACA.md)

- Evidence: [osaca/semantics/arch_semantics.py · ArchSemantics.assign_optimal_throughput](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/arch_semantics.py), [osaca/data/spr.yml · per-instruction-form port_pressure and latency](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/data/spr.yml)
- Use in training: Feed the assembly of SIMD reward/dynamics loops to statically check port bottlenecks (FMA port saturation vs load ports)
- Pitfalls: Assumes an optimal schedule - front end and memory misses are not reflected (assumes L1 hits)
- Pitfalls: Refuses to output total throughput if an unknown instruction exists (--ignore-unknown treats it as 0 cycles)

