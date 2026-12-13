# NVIDIA/physicsnemo-cfd

## Overview
Evaluation and utilization tools for trained CFD surrogate models (DoMINO, GeoTransolver, etc.). Not a solver. The valuable idea is "ML predictions as solver initial values".

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| Hybrid initialization greatly accelerates convergence | workflows/hybrid_initialization_example/README.md | Figure only, no numbers |

## Techniques
1. **ML + potential hybrid initialization**: `hybrid_initialization_tools/main.py`: weighted with a sin² ramp over the range where k is 1.5~3x the free stream.
2. **bf16 autocast inference**: `evaluation/models/inference_autocast.py`.
3. **Fingerprint metric cache**: `evaluation/benchmarks/metrics_cache.py` SHA-256.
4. **Case-sharded evaluation**: `benchmarks/distributed_utils.py`.

## Verification and measurement
- L2, force, physics residual and UQ metrics, CI.

## Anti-patterns
- The speed effect is shown only as figures without numbers.

## Sources
- https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/hybrid_initialization_tools/main.py
- https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/models/inference_autocast.py
- https://github.com/NVIDIA/physicsnemo-cfd/blob/06846c9fbc08b8e82551841897b5294f7e5ef82d/physicsnemo/cfd/evaluation/benchmarks/metrics_cache.py
