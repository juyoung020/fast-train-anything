# stas00/ml-engineering

## Overview
An open book on large-model training engineering. The most valuable code: `compute/accelerator/benchmarks/mamf-finder.py` (v4).

## Speed claims (measured table, BF16)
| GPU | MAMF | MSMF | Theory | Shape |
|---|---|---|---|---|
| H100 SXM | 853 (86.2%) | 786 (79.5%) | 989 | 2816x1536x40960 |
| H200 SXM | 850 (85.9%) | 755 (76.3%) | 989 | 1536x2816x40960 |
| B300 SXM | 1892 (84.1%) | 1519 (67.5%) | 2250 | 10752x14336x3072 |

## Techniques
- `achievable-peak-measurement`: each iteration `l2_cache.zero_()` (256MiB) + event recording after `C.copy_(C_rand)`, queueing the whole burst and synchronizing once at the end. Synchronizing every iteration costs 1.6–19% (depending on shape) and biases small shapes.
- `wave-quantization-tile-select`: 128B alignment, multiples of the (128,256) tile, number of tiles a multiple of the SM count. K only determines arithmetic intensity.
- `background-telemetry-sampler`: a 20 ms power and clock sampling thread.
- `straggler-rank-detection`: gpu-straggler-finder.py.

## Use in training
The MFU denominator is MSMF. Make policy networks and batch sizes multiples of the SM count and tiles.

## Sources
- https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py
- https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/README.md
