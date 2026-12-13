# pytorch/gloo analysis

Commit f516f7802acd854a69deea3dd91639709384d890 · relevance partial

## Overview
The PyTorch CPU collective-communication backend. The algorithm table (docs/algorithms.md) is the core teaching material: P = number of processes, S = buffer size.

| Algorithm | Steps | Bytes |
|---|---|---|
| ring | P-1 | P·S |
| ring_chunked | 4P | 2S |
| halving_doubling | 2·lg P | 2S |

## Techniques
- **Segment-overlapping ring** (`gloo/allreduce.cc::ring`): chunks into at least 2P segments, reducing another segment while one is being sent. The segment upper bound is due to memory and cache.
- **halving-doubling**: favorable on high-latency networks (step count log).
- **NUMA and IRQ pinning, TSO** (docs/latency.md): an anecdote: 10Gb/s@CPU100% without TSO vs 40Gb/s@CPU30% with TSO.

## Use in training
NUMA pinning for synchronization and data-loader processes in CPU-distributed RL (many actors).

## Sources
- https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/algorithms.md
- https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/gloo/allreduce.cc
- https://github.com/pytorch/gloo/blob/f516f7802acd854a69deea3dd91639709384d890/docs/latency.md
