# JustVugg/colibri

## Overview
A C inference engine that runs huge MoE LLMs on an ordinary PC (56k stars). It places expert weights in VRAM/RAM/NVMe by routing heat ("weight JIT"). It is not a training engine, but its **tiered memory placement, asynchronous reads and measurement discipline** apply directly to training data pipelines and speed-experiment methodology.

## Speed claims
| Claim | Condition |
|---|---|
| GLM-5.2 744B 9.0–9.2 tok/s | 6x RTX 5090, fully resident, optional NUMA interleave |
| 2 NVMe mirrored +37.5% | Independent controllers |
| MTP speculation: 99.7–104.5 → 115.8–120.1 tok/s | Qwen3.6, CUDA, same output |
| MLA KV 57x smaller | Model architecture |

## Techniques
1. **Heat-based 3-tier residency** (`c/cu_tier.h` `cut_plan/cut_put/cut_score`, `.coli_usage`): per-layer LRU + a fixed hot set learned from conversations.
2. **Asynchronous read overlap**: the three expert matrices read with one `pread`, loader pool, one read per batch, router lookahead.
3. **Disk mirror**, **NUMA interleave** (dedicated 6.16 vs interleaved 8.9 tok/s).
4. **Autotuning only the scheduling knobs** (`c/autotune.py` `TUNABLE_KEYS`): knobs that affect quality are excluded, comparison by deterministic replay.
5. **Cost-benefit-gated speculative execution**.

## Verification and measurement (the most valuable part)
- `docs/benchmarking.md`: a "warning table" in which the same disk bandwidth comes out as 75~3683 MB/s depending on the method, 5 rules, a minimal report, one variable at a time, cross measurement, and retractions published too.
- `docs/experiments/glm52-decode-failure-ledger-2026-07-31.md`: for each rejected direction, the controlled evidence, the failure cause, and the condition for resuming. Example: +7.1% across processes became -18.8% in same-process ABBA.
- CI with comparison against a reference on tiny fixtures.

## Anti-patterns
- A win by an isolated kernel does not mean an end-to-end win (execution, synchronization and transfer dominate).
- Host-mapped zero-copy fine-grained reads 2.8 GB/s vs bulk DMA 56 GB/s.
- Compute-balance estimate of batch -46.2%.

## Sources
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/README.md
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/benchmarking.md
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/autotune.py
- https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/c/cu_tier.h
