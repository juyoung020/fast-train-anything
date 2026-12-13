# flashinfer-ai/flashinfer analysis

## Overview
A serving kernel library used by vLLM and SGLang (attention, sampling, GEMM, MoE). Only partly relevant to training directly, but "CPU plan / GPU run separation", "graph-compatible variable sizes" and "sort-free sampling" apply directly to RL rollouts. Commit read `a27e4bd`.

## Speed claims
No quantitative numbers in the README (blog links).

## Techniques
1. **plan/run separation** (`attention/scheduler.cuh`): the work split is computed on the CPU from batch lengths, written to a pinned buffer, and `cudaMemcpyAsync`. The run kernel only reads the plan.
2. **KV chunk bisection**: the smallest chunk size such that the number of work items after splitting is ≤ the cap.
   ```cpp
   while (low < high) { mid=(low+high)/2; new_batch_size = Σ ceil(qo/qchunk)*ceil(kv/mid);
     if (new_batch_size > max_batch_size_if_split) low = mid+1; else high = mid; }
   ```
3. **CUDA Graph compatibility**: tile and buffer caps fixed with a dummy maximum size, split_kv always on in graph mode, only plan re-run.
4. **Paged KV** (`page.cuh`): indptr/indices/last_page_len.
5. **permuted smem** (`permuted_smem.cuh`) — `i*stride + (j ^ (i%8))`.
6. **Sort-free sampling** (`sampling.cuh`): inverse-CDF sample → bisect with two pivots → rejection retry. Pivots use IEEE operations without FTZ (#769/#774), and a deterministic block-scan option is available.
7. **JIT + prebuilt cache**: per-architecture jit-cache wheels, with a JIT fallback on version mismatch.

## Verification and measurement
PyTorch reference comparison and `benchmarks/` sweeps in `tests/`.

## Anti-patterns
- `probs *= inv_temp` has probabilities exceeding 1 at low temperature (PR #5088).
- History of FTZ pivot computation causing infinite loops/nondeterminism.

## Use in training
Sample RL rollout actions without a GPU sort, plan variable-length batches once per step on the CPU + asynchronous copy, and fix graphs at the maximum size.

## Sources
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/permuted_smem.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/sampling.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/page.cuh
- https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/README.md
