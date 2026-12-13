# linkedin/Liger-Kernel analysis

## Overview
Triton kernels for LLM training. Patches HF models with one line. The core is fusion, in-place updates and chunked processing. Commit read `48edc70`.

## Speed claims
| Claim | Source |
|---|---|
| Multi-GPU throughput +20%, memory -60% | README.md |
| LLaMA3-8B 4×A100 FSDP ~20% faster, memory -40% | README.md |
| Post-training loss memory up to -80% | README.md |

## Techniques
1. **Chunked FLCE** (`ops/fused_linear_cross_entropy.py`): `chunk_size = next_pow2(BT / ceil(V/(c·H)))`. Only chunk logits are built, the CE kernel writes the gradient in place, and right away the `grad_input` chunk and `grad_weight += g^T x` (FP32, addmm) are computed. The full B·T·V logits are never built at once.
2. **Gradient in the forward pass**: backward is only the grad_output multiplication, skipped if it is 1.0.
3. **Online softmax CE**: 2 loads + 1 store, exp2 and LOG2_E, int64 offsets (to prevent overflow).
4. **Fused normalization and activation**: only rstd is stored, Llama/Gemma casting modes as constexpr. On Blackwell, wide rows go on a 2D grid of 1024-column tiles (occupancy).
5. **Per-SM partial sums**: RMSNorm dW is summed from per-SM partial sums (no atomics).

## Verification and measurement
- `test/transformers`: comparison with the reference using per-dtype tolerances, `test/convergence`: training-curve agreement.
- Benchmarks: forward/backward/full × speed and peak memory, reusing the baseline from the test reference.

## Anti-patterns
- Block sizes tuned on H100 lack occupancy on B200.
- The in-place gradient overwrites the caller's tensor: protected with a branch.

## Use in training
For the loss of a large output layer (action, vocabulary) use chunking + forward-pass gradients, fuse normalization and activation, and do parameter-gradient reductions with per-SM partial sums.

## Sources
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_linear_cross_entropy.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/cross_entropy.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/swiglu.py
- https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/benchmark/BENCHMARK_GUIDELINES.md
