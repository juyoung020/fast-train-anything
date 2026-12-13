# Bitwise-deterministic sums via shared-memory block tree reduction + two-stage reduce instead of atomicAdd (`deterministic-reduction`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 3

Also known as: Bit-deterministic sums with a shared-memory block tree reduction + 2-stage reduce instead of atomicAdd / Do global sums in a single block to remove atomic-ordering nondeterminism (gradient norm) / Fix the reduction order across all ranks and batches to guarantee bit-identical results

## Cases

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/pufferl.cu · block_reduce_sum](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu), [src/algo.cu · ppo_loss_compute -> ppo_loss_reduce<<<1, LOSS_N>>>](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)
- Use in training: Make loss and statistics reductions deterministic to enable run-to-run bit comparison and regression tests

```
for (int s = nthreads / 2; s > 0; s >>= 1) {
    if (tid < s) smem[c * nthreads + tid] += smem[c * nthreads + tid + s];
    __syncthreads();
}
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/cuda_utils.cuh · global_sum_single_block_kernel / global_sum_deterministic](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [train_gpt2.cu · gpt2_calculate_grad_norm](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu)
- Use in training: For training that needs reproducibility debugging, fix reductions to two stages (per-block partial sums -> single block).
- Pitfalls: Single block is slow for large arrays — compute per-block partial sums first and use it only for the final stage.

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/custom_all_reduce.cuh · cross_device_reduce_1stage](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/custom_all_reduce.cuh), [benchmarks/benchmark_batch_invariance.py · main](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/benchmarks/benchmark_batch_invariance.py)
- Use in training: To reduce the mismatch between inference-engine and trainer log-probabilities (off-policy error) in RL, use batch-invariant deterministic kernels
- Pitfalls: Fixing the order gives up some performance (cannot balance link load by address rotation)

```
// note: we don't reorder the address so the accumulation order is the same
// for all ranks, ensuring bitwise identical results
```

