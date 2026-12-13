# Per-architecture, per-type tuning policies (threads_per_block (`autotune-config-sweep`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `low-occupancy`, `tensor-core-underuse`
- Repositories: 8

Also known as: @triton.autotune - measure and cache a Config (block size, num_warps, num_stages) per problem key, with a pruning hook / Auto-tuning by grid search over tile constants (valid conditions pre-filtered) / Autotune keyed on chunk size, decay type and K/V / Generate a header for each block-size and parallelization combination, rebuild and measure (t/s), and pick the best setting / Measure and verify all kernel candidates exhaustively with cutlass_profiler / Measure top 5 tile/cluster/schedule configs per shape and topology, then generate C++ config code / Per-architecture and per-type tuning policy tables (threads_per_block, items_per_thread, load_modifier, delay constants) and nvbench-based tuning infrastructure / Search combinations of block size, stages, threads and rasterization with parallel compilation and multi-GPU measurement (early stopping supported)

## Cases

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- Evidence: [cub/cub/device/dispatch/tuning/tuning_scan.cuh · ScanLookbackPolicy / ScanLookaheadPolicy](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/device/dispatch/tuning/tuning_scan.cuh), [cub/benchmarks/CMakeLists.txt · bench/tuning build](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/benchmarks/CMakeLists.txt)
- Use in training: Do not hand-write reductions and scans - call the CUB device/block primitives inside kernels

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [media/docs/cpp/profiler.md · --warmup-iterations / --profiling-iterations / --verification-providers](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/profiler.md)
- Use in training: Run the GEMM shapes (M,N,K) used in training through the profiler to lock the best kernel configuration
- Pitfalls: Default warmup 10 iterations, compare with verification providers (cuBLAS etc.) enabled

### [bytedance/flux](../../analyses/bytedance__flux.md)

- Evidence: [docs/tuning_guide.md · --tune](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/docs/tuning_guide.md), [src/ag_gemm/tuning_config/config_ag_gemm_kernel_sm90_H800_tp8_nnodes1.cu · TuningConfigRegistry::add](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/ag_gemm/tuning_config/config_ag_gemm_kernel_sm90_H800_tp8_nnodes1.cu)
- Use in training: If training shapes are fixed, tune once and register; no runtime search afterwards.
- Pitfalls: Configs are separate files per GPU type, TP size and node count (H800 tp8 nnodes1, etc.)

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- Evidence: [fla/ops/common/chunk_h.py · @triton.autotune(key=['BT','USE_G','USE_GK','USE_GV','STATE_V_FIRST','K','V'])](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- Use in training: Leave length (T) out of the key to avoid retuning

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- Evidence: [utils/tune_gemm_config.py · GemmTuner.test_configuration](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/utils/tune_gemm_config.py)
- Use in training: Cache sizes differ per CPU, so set tile constants by a measured sweep
- Pitfalls: Backing up and restoring the original config (backup_config/restore_config) keeps the build from breaking if tuning fails

```
content += f"#define ROW_BLOCK_SIZE {row_block_size}\n"
content += f"#define COL_BLOCK_SIZE {col_block_size}\n"
content += f"#define PARALLEL_SIZE {parallel_size}\n"
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- Evidence: [scripts/kernel_10_autotuner.sh · BK_VALUES..NUM_THREADS_VALUES loop](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/scripts/kernel_10_autotuner.sh)
- Effect: claim: Kernel 9 auto-tuned 19721.0 GFLOP/s (kernel 6 18237.3); source: README.md; conditions: A6000
- Use in training: Do not hand-pick block and tile constants of custom kernels - choose per machine with a constraint filter + grid measurement
- Pitfalls: The best constants differ per GPU (runner.cu has separate constants for A100 and A6000)
- Pitfalls: With thousands of combinations, build time dominates

```
if ! (( (BN / WN) * (BM / WM) == NUM_WARPS )); then continue; fi
if ! (( (WM * WN) % (WARPSIZE * TM * TN * WN_ITER) == 0 )); then continue; fi
# only passing combinations get the runner.cu constants substituted by sed -> build -> measure
```

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- Evidence: [examples/gemm/example_gemm_autotune_early_stop.py · autotune](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm_autotune_early_stop.py)
- Use in training: Auto-select the best configuration per shape

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/triton/runtime/autotuner.py · Autotuner.__init__ (prune_configs_by, perf_model, top_k, restore_value, reset_to_zero, cache_results)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton/runtime/autotuner.py), [python/tutorials/06-fused-attention.py · keep (only BLOCK_M >= BLOCK_N if causal)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- Use in training: Bucket variable batch and sequence lengths and use them as the key, and remove retuning on rerun with cache_results
- Pitfalls: In-place-update kernels have tuning iterations contaminate the result unless restore_value/reset_to_zero is specified
- Pitfalls: Putting too many shape arguments in key means retuning whenever shapes change (beware of variable lengths during training)

```
@triton.autotune(configs=list(filter(keep, configs)),
                 key=["N_CTX", "HEAD_DIM", "FP8_OUTPUT", "warp_specialize"], ...)
# prune_configs_by = {'perf_model': ..., 'top_k': ..., 'early_config_prune': ...}
```

