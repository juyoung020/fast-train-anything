# Many independent jobs in one launch (`launch-coalescing`)

- Category: `divergence`
- Bottleneck: `host-sync`, `launch-overhead`, `memory-bandwidth`, `python-overhead`, `tail-latency`
- Repositories: 6

Also known as: Bundle operand rays of the same optical system and wavelength into one super-bundle for a single trace, with each operand reading only its slice / K independent builds in one launch / Merge neighboring and parallel maps into one with greedy map fusion (greedy_fuse) to remove intermediate-array round trips / Merge several mutually independent small kernels (optimizer updates, etc.) into one to remove launch overhead (argument-count cap) / Put multiple same-shape chunks (up to MAX_FUSED_TRANSFER_CHUNKS) as by-value structs in the 4KB kernel argument buffer for one launch — removes per-chunk launch storms and device-side argument uploads / multi_tensor_apply - pass tensor addresses, sizes and a block->(tensor, chunk) table as a kernel-argument struct to handle hundreds of tensors in a few launches

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/parlaunch.py · build_parallel](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/parlaunch.py), [gradsolve/cuda/onelaunch.py · build_onelaunch](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/onelaunch.py)
- Use in training: Bundle different env types into one kernel launch so waiting on the slowest entity is paid only once.

```
two launches cost the sum of their slowest trajectories; one launch costs about the larger
```

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- Evidence: [csrc/cuda/mem_kernels.cu · FusedTransferPack, load_and_reshape_multi_layer_fused_kernel](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/mem_kernels.cu)
- Use in training: Kernels moving many small arrays should pass pointer/length bundles as kernel args and launch once (within the 4KB arg limit)
- Pitfalls: chunks shorter than grid.x due to varying lengths exit early via n_tok

```
// One chunk of a fused transfer. The whole pack travels by value in the
// kernel-arg buffer (a full pack fits the 4 KB limit), so a fused launch
// needs no device-side parameter upload.
const int chunk_id = blockIdx.z / k_or_v_size;
```

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- Evidence: [csrc/multi_tensor_apply.cuh · TensorListMetadata / multi_tensor_apply](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_apply.cuh)
- Use in training: Bundle tens to hundreds of policy/value-network parameters so the optimizer does not run a per-tensor kernel every step
- Pitfalls: Table capacity is bound by the kernel-argument size limit - the larger the depth (number of tensor lists), the fewer tensors fit per launch
- Pitfalls: If a tensor spans the end, the last tensor is moved to slot 0 of the next batch and processing continues (code)

```
constexpr int depth_to_max_tensors[6] = {110, 64, 48, 36, 30, 24};   // capacity fitted to the 4KB kernel-argument limit
constexpr int depth_to_max_blocks[6] = {320, 320, 320, 320, 320, 320};
tl.block_to_tensor[loc_block_info] = loc_tensor_info - 1;
tl.block_to_chunk[loc_block_info] = chunk;
if (tensors_full || blocks_full || last_chunk) multi_tensor_apply_kernel<<<loc_block_info, block_size, 0, stream>>>(...);
```

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/backends/gpu/hlo/transforms/fusion/horizontal_fusion.cc · Maximum total kernel arguments (deduplicated inputs + outputs)](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/transforms/fusion/horizontal_fusion.cc)
- Use in training: The same principle as merging per-parameter-tensor Adam updates into one multi-tensor kernel
- Pitfalls: The merge size is capped by the total kernel-argument limit (CUDA parameter size)

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [optiland/optimization/batched_evaluator.py · BatchedRayEvaluator](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/optimization/batched_evaluator.py)
- Use in training: Do not sim/raycast separately per reward term - split and use the result of one batched call

```
# group every operand that requires real rays with the same optic and wavelength into one
# super-bundle ... traced together in one optic.trace_generic call
```

### [spcl/dace](../../analyses/spcl__dace.md)

- Evidence: [dace/transformation/auto/auto_optimize.py · greedy_fuse](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py), [dace/transformation/dataflow/map_fusion.py · MapFusion](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/dataflow/map_fusion.py)
- Use in training: Chains of elementwise operations in one kernel

