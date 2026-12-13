# In backward launch input all-gather / dgrad reduce-scatter async first and run dgrad and wgrad GEMMs meanwhile (`tp-comm-wgrad-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 3

Also known as: In TP column_linear forward, launch all-gather async and meanwhile matmul the local-shard input × local weight first / In backward, launch input all-gather/dgrad reduce-scatter asynchronously first and run dgrad/wgrad GEMMs in between (CUDA_DEVICE_MAX_CONNECTIONS=1 guarantees issue order) / Overlap TP communication pipelines using TE userbuffer - 16 communication SMs by default, GEMM-ReduceScatter split into 4, CUDA_DEVICE_MAX_CONNECTIONS=1 required

## Cases

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · CommOverlapConfig.tp_comm_overlap / num_splits](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md), [src/megatron/bridge/training/comm_overlap.py · CommOverlapConfig](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/src/megatron/bridge/training/comm_overlap.py)
- Use in training: Knobs for tuning communication SM count and split count by profiling.
- Pitfalls: Small splits increase exposed communication, large ones lose to GEMM wave quantization - 4 is usually optimal (docs).
- Pitfalls: Userbuffers are registered statically at init - not possible if the active shape changes per step.

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/tensor_parallel/layers.py · LinearWithGradAccumulationAndAsyncCommunication.backward](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/tensor_parallel/layers.py)
- Use in training: Issue communication ahead of independent GEMMs in model-parallel backward.
- Pitfalls: With multiple hardware queues, communication kernels get pushed behind the GEMM and overlap breaks - depends on the environment variable.

```
handle = dist_all_gather_func(all_gather_buffer, input, group=tp_group, async_op=True)
# Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
# gather is scheduled before the input gradient computation
total_input = all_gather_buffer
grad_input = grad_output.matmul(weight)
if ctx.sequence_parallel and wgrad_compute: handle.wait()
```

### [huggingface/nanotron](../../analyses/huggingface__nanotron.md)

- Evidence: [src/nanotron/parallel/tensor_parallel/functional.py · _ColumnLinearAsyncCommunication.forward (same_device_shard)](https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/parallel/tensor_parallel/functional.py)
- Use in training: While waiting on communication, compute what is possible with data already arrived first (removes GPU idle).
- Pitfalls: Backward must also be ordered so the two all-gather/reduce-scatter handles are waited on after the wgrad computation.

```
handle = dist.all_gather_into_tensor(gathered_tensor, tensor, group=group, async_op=True)
# Compute a shard of column_linear in the same time of AllGather
# We could compute the matmul of current holding shard and the current rank's weight
```

