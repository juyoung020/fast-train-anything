# Contiguous parameter and gradient buffers, async reduce-scatter/all-reduce issued per bucket as soon as its gradients are ready (`bucketed-grad-reduce-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`, `latency-bound`, `launch-overhead`
- Repositories: 4

Also known as: Concatenate small gradient tensors into a fusion buffer up to a byte threshold for a single collective / Hook AccumulateGrad nodes to async all-reduce each 25MB bucket when full, wait in an end-of-backward callback; no_sync during accumulation / Issue a per-parameter asynchronous all-reduce as soon as the gradient is ready to overlap communication with backward / Keep parameters and gradients in contiguous buffers and launch async reduce-scatter/all-reduce per bucket as soon as its gradients are ready (_coalescing_manager)

## Cases

### [NVIDIA/Megatron-LM](../../analyses/NVIDIA__Megatron-LM.md)

- Evidence: [megatron/core/distributed/param_and_grad_buffer.py · _ParamAndGradBucketGroup.start_grad_sync / finish_grad_sync / register_grad_ready](https://github.com/NVIDIA/Megatron-LM/blob/5dc6e1b14c65841679e3553ae4342781d56a219d/megatron/core/distributed/param_and_grad_buffer.py)
- Use in training: Standard pattern for overlapping data-parallel backward with gradient communication. Bucket size balances latency and bandwidth.
- Pitfalls: Must be a no-op on the first batch and during gradient accumulation (start_grad_sync comment).

### [horovod/horovod](../../analyses/horovod__horovod.md)

- Evidence: [horovod/common/controller.cc · Controller::FuseResponses](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/controller.cc), [horovod/common/fusion_buffer_manager.cc · FusionBufferManager](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/fusion_buffer_manager.cc)
- Use in training: Merge small parameter gradients of RL policy/value nets into one flat buffer for a single all-reduce
- Pitfalls: With batched D2D memcpy each tensor is aligned with 16B padding (BATCHED_D2D_PADDING)
- Pitfalls: Tensors with different dtype, device, scale or reduce op cannot be fused; mixed-precision models split buckets

```
if (response.response_type() == new_response.response_type() &&
    response.devices() == new_response.devices() &&
    response.tensor_type() == new_response.tensor_type() &&
    tensor_size + new_tensor_size <= TensorFusionThresholdBytes() &&
    response.prescale_factor() == new_response.prescale_factor() && ...) {
  // These tensors will fuse together well.
  tensor_size += new_tensor_size;
```

### [huggingface/picotron](../../analyses/huggingface__picotron.md)

- Evidence: [picotron/data_parallel/data_parallel.py · DataParallelBucket (bucket_cap_mb=25, grad_acc_fn.register_hook, require_backward_grad_sync)](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py), [picotron/data_parallel/bucket.py · BucketManager](https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/bucket.py)
- Use in training: Minimal reference when hand-writing DDP.
- Pitfalls: On gradient accumulation steps, set require_backward_grad_sync=False to skip communication.

```
grad_acc_fn = param_tmp.grad_fn.next_functions[0][0]
grad_acc_fn.register_hook(self._make_param_hook(param, self.bucket_manager))
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [tests/adapters.py · get_ddp: overlaps communication with backprop computation by asynchronously communicating gradients as they are ready](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py), [tests/adapters.py · ddp_on_after_backward (finish_gradient_synchronization)](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/adapters.py)
- Use in training: In multi-GPU training, start communication from the last layer's gradient
- Pitfalls: All asynchronous handles must be waited on before the optimizer step (on_after_backward hook)
- Pitfalls: Per-parameter communication hits a latency limit with many small tensors - bundling into buckets is the next step (PyTorch DDP default)

```
This container should overlaps communication with backprop computation
by asynchronously communicating gradients as they are ready
in the backward pass. The gradient for each parameter tensor
is individually communicated.
```

