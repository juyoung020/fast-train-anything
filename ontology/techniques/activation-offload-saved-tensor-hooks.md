# Offload activations to CPU via saved_tensors_hooks, overlapping transfers on a separate stream (`activation-offload-saved-tensor-hooks`)

- Category: `memory-saving`
- Bottleneck: `activation-memory`, `gpu-idle`, `pcie-transfer`
- Repositories: 2

Also known as: Activation offloading - communication-only stream + pinned memory + keep the latest N on GPU (stash)

## Cases

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [docs/source/reducing_memory_usage.md · Activation offloading](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md)
- Use in training: Push activation peaks to CPU RAM for long context when checkpointing is not enough
- Pitfalls: Tensors reused soon, like outputs, are not offloaded (selected by size and context)

### [meta-pytorch/torchtune](../../analyses/meta-pytorch__torchtune.md)

- Evidence: [torchtune/training/_activation_offloading.py · OffloadActivations](https://github.com/meta-pytorch/torchtune/blob/adf8db3311f433ad0cf1cd4cf2792e9aa284ea52/torchtune/training/_activation_offloading.py)
- Use in training: Use together with checkpointing to keep large microbatches even at long context while hiding transfers behind compute
- Pitfalls: Tensors below min_offload_size (default 1024 bytes) are not offloaded
- Pitfalls: Increasing max_fwd_stash_size (default 5) improves overlap but raises memory
- Pitfalls: If views are alive in backward, release must be deferred with record_stream (Track views note)
- Pitfalls: Check that virtual memory is sufficient before using pinned memory

```
self.s1 = torch.Stream()  # comms stream
# Sync in, offload, and add an event to sync back later
self.s1.wait_stream(self.s0)
cpu_tensor.copy_(activation, non_blocking=True)
event = self.s1.record_event()
self.fwd_stash[tensor_id] = (activation, event)
```

