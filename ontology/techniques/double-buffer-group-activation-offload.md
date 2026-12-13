# Per-layer-group activation CPU offload with two dedicated d2h and h2d streams (`double-buffer-group-activation-offload`)

- Category: `gpu-residency`
- Bottleneck: `activation-memory`, `gpu-idle`, `pcie-transfer`
- Repositories: 1

Also known as: Layer-group activation CPU offload - two dedicated d2h and h2d streams, bulk offload one group late at group commit and bulk prefetch one group ahead in backward, copying tensors with the same storage only once

## Cases

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- Evidence: [swift/callbacks/activation_cpu_offload.py · AsyncDoubleBufferGroupOffloadHandler.bulk_offload_group / synchronize_on_group_commit_forward / bulk_reload_group](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/activation_cpu_offload.py)
- Use in training: In long-sequence training where activation memory is the bottleneck, cut memory without recomputation and hide the copies behind compute
- Pitfalls: Fully hidden only when layer compute time > the PCIe transfer time of that layer's activations (slower for short sequences)
- Pitfalls: Being double-buffered, it uses one more group of GPU memory than the synchronous version
- Pitfalls: FSDP parameters are excluded by a filter (offloading parameters conflicts with regathering), and _get_unique_tensor_key prevents duplicate copies of views
- Pitfalls: NPU falls back to synchronous copy because pinned async copy is not trusted

```
self.d2h_stream = get_torch_device().Stream()
self.h2d_stream = get_torch_device().Stream()
...
if self.layer_window_map[self.offloaded_group_count] == current_group:
    self.d2h_stream.wait_stream(get_torch_device().current_stream())
    get_torch_device().current_stream().wait_stream(self.d2h_stream)
    ...
    if self.offloaded_group_count < (self.num_offload_group - 1):
        self.bulk_offload_group(self.offloaded_group_count + 1)
```

