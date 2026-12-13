# All-reduce over NVLink P2P IPC buffers: one-shot for small messages, two-shot (reduce-scatter+all-gather) for large (`custom-allreduce-p2p`)

- Category: `multi-device`
- Bottleneck: `communication`, `launch-overhead`
- Repositories: 1

Also known as: With NVLink P2P IPC buffers, one-shot for small messages and two-stage (reduce-scatter+all-gather) all-reduce for large messages

## Cases

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [csrc/custom_all_reduce.cuh · cross_device_reduce_1stage, cross_device_reduce_2stage, CustomAllreduce::allreduce](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/custom_all_reduce.cuh)
- Use in training: For all-reduce of tens to hundreds of KB of activations in tensor-parallel inference and training, a P2P single kernel has shorter latency than NCCL
- Pitfalls: Inside a CUDA Graph the peer pointers are unknown at capture time so rank data slots are enlarged and filled by exchanging IPC handles after capture
- Pitfalls: In stage 2 the same tid must gather the same elements to guarantee cross-device visibility

```
if (world_size_ == 2) { KL(ngpus, cross_device_reduce_1stage); }
else if ((world_size_ <= 4 && bytes < 512 * 1024) ||
         (world_size_ <= 8 && bytes < 256 * 1024)) { ...1stage }
```

