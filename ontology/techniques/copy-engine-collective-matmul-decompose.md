# Async TP: split all-gather+matmul into per-peer chunk matmuls, transfers via SymmetricMemory + cudaMemcpyAsync (`copy-engine-collective-matmul-decompose`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`
- Repositories: 1

Also known as: Async TP - split all-gather+matmul into per-peer piece matmuls, with transfers by SymmetricMemory + cudaMemcpyAsync (copy engine, 0 SMs), alternating two streams to offset wave-quantization loss

## Cases

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- Evidence: [https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487 · Async TP](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)
- Effect: claim: Llama3 8B forward ~29%, 70B ~20%, end to end ~8%; source: https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487; conditions: 64 H100, NVSwitch, within a node
- Use in training: Hide TP communication without taking SMs.
- Pitfalls: Gains only on large matmuls, node-local only

