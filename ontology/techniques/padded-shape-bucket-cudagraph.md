# Capture CUDA Graphs per batch-size bucket (padded sequences), include sampling and verification in the graph, I/O via fixed pinned host buffers (`padded-shape-bucket-cudagraph`)

- Category: `launch-sync`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 4

Also known as: Bundle static parts into graphs with RewriteCUDAGraph and a per-shape graph via symbolic capture hints / CUDA Graph per decode batch-size bucket / Capture CUDA Graphs per batch-size bucket (filled with padding sequences), include sampling and verification in the graph, with fixed pinned host buffers for I/O / Pad batch sizes to predefined buckets and replay a CUDA Graph per bucket (FULL/PIECEWISE)

## Cases

### [deepseek-ai/DeepInfer](../../analyses/deepseek-ai__DeepInfer.md)

- Evidence: [deepinfer/worker/cuda_graph_runner.py · build_graph_batch_sizes, CudaGraphRunner.capture](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/worker/cuda_graph_runner.py), [deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py · MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py)
- Use in training: For small fixed-shape steps (decode, policy inference), graph capture + direct pinned-memory writes also eliminate D2H copies.
- Pitfalls: When kernels write pinned host memory directly, the source buffer must live until graph completion and the CPU reads after the completion event.

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- Evidence: [python/mlc_llm/compiler_pass/pipeline.py · RewriteCUDAGraph, AttachCUDAGraphSymbolicCaptureHints, AttachCUDAGraphAllocInitFunc](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py)
- Use in training: The compiler automatically finds and bundles graphable regions

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py · DecodeCudaGraphRunner](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py)
- Use in training: Remove decode-loop launch cost

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [vllm/compilation/cuda_graph.py · CUDAGraphWrapper.__call__](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/compilation/cuda_graph.py), [vllm/compilation/piecewise_backend.py · PiecewiseBackend](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/compilation/piecewise_backend.py)
- Use in training: For loops with hundreds of small kernels such as decode steps, remove launch cost with per-batch-size-bucket graphs (the same for RL environment step loops)
- Pitfalls: Padding token counts are tallied separately with CUDAGraphStat - wide bucket gaps make padding waste large
- Pitfalls: Parts whose shape changes often such as attention are left out of the graph (PIECEWISE) and only the rest is recorded

```
batch_descriptor = forward_context.batch_descriptor
if batch_descriptor not in self.concrete_cudagraph_entries:
    self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
        batch_descriptor=batch_descriptor)
```

