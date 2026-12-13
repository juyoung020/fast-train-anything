# NVIDIA/TensorRT — public plugins and trtexec

Commit `249202464db09fcc17661af1c51a7f9c282e94cd`. The builder itself is closed source, so relevance partial.

## Techniques
1. **Residual + bias + LayerNorm in a single pass** (`fused-residual-layernorm-single-pass`): `skipLayerNormKernel.cu::skipln_vec`: VPT-element vector copy per thread, the (sum, sum of squares) kvp goes through `cub::BlockReduce` once, `rsqrt(E[x²]-μ²+ε)`. Multiplying by 1/ld first protects the fp16 range. The int8 version sums in half2.
2. **3-stream depth-2 overlap** (`copy-compute-stream-overlap`): `sampleInference.cpp::IterationBase`: input, compute and output streams, dependencies linked by events.
3. **Spin-wait synchronization** (`spin-wait-event-sync`): on by default. Note that it occupies one CPU core.
4. **CUDA Graph** (`cuda-graph-capture`): on by default; layer timing is impossible during the graph.
5. **Measurement defaults** (`measure-warmup-batch-sync`): warmup, duration, excluding transfers, separate profile run.
6. **Timing cache** (`persistent-disk-result-cache`).
- There is also a structure (`plugin/bertQKVToContextPlugin/fused_multihead_attention/`) that selects precompiled fused MHA kernels per architecture (sm75~sm120) and sequence length (64~512).

## Use in training
In a CPU simulation → GPU policy structure, overlap of 3 streams for observation H2D / compute / D2H. Measurement separates kernel numbers excluding transfers from end-to-end numbers.

## Anti-patterns
Do not measure throughput with per-layer profiling turned on.

## Sources
- https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/plugin/skipLayerNormPlugin/skipLayerNormKernel.cu
- https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleInference.cpp
- https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp
