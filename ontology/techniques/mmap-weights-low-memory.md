# mmap weights and KV cache so they spill to disk under memory pressure (`mmap-weights-low-memory`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `serialization`
- Repositories: 2

Also known as: Keep weights and KV cache in mmap, spilling to disk when memory is short / Map GGUF weights with mmap to remove load time and copies

## Cases

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- Evidence: [docs/transformers/llm.md · use_mmap / kvcache_mmap / chunk](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md)
- Use in training: On low-memory boards, open large policies/replay via mmap to avoid OOM
- Pitfalls: Disk IO causes latency spikes; disable when memory is ample

```
use_mmap: 内存不足时将权重写入磁盘, 手机上建议设成true
chunk: 限制每次最大处理的token数, 高于此值将分块运行
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [src/llama-mmap.cpp · llama_mmap::impl](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/src/llama-mmap.cpp)
- Use in training: Multiple processes evaluating a large checkpoint share the same page cache
- Pitfalls: Page faults concentrate on the first inference (mlock optional)

