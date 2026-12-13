# For models whose weights move to GPU/NPU, map the model file read-only to avoid copy-on-write committed memory (`readonly-model-view-for-offload`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: For models whose weights move to GPU/NPU, keep the model file view read-only to avoid copy-on-write committed memory waste

## Cases

### [google-ai-edge/LiteRT](../../analyses/google-ai-edge__LiteRT.md)

- Evidence: [litert/runtime/compiled_model.cc · LiteRtCompiledModelT::InitializeModel](https://github.com/google-ai-edge/LiteRT/blob/58a20964d84436e3c7ead6a76e9434f6aee44c45/litert/runtime/compiled_model.cc)
- Use in training: Keep host copies of accelerator-resident weights as read-only mmap to reduce committed memory
- Pitfalls: CPU-only models keep COW due to read-only switch cost

```
// Windows charges a copy-on-write view of the model file in full; ... A model for NPU or GPU
// has its view made read-only: their weights are copied out (to the NPU or the GPU)
```

