# Concatenate KV fetched from non-prefix positions and recompute only the few tokens with large cross-attention error (CacheBlend) (`selective-recompute-kv-blend`)

- Category: `kv-cache`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- Evidence: [csrc/cuda/blend_kernels.cu · execute_cb_retrieve_plan](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/blend_kernels.cu), [README.md · Non-prefix KV reuse](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/README.md)
- Use in training: Reuse per-chunk KV for inputs where document chunk order changes, as in RAG-style evaluation
- Pitfalls: result-changing — needs a quality (accuracy) gate

