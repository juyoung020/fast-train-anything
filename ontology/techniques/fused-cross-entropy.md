# Compute lm_head in FP8 producing e4m3 logits; one NVRTC CUDA kernel does softcap, MTP loss, and e5m2 logit gradients in one pass (`fused-cross-entropy`)

- Category: `kernel-fusion`
- Bottleneck: `activation-memory`, `memory-bandwidth`, `memory-roundtrip`
- Repositories: 2

Also known as: Compute lm_head in FP8 writing e4m3 logits; one NVRTC CUDA kernel does softcap, MTP loss and e5m2 logit gradients in one pass / Online softmax computes max and sum in one pass and writes loss and dlogits in the same kernel, never materializing the normalized probability tensor

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/kernels/cross_entropy.py · CE_KERNEL_SOURCE](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/cross_entropy.py)
- Use in training: Large output-layer losses as single-pass kernels that keep no logits.
- Pitfalls: sigmoid cache is fp16 — bf16 rounds 1-σ to 0.
- Pitfalls: use a fixed-max LSE from the softcap bound A to skip the online max (only when softcap guarantees the bound).

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/fused_classifier.cuh · prepare_softmax_blockwide3 / fused_classifier_kernel5](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh)
- Use in training: For losses of large-vocab LMs or policies with many discrete actions, do not store (B*T*V) probabilities; compute loss+gradient in one kernel.
- Pitfalls: Logits are overwritten in place with gradients, so __syncthreads is required after the loss computation (comment: otherwise inf loss from exp(90+)).
- Pitfalls: Reverse block order (gridDim.x - blockIdx.x - 1) to consume L2 data left by the preceding matmul first.

```
thread_maxval = fmaxf(thread_maxval, v);
thread_sumval *= expf((old_maxval - thread_maxval));
thread_sumval += expf(v - thread_maxval);
...
float indicator = (element == ix) ? 1.0f : 0.0f;
packed_logits_vec[k] = (floatX)((prob - indicator) * dloss);
```

