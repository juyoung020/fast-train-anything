# Read-once weights with L2 evict_first hint to keep reused data (activations, outputs) resident (`l2-evict-first-streaming-loads`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Read read-once weights with the L2 evict_first cache hint to protect room for reused data (activations, outputs)

## Cases

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/marlin_cuda_kernel.cu · cp_async4_stream](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- Use in training: In large-weight streaming + small-activation reuse setups (small-batch inference, rollouts), keep L2 for activations
- Pitfalls: needs sm80+ PTX

```
"   createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
"   cp.async.cg.shared.global.L2::cache_hint [%0], [%1], %2, p;\n"
```

