# Compile and measure fusion candidates, fuse only when faster (including template epilogues) (`benchmark-gated-fusion`)

- Category: `autotuning`
- Bottleneck: `correctness-risk`, `register-pressure`
- Repositories: 1

Also known as: Actually compile and measure fusion candidates and fuse only when faster (including template epilogues)

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/scheduler.py · Scheduler.speedup_by_fusion](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/scheduler.py), [torch/_inductor/config.py · benchmark_fusion / benchmark_epilogue_fusion](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py)
- Use in training: A static-shape training loop is compiled once and used long, so the long compile of max-autotune and benchmark_fusion is worth accepting
- Pitfalls: Off by default (TORCHINDUCTOR_BENCHMARK_FUSION) - compile time grows greatly
- Pitfalls: Atomic-add epilogues are not fused unless config.epilogue_fusion_with_atomic_add is set

```
If config.benchmark_fusion is False, always return True.
Otherwise, return True if fusion can brings speedup.
# A reduction in a Triton template's epilogue is kept only when the
# epilogue benchmark shows it beats the template plus a separate
# reduction kernel.
```

