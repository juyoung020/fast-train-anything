# Before speed comparison assert compiled and GPU versions match the plain version in outputs and gradients (`parity-assert-before-bench`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 2

Also known as: Assert before benchmarking that the new and reference implementations give the same results / Before speed comparison, assert compiled and GPU versions match the plain version in outputs and gradients

## Cases

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- Evidence: [archive/ultrastick/cluster/bench_compile.sbatch · === 1. compiled step = plain step](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_compile.sbatch), [archive/ultrastick/cluster/bench_device.sbatch · === 1. GPU = CPU](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_device.sbatch)
- Use in training: Before torch.compile, GPU migration or kernel swaps, check outputs and gradients on identical inputs and only measure speed if they pass.
- Pitfalls: GPU allows up to 1e-2 relative due to convolution TF32 rounding

```
dy = (out["plain"][0] - out["compiled"][0]).abs().max().item()
dg = (out["plain"][1] - out["compiled"][1]).abs().max().item()
assert dy < 1e-4 and dg < 1e-3, "compiled step differs from the plain step"
```

### [toeverything/AFFiNE](../../analyses/toeverything__AFFiNE.md)

- Evidence: [packages/backend/native/benchmark/index.js · assert.strictEqual(encoding_for_model('gpt-4o')...count(FIXTURE))](https://github.com/toeverything/AFFiNE/blob/6de1c7336e00f563cd35607ba5f213035ed6bda2/packages/backend/native/benchmark/index.js)
- Use in training: When benchmarking ported reward and observation kernels, first assert result agreement with the original on the same input and then time them.

```
assert.strictEqual(
  encoding_for_model('gpt-4o').encode_ordinary(FIXTURE).length,
  fromModelName('gpt-4o').count(FIXTURE)
);
bench.add('tiktoken', ...).add('native', ...)
```

