# Short reductions: one block loads the whole reduction axis into registers and reduces at once without loops (multiple variants selected at runtime) (`persistent-reduction`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: For short reductions, one block loads the entire reduction axis into registers and finishes in one pass without a loop (multi-variant runtime selection)

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/config.py · triton.persistent_reductions / triton.multi_kernel](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/config.py), [torch/_inductor/codegen/multi_kernel.py · MultiKernel.benchmark_sub_kernels](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/multi_kernel.py)
- Use in training: For reductions with row lengths of hundreds to thousands such as LayerNorm, softmax and observation normalization, load one row into one block's registers
- Pitfalls: If the reduction length is large, registers spill - multi_kernel builds both persistent and looped versions and picks by measurement

```
# use alternate codegen for smaller reductions
persistent_reductions = (
    os.environ.get("TORCHINDUCTOR_PERSISTENT_REDUCTIONS", "1") == "1")
# 1/True: enable, use tuning to pick between different subkernels
# 2: enable, force using persistent reduction (for debugging)
```

