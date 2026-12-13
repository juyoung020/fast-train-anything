# uint8 pixel normalization and dtype conversion with one 256 x channel lookup table access (CPU njit / GPU ElementwiseKernel) (`lookup-table-normalize`)

- Category: `preprocessing-reduction`
- Bottleneck: `instruction-throughput`, `preprocessing-cost`
- Repositories: 1

Also known as: uint8 pixel normalization and dtype conversion via one lookup into a 256 x channels table (CPU njit / GPU ElementwiseKernel)

## Cases

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- Evidence: [ffcv/transforms/normalize.py · NormalizeImage (lookup_table, generate_code_gpu)](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/transforms/normalize.py)
- Use in training: Send pixel observations to GPU as raw uint8 and normalize on GPU via lookup table — saves 4x PCIe

```
table = (np.arange(256)[:, None] - mean[None, :]) / std[None, :]
kernel = cp.ElementwiseKernel(f'uint8 input, raw {tn} table', f'{tn} output',
                              'output = table[input * 3 + i % 3];')
```

