# Multiple implementations of one layer (6-nested loop, im2col+GEMM nn/nt/tn/tt (`conv-algorithm-variants`)

- Category: `algo-selection`
- Bottleneck: `cache-miss`, `compute-bound`
- Repositories: 1

Also known as: Keep several implementations per layer (6-fold loop, im2col+GEMM nn/nt/tn/tt, direct channel blocking, indirect GEMM, Winograd F(2,2,3,3)) and select via versions

## Cases

### [onera/acetone](../../analyses/onera__acetone.md)

- Evidence: [src/acetone_nnet/generator/layers/convolution/README.md · From the slowest to the fastest](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/generator/layers/convolution/README.md), [src/acetone_nnet/templates/layers/Conv/template_Conv3x3_winograd.c.tpl · 3x3 Winograd F(2,2, 3,3) - Format HWC, Bloc K](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/templates/layers/Conv/template_Conv3x3_winograd.c.tpl)
- Use in training: Apply a structure that keeps several inference-kernel candidates behind the same interface and picks one on the target HW to policy-inference deployment
- Pitfalls: The optimal block size depends on cache size, so it must be re-measured on the target HW (stated in the docs)

```
## Direct Convolution with channel blocks
On AVX512, best output channel is 64, input channel does not improve (thks to big cache).
Shall be evaluated on target HW with smaller caches.
```

