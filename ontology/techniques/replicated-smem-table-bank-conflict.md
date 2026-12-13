# Replicate a small codebook (256x8) 8 ways in shared memory, rotated per lane: no bank conflicts on random lookups, +1 padding on input tiles (`replicated-smem-table-bank-conflict`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 2

Also known as: Replicate shared-memory lookup table per lane + 257-wide padding to avoid bank conflicts / Replicate the small codebook (256x8) 8 times in shared memory in lane-rotated layout - removes bank conflicts for random-index lookups, input tile padded by +1

## Cases

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- Evidence: [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu · Code2x8MatVec](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu)
- Use in training: When looking up small tables (interpolation tables, codebooks, discrete-action embeddings) on the GPU with data-dependent indices, remove conflicts with replicated, rotated layouts
- Pitfalls: Shared-memory use becomes codebook size x 8, so not possible for large codebooks

```
for (int i = threadIdx.x; i < 2 * 256; i += blockDim.x) {
  int4 dec = codebook[i];
  #pragma unroll
  for (int j = 0; j < 8; j++)
    sh_code[8 * i + (j + lane) % 8] = dec;
}
sh_b[9 * (i / 8) + i % 8] = B[b_gl_rd + i];   // padding avoids bank conflicts
```

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- Evidence: [csrc/kernels.cu · kOptimizerStatic8bit2StateBlockwise (smem_quantiles1[LANES][257])](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu)
- Use in training: When warps read data-dependent lookup tables (codebooks, interpolation tables) concurrently, reduce conflicts with copies and odd widths

```
#define LANES 2
__shared__ float smem_quantiles1[LANES][257];
const int lane_id = threadIdx.x % LANES;
smem_quantiles1[j][threadIdx.x] = smem_quantiles1[0][threadIdx.x];
```

