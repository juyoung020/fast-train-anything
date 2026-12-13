# Tabulate the 16 ±b combination sums of 4 activations (g=4), computing only half by symmetry (`lut-based-lowbit-gemv`)

- Category: `simd-intrinsics`
- Bottleneck: `compute-bound`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 3

Also known as: Build a table of the 16 +/-b combination sums of 4 activations (g=4) (compute only half by symmetry, lut[g] = -lut[15-g]) and accumulate with weight-nibble-indexed vqtbl1q_u8 lookups - no dequantization or multiplication / Compute dot products of the input group x all codebook entries into a table (LUT) first, and the output just looks up the table by code and adds (CPU) / TL1/TL2 - build all possible partial sums of 2-3 activation groups as an INT8 table (lut_ctor), look up with the weight nibble as index via vqtbl1q_s8 / pshufb, and accumulate without multiplication

## Cases

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- Evidence: [inference_lib/src/aqlm/inference_kernels/numba_kernel.py · numba_gemm_lut](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/numba_kernel.py)
- Use in training: When running low-bit policies on CPU rollout workers, replace multiplies with table lookups + adds
- Pitfalls: Table computation pays off only when the codebook is small (2^8), and more so for larger output dimensions

```
@numba.njit(parallel=True)
def numba_gemv_lut_(x, codebooks, codes_alt, scales):
    lut = x.reshape(-1, in_group_size) @ codebooks.reshape(-1, in_group_size).T
    for j in numba.prange(num_input_groups):
        ... output_vec[i] += lut[j, c, codes_alt[j, i, c]]
```

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- Evidence: [preset_kernels/bitnet_b1_58-3B/bitnet-lut-kernels-tl1.h · lut_ctor / tbl_impl_3200_8640](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/preset_kernels/bitnet_b1_58-3B/bitnet-lut-kernels-tl1.h)
- Use in training: For very-low-bit weights x small activation groups, replace multiplication with a register table lookup (16-byte vqtbl)
- Pitfalls: Table values are INT8-quantized with the activation per-tensor scale (127/max) - the table itself is an approximation
- Pitfalls: Kernels with BM and BK constants baked in must be code-generated per model shape (M,K) (utils/codegen_tl1.py)

```
uint8x16_t vec_a0_top = vshrq_n_u8(vec_a_0, 4);
uint8x16_t vec_a0_bot = vandq_u8(vec_a_0, vec_mask);
int8x16_t  vec_v_0_left_tmp0 = vqtbl1q_s8(vec_lut[8 * k + 0], vec_a0_top);
int8x16x2_t vec_v_left_0 = vzipq_s8(vec_v_0_left_tmp1, vec_v_0_left_tmp0);
vec_c[0] += vec_v_left_0.val[0];
```

### [microsoft/T-MAC](../../analyses/microsoft__T-MAC.md)

- Evidence: [python/t_mac/intrins/lut_ctor.cc · lut_ctor_g4_int8_impl](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/lut_ctor.cc), [python/t_mac/intrins/tbl.cc · tbl (vqtbl1q_u8)](https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/tbl.cc)
- Effect: claim: 4-5x over llama.cpp (3B BitNet token generation); source: README.md; conditions: Surface Laptop 7, 1-4 cores
- Use in training: Multiplication-free table-lookup GEMV for running 1-2 bit quantized policies on edge CPUs
- Pitfalls: The table is quantized to int8 (scale and bias separate) - table quantization error
- Pitfalls: More bits add per-bit-plane lookups and shift-sums, reducing the gain (better at 1-2 bits than at 4)

```
vec_lut[g] = vec_bs.val[0];
... vec_lut[g] = vec_lut[g] + vec_bs.val[1];  (or -)
vec_lut[g] = -vec_lut[15 - g];              // symmetric half
uint8x16_t vec_v_bot_low = vqtbl1q_u8(vec_lut[k].val[0], vec_a_bot);
uint8x16_t vec_v_bot_high = vqtbl1q_u8(vec_lut[k].val[1], vec_a_bot);
```

