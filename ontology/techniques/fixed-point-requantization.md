# int32 accumulate -> (row offset x B zero-point (`fixed-point-requantization`)

- Category: `quantization`
- Bottleneck: `correctness-risk`, `instruction-throughput`, `memory-roundtrip`, `postprocessing-cost`
- Repositories: 2

Also known as: Requantize int32 accumulators to int8 via Q31 multiplier and shift (doubling high mul + rounding shift) / int32 accumulation -> (row offset x B zero-point and column offset x A zero-point correction) -> float scale -> round and clip -> packs/packus to u8, fused into the output-processing stage

## Cases

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- Evidence: [Include/arm_nnsupportfunctions.h · arm_nn_requantize / arm_requantize_mve](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Include/arm_nnsupportfunctions.h)
- Use in training: When exporting policies for integer-only hardware (MCU/NPU), convert float scales to Q31 integer multiplier + shift
- Pitfalls: Rounding mode (single vs double rounding) can differ between TFL and TFLM references, so pick one bit-exact reference

```
#if defined(CMSIS_NN_USE_SINGLE_ROUNDING)
    const int64_t total_shift = 31 - shift;
    int64_t result = (val * (int64_t)multiplier) >> (total_shift - 1);
    result = (result + 1) >> 1;
// MVE: vqdmulhq_n_s32(vqshlq_s32(val, left), multiplier) then vrshlq_s32
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- Evidence: [src/QuantUtilsAvx2.cc · requantizeOutputProcessingAvx2](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/QuantUtilsAvx2.cc)
- Use in training: Handle requantization in the store stage without a separate pass after GEMM output
- Pitfalls: float->int32 conversion goes negative when out of range so clip before converting (comment)

```
// _mm256_cvtps_epi32 converts them to negative. Clip at int32_float_max_val
__m256i rounded_v = _mm256_cvtps_epi32(transformed_v);
```

