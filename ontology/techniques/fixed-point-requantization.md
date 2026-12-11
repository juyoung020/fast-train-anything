# int32 누산을 Q31 배율(multiplier)·시프트로 int8로 재양자화(doubling high mul + 반올림 시프트) (`fixed-point-requantization`)

- 분류: `quantization`
- 병목: `correctness-risk`, `instruction-throughput`, `memory-roundtrip`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: int32 누산 → (행 오프셋×B zero-point, 열 오프셋×A zero-point 보정) → float 스케일 → 반올림·클립 → packs/packus 로 u8, 출력 처리 단계에 융합 / int32 누산을 Q31 배율(multiplier)·시프트로 int8로 재양자화(doubling high mul + 반올림 시프트)

## 사례

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- 근거: [Include/arm_nnsupportfunctions.h · arm_nn_requantize / arm_requantize_mve](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Include/arm_nnsupportfunctions.h)
- 학습에 쓰는 법: 정수 전용 하드웨어(MCU·NPU)용 정책 내보내기 시 부동소수 배율을 Q31 정수 배율+시프트로 변환
- 함정: 반올림 방식(단일 vs 이중 반올림)이 TFL과 TFLM 참조에서 다를 수 있어 비트 동일 기준을 하나로 정해야 함

```
#if defined(CMSIS_NN_USE_SINGLE_ROUNDING)
    const int64_t total_shift = 31 - shift;
    int64_t result = (val * (int64_t)multiplier) >> (total_shift - 1);
    result = (result + 1) >> 1;
// MVE: vqdmulhq_n_s32(vqshlq_s32(val, left), multiplier) 후 vrshlq_s32
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- 근거: [src/QuantUtilsAvx2.cc · requantizeOutputProcessingAvx2](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/QuantUtilsAvx2.cc)
- 학습에 쓰는 법: GEMM 출력 후 별도 재양자화 패스 없이 저장 단계에서 처리
- 함정: float→int32 변환이 범위 밖에서 음수가 되므로 변환 전 클립(주석)

```
// _mm256_cvtps_epi32 converts them to negative. Clip at int32_float_max_val
__m256i rounded_v = _mm256_cvtps_epi32(transformed_v);
```

