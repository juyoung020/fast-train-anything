# int32 누산을 Q31 배율(multiplier)·시프트로 int8로 재양자화(doubling high mul + 반올림 시프트) (`fixed-point-requantize`)

- 분류: `quantization`
- 병목: `correctness-risk`, `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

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

