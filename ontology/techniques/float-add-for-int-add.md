# 0≤x,y≤2^22 정수 덧셈을 비정규 float 덧셈(__uint_as_float)으로 바꿔 비교·비트 연산과 겹치는 정수 파이프 경합을 피함 (`float-add-for-int-add`)

- 분류: `simd-intrinsics`
- 병목: `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- 근거: [csrc/cuda_kernels/common_parts.cuh · unit_base_f = __uint_as_float(...); index0 = __float_as_uint(unit_base_f + __uint_as_float(i % 4 * 2))](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh), [docs/DeepSelect-deep-dive.md · Implementation](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md)
- 학습에 쓰는 법: 정수·비트 연산이 포화한 커널에서 인덱스 덧셈을 FP 파이프로 옮긴다.
- 함정: FTZ/DAZ(--use_fast_math) 면 비정규수가 0 으로 바뀌어 틀린다.

```
uint32_t index0 = __float_as_uint(unit_base_f + __uint_as_float(i % 4 * 2));
```

