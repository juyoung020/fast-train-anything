# 블록 스케일(absmax)을 다시 8비트로 양자화(이중 양자화) + offset (`double-quant-absmax`)

- 분류: `quantization`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/gemm_4bit_sm80.cu · gemm_4bit_sm80_m16n8k16 (absmax_8bit, absmax_code, absmax_offset)](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- 학습에 쓰는 법: 블록 64 기준 파라미터당 스케일 오버헤드를 0.5비트에서 약 0.127비트로 줄인다(추정: QLoRA 논문 수치)
- 함정: 256 개 블록마다 상위 absmax 하나 — 인덱스는 blk_idx >> 8

```
// nested_idx_b was pre-fetched above; __ldg keeps the 1KB codebook in read-only L1.
scale_f = __ldg(&absmax_code[nested_idx_b]) * __ldg(&absmax[blk_idx >> 8]) + absmax_offset_f;
```

