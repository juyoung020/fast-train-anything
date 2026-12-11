# 32비트 팩 비트마스크를 로짓에 제자리 적용 — 스레드당 128비트 묶음, 묶음이 전부 허용이면 건너뛰고 전부 금지면 -inf 묶음 하나로 써서 읽기도 생략 (`packed-bitmask-logit-mask-kernel`)

- 분류: `postprocessing-reduction`
- 병목: `launch-overhead`, `memory-bandwidth`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- 근거: [python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.cu · LogitsBitmaskKernel](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.cu)
- 학습에 쓰는 법: 이산 행동 마스킹을 bool 텐서 대신 비트 팩으로 보내 H2D 양을 32배 줄이고 GPU 에서 제자리 적용
- 함정: indices 인자로 마스크가 필요한 배치 행만 골라 처리(blockIdx.y → indices)

```
const uint32_t bitmask_val =
    (~bitmask_gmem_ptr[offset / BITS_PER_BLOCK] >> (bitmask_inner_idx * kAlignment)) & kPackedMask;
if (bitmask_val == 0) { continue; }
if (bitmask_val == kPackedMask) {
  *reinterpret_cast<PackedT*>(logits_gmem_ptr + offset) = PackedNegativeInfinity<T, PackedT>();
  continue;
}
```

