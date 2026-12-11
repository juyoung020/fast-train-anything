# MoE 토큰을 전문가별로 히스토그램·워프 스캔으로 정렬하고 블록 크기로 패딩(단일 CTA, 랭크는 레지스터 보관) (`moe-token-align-sort`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu · moe_align_single_cta_kernel](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/moe/moe_align_kernel.cu)
- 학습에 쓰는 법: MoE 정책·가치망 학습·추론에서 전문가별 grouped GEMM 앞 단계를 커널 하나로 끝낸다
- 함정: 토큰 수가 블록 스레드 수보다 크면 다중 CTA 경로로 가야 한다

```
// One lane per assignment and one per bucket (including -1). Keep each
// assignment's histogram rank in a register until its bucket offset is known.
rank = atomicAdd(&buckets[bucket], 1);
...
const int inclusive = device::warp::inclusive_sum(blocks, lane, mask);
```

