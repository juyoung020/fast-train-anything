# 선형 순환을 (a,b)∘(a',b') = (a'a, a'b + b') 결합 연산의 블록 병렬 스캔으로(cub::BlockScan WARP_SCANS) (`associative-scan-linear-recurrence`)

- 분류: `algo-selection`
- 병목: `iteration-count`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- 근거: [csrc/selective_scan/selective_scan_common.h · SSMScanOp<float>](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_common.h), [csrc/selective_scan/selective_scan_fwd_kernel.cuh · selective_scan_fwd_kernel (BlockScanT ... InclusiveScan)](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- 학습에 쓰는 법: GAE·할인 리턴·선형 동역학 롤아웃 같은 시간축 순환을 순차 루프 대신 병렬 스캔으로(시간 길이 T 에 대해 깊이 log T)
- 함정: 결합 순서가 바뀌어 순차 계산과 비트 동일하지 않음 — 허용오차 비교
- 함정: a 가 매우 작거나 큰 곱이 누적되면 언더/오버플로 → exp 지수 영역에서 처리

```
__device__ float2 operator()(const float2 &ab0, const float2 &ab1) const {
    return make_float2(ab1.x * ab0.x, ab1.x * ab0.y + ab1.y);
}
thread_data[i] = make_float2(exp2f(delta_vals[r][i] * A_val[r]), B_val * delta * u);   // a = exp(ΔA), b = ΔBu
```

