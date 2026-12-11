# 긴 시퀀스를 청크(kNThreads*kNItems) 로 나눠 블록 스캔하고 청크 끝 접두값을 smem 에 이월(prefix callback) (`chunk-carry-prefix`)

- 분류: `kernel-structure`
- 병목: `memory-capacity`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- 근거: [csrc/selective_scan/selective_scan_fwd_kernel.cuh · smem_running_prefix / SSMScanPrefixCallbackOp](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh)
- 학습에 쓰는 법: 블록 하나가 한 시퀀스를 끝까지 책임지며 청크 경계 상태만 smem 에 들고 가면 중간 상태 HBM 쓰기 0

```
constexpr int kChunkSize = kNThreads * kNItems;
for (int chunk = 0; chunk < params.n_chunks; ++chunk) {
  running_prefix = chunk > 0 && threadIdx.x % 32 == 0 ? smem_running_prefix[state_idx + r * MAX_DSTATE] : make_float2(1.f, 0.f);
```

