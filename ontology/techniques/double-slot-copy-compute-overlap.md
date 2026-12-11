# 스테이징 복사는 별도 스트림, 슬롯 두 쪽을 번갈아 써서 스텝 w 복사는 w-2 계산과만 충돌 — 짝·홀 이벤트로 순서 보장 (`double-slot-copy-compute-overlap`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `host-sync`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- 근거: [csrc/cuda/blend_kernels.cu · execute_cb_retrieve_plan (copy_done[2], compute_done[2])](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/blend_kernels.cu)
- 학습에 쓰는 법: 리플레이·데이터 배치 H2D 를 이중 버퍼 + 짝홀 이벤트로 이전 스텝 학습 계산과 겹친다
- 함정: 계산 커널은 호출자 스트림에 남겨 완료 이벤트 하나로 전체 계획을 덮게 한다

```
// Staging runs on a pool stream, overlapping the previous step's kernels on the caller's stream;
// the planner alternates slot halves so step w's staging only conflicts
// with step w-2 (ordered by the per-parity events below).
at::cuda::CUDAEvent copy_done[2];     // staging(w) finished, parity w%2
at::cuda::CUDAEvent compute_done[2];  // kernels(w) finished, parity w%2
```

