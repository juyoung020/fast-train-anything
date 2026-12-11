# 공유메모리 2중 버퍼로 다음 타일 로드와 현재 타일 계산 겹치기 (`smem-double-buffering`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- 근거: [src/kernels/11_kernel_double_buffering.cuh · doubleBufferIdx](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/11_kernel_double_buffering.cuh), [src/kernels/12_kernel_double_buffering.cuh · sgemmDoubleBuffering2](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/12_kernel_double_buffering.cuh)
- 효과: claim: 11번 17278.3 GFLOP/s — 워프타일(21779.3)보다 느림; source: README.md; conditions: A6000
- 학습에 쓰는 법: 겹치기는 cp.async/TMA 기반 다단 파이프라인으로 해야 효과, 손 분할은 측정 후 판단
- 함정: cp.async 없이 스레드 분할로 겹치면 오히려 느려짐(README 표에서 10번보다 낮음) — 하드웨어 비동기 복사(cp.async/TMA)가 필요

```
bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2);  // 스레드 절반은 로드, 절반은 계산
```

