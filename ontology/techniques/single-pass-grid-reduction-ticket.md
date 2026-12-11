# 블록마다 부분합 기록 → __threadfence → atomicInc 티켓으로 마지막 블록만 최종 합산 — 두 번째 커널 실행·호스트 동기 제거 (`single-pass-grid-reduction-ticket`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- 근거: [cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh · reduceSinglePass](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh)
- 학습에 쓰는 법: 그래드 노름·손실 합산을 한 커널로 끝내 실행 수와 동기 감소
- 함정: __threadfence 없으면 마지막 블록이 다른 블록 부분합을 못 볼 수 있음
- 함정: 카운터를 마지막 블록이 0 으로 되돌려야 다음 실행 정상

```
__threadfence();
unsigned int ticket = atomicInc(&retirementCount, gridDim.x);
amLast = (ticket == gridDim.x - 1);
...
if (amLast) { /* 모든 부분합 축소 */ retirementCount = 0; }
```

