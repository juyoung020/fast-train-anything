# 쓰기 충돌(WCR) 병렬 맵을 타일링하고 타일마다 임시 배열에 먼저 누적해 전역 원자 연산 횟수를 줄임 (`tile-atomics-to-local-accumulator`)

- 분류: `thread-sync-reduction`
- 병목: `lock-contention`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [spcl/dace](../../analyses/spcl__dace.md)

- 근거: [dace/transformation/auto/auto_optimize.py · tile_wcrs](https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py)
- 학습에 쓰는 법: scatter-add·히스토그램·임베딩 그래디언트 누적에서 지역 누적 후 한 번만 원자 연산
- 함정: 병렬 차원이 작으면 부분 병렬 추출이 더 나쁠 수 있음

```
Tiles parallel write-conflict resolution maps in an SDFG, state,
or subgraphs thereof. Reduces the number of atomic operations by tiling
and introducing transient arrays to accumulate atomics on.
```

