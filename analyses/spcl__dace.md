# spcl/dace — 데이터 흐름 그래프 변환 컴파일러

커밋 `d9a2480f10059924f9ae6f48a6ec6b6ff412e131`. auto_optimize.py 를 중심으로 읽음. relevance partial.

## 기법
1. **원자 연산 타일 누적** (`tile-atomics-to-local-accumulator`) — 쓰기 충돌 맵을 타일링해 지역 누적 후 원자 연산 감소(추가 관점: thread-sync-reduction).
2. **임시 배열 영구화** (`persistent-transient-allocation`) — 반복 할당 제거, 작은 배열은 스택.
3. **탐욕 맵 융합** (`horizontal-fusion-small-kernels`, 기존).

## 출처
- https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/auto/auto_optimize.py
- https://github.com/spcl/dace/blob/d9a2480f10059924f9ae6f48a6ec6b6ff412e131/dace/transformation/dataflow/map_fusion.py
