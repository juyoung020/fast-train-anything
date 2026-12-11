# Lightning-AI/lightning-thunder — trace 변환 컴파일러

커밋 `697b83fe17b1843f0136f25a266bf9ebe0b09640`.

## 기법
1. **최소 컷 재계산** (`min-cut-fusion-boundary-remat`) — `rematerialization.py::find_cut`: 생산자·소비자 융합 사이를 igraph 최소 컷으로, 행렬곱·축소·난수 출력은 강제 저장.
2. **상태 없는 Philox** (`stateless-philox-rng-recompute`) — `replace_uniform`: dropout 마스크 저장 대신 (seed, offset) 재생성.
3. **실행기 우선순위 청구** (`executor-priority-dispatch`) — `passes.py`.
4. **마지막 사용 후 해제** (`liveness-buffer-reuse`) — `del_last_used`.
5. **CUDA Graph 변환** (`cuda-graph-capture`) — 인자 설명자 키 캐시.

## 학습에 쓰는 법
RL 의 도메인 무작위화·노이즈를 카운터 기반 RNG 로 만들면 저장 없이 재현·재계산 가능.

## 출처
- https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/core/rematerialization.py
- https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/executors/passes.py
- https://github.com/Lightning-AI/lightning-thunder/blob/697b83fe17b1843f0136f25a266bf9ebe0b09640/thunder/transforms/cudagraph.py
