# microsoft/onnxruntime — 그래프 최적화·MLAS·스레드풀

커밋 `f10bb94f27576067e79483470d63ffd8eaabc1df`.

## 기법
1. **AArch64 asm SGEMM** (`register-blocked-microkernel`) — `SgemmKernelNeon.S`: `fmla v.4s, vB, vA.s[lane]` 4개/행(16열).
2. **B 패널 포장** (`data-tiling-packed-layout`) — `sgemm.cpp`: PanelB[STRIDEN×STRIDEK] 16float 정렬, 상수 가중치 사전 포장.
3. **보정된 스핀 후 블록** (`spin-then-sleep-worker-wait`) — `SpinPause` 1회 시간을 보정해 µs → 횟수. 기본 ≈1M 회. 훔치기 간격 = 스핀/100.
4. **샤드 루프 카운터** (`sharded-atomic-loop-counter`) — `threadpool.cc`:
```cpp
struct alignas(64) LoopCounterShard { std::atomic<uint64_t> _next; uint64_t _end; };
uint64_t temp_start = _shards[my_shard]._next.fetch_add(block_size); // 홈 샤드부터
```
   최대 8샤드, 홈 샤드 = 작업자 id % 샤드 수(연속 루프 지역성).
5. **병렬 구간** (`parallel-section-task-amortization`) — 태스크 한 번 만들어 여러 루프 재사용.
6. **작업 훔치기** (`work-stealing-coprime-walk`) — 서로소 보폭 무작위 순회.
7. **패턴 융합** (`pattern-match-subgraph-fusion`) — LayerNorm/GELU/Attention/MatMul+Add.
8. **할당 계획·메모리 패턴** (`liveness-buffer-reuse`).

## 학습에 쓰는 법
PyTorch 학습 프로세스 안에서 ORT 를 쓰면 스핀을 끄고 intra-op 스레드 수를 줄인다. CPU 환경 병렬화는 샤드 카운터 + 병렬 구간.

## 반면교사
여러 스레드풀이 동시에 스핀 → 코어 과다구독.

## 출처
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/common/threadpool.cc
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/aarch64/SgemmKernelNeon.S
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/sgemm.cpp
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/layer_norm_fusion.cc
- https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/framework/allocation_planner.cc
