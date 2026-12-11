# kvcache-ai/ktransformers — GPU+CPU 이기종 MoE

## 속도 주장
| 주장 | 조건 |
|---|---|
| DeepSeek-R1-0528 FP8 총 227.85 tok/s, 출력 87.58 tok/s | 8×L20 + Xeon Gold 6454S, 동시 8 |
| MoE SFT 에서 ZeRO-Offload 대비 6–12배 | 저장소 벤치 |

## 기법
1. **AMX 타일 GEMM** (`kt-kernel/operators/amx/la/amx_kernels.hpp` GemmKernel133): TMM0-2 = A 16행×3, TMM3 = B(VNNI 순서), TMM4-6 = C. B 하나를 A 셋이 재사용 → `_tile_dpbssd` ×3. bf16·int4·fp8 변형(GemmKernel224BF/Int8 등).
2. **이기종 배치**: 핫 전문가·어텐션 GPU, 콜드 전문가 CPU(README). 가중치 대신 활성만 이동.
3. **스레드 풀** (`cpu_backend/worker_pool.cpp`): NUMA 노드별 InNumaPool, `curr_.fetch_add(block)` 작업 훔치기, 대기 스레드는 50ms 스핀 후에만 cv.wait.
4. **NUMA 고정**: numa_bind / hwloc 로 스레드·메모리 노드 고정, NumaJobDistributor.

## 학습에 쓰는 법
- VRAM 보다 큰 MoE 정책 학습·롤아웃: CPU 계산을 GPU 와 겹쳐 GPU 유휴 축소.
- 레이어마다 짧은 CPU 작업 → 스핀 후 대기 풀.

## 출처
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/la/amx_kernels.hpp
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/operators/amx/moe_base.hpp
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.cpp
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.h
- https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/README.md
