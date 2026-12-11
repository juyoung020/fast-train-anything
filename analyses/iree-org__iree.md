# iree-org/iree — MLIR 종단 간 컴파일러·런타임

커밋 `d7527a5cff72bee3e268349bf6a2d6a28a01e428`.

## 기법
1. **데이터 타일링(mmt4d)** (`data-tiling-packed-layout`) — 피연산자를 타일 연속 배치로 pack, 레이아웃을 그래프 전체에 전파해 재포장 제거. 가중치는 컴파일 시간 1회.
2. **NEON 마이크로커널** (`register-blocked-microkernel`) — `mmt4d_arm_64_base.c`:
```c
float32x4_t acc[16];                       // M0(≤8) × N0(8) / 4
rhs[i] = vld1q_f32(rhs_ptr + 4 * i);       // 2개
acc[0] = vfmaq_lane_f32(acc[0], rhs[0], vget_low_f32(lhs[0]), 0);
```
   32 NEON 레지스터 중 누산 16 + rhs 2 + lhs 2. bf16/i8mm/dotprod/fp16fml 은 별도 파일.
3. **공유메모리 패딩** (`smem-row-padding`) — `GPUReduceBankConflicts.cpp`.
4. **MMA 스케줄 가지치기** (`analytic-search-space-pruning`) — 공유메모리(다중 버퍼 포함)·정렬·스레드 분배로 후보 거름.
5. **스트림 동시 실행 구간** (`async-stream-partitioning`) — 독립 구간을 펜스로만 동기화해 GPU 유휴 감소.
6. **공유 원자 회피** (`avoid-shared-atomic-on-hot-path`) — 유휴 마스크는 상태 전환 때만 갱신(펌프당 2N 원자 RMW 제거), relaxed 힌트.
7. **깨우기 나무 전파** (`wake-tree-relay`) — 깨어난 작업자가 다른 작업자를 연쇄로 깨움.
8. **토폴로지 배치** (`thread-affinity-pinning`) — 캐시 공유 그룹 단위.

## 학습에 쓰는 법
CPU 롤아웃: 가중치 1회 재배열, 공유 카운터 원자 갱신 최소화, 워커를 캐시 그룹 단위로. GPU: 독립 단계를 별도 스트림.

## 검증
ukernel 참조 대조 테스트·벤치.

## 출처
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUHeuristics.cpp
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUReduceBankConflicts.cpp
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleConcurrency.cpp
