# google-deepmind/mujoco — MuJoCo(CPU) + MJX(JAX)

## 개요
범용 접촉 물리엔진. CPU 본체(float64, C)와 JAX 포트 MJX(`mjx/`), MJX-Warp shim(`mjx/mujoco/mjx/warp`). 씨앗 메모 기반 + 엔진 스레드풀·MJX 그룹화 소스 추가 확인.

## 속도 주장 (doc/mjx.rst, humanoid 1개)
| 구현 | 장비 | 조건 | steps/s |
|---|---|---|---|
| CPU | Apple M3 Max | testspeed, 2×코어 스레드 | 650K |
| CPU | AMD 3995WX 64코어 | 같음 | 1.8M |
| MJX-JAX | A100 | batch 8192 | 950K |
| MJX-JAX | TPU v5 8칩 | batch 16384 | 2.7M |
단일 장면은 MJX가 10배 느림. humanoid 수(접촉)가 늘면 MJX가 더 빨리 느려짐.

## 기법
### 1. 락 없는 스핀 스레드풀 (spin-atomic-threadpool, cacheline-aligned-work-slots) — `src/engine/engine_thread.cc`
```cpp
struct alignas(64) WorkerSlot { std::atomic<int> cursor{0}; std::atomic<int> end{0}; };
// Dispatch: 워커별 연속 구간 할당(L2 친화) → signal_ 부호 뒤집기 + notify_all
RunTasks(0);                                          // 메인도 일함
while (ndone_.load(acquire) < nthread) CpuPause();    // _mm_pause / ARM yield
// RunTasks: 내 슬롯 먼저, 그다음 (id+d)%n 링 순서로 훔치기, fetch_add(relaxed)
```
- `ndone_`, `signal_`도 각각 `alignas(64)`. 사용자용 `user_threadpool.cc`는 mutex+condvar 큐 — 엔진 내부 핫패스만 락 없음.

### 2. 섬 분해 (per-island-parallel-solve) — `engine_island.c`
유니온-파인드(`mj_dsuMerge`)·flood fill로 섬 → 섬별 풀이.

### 3. MJX 유형별 그룹 vmap (group-by-type-vmap) — `scan.py::flat/body_tree`
(관절 유형, 트리 레벨) 키로 묶고 그룹마다 `vmap(f)`. 출력이 필요 없는 그룹은 실행 생략.

### 4. MJX 충돌 함수 그룹 (collision-function-grouping) — `collision_driver.py`
geom 유형 쌍(+hfield 격자 크기 등) 키 → 함수별 배치, `max_contact_points`·`max_geom_pairs`로 정적 상한.

## 반면교사
XLA는 분기·동적 크기에 약해 접촉 많은 장면에서 손 커널(Warp)에 밀림 → MJX-Warp로 이동.

## 출처
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_island.c
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/scan.py
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/collision_driver.py
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/mjx.rst

## 추가: mjBatch API·문서 지침 (batch_11 분석)
5. **스레드당 mjData + 공유 mjModel** (`doc/programming/simulation.rst`): 동기화 불필요, 스레드=코어 수·수동 분배(mjData 가 캐시보다 큼).
6. **mjBatch 풀** (`src/batch/batch.cc::Pool`): 호출자 포함 nthread, 슬라이스별 `alignas(64)` 카운터+훔치기, 50µs 스핀 후 파킹, 필요한 워커만 깨움.
7. **상태 행 표 + 스레드당 mjData** (`include/mujoco/mjbatch.h`): 메모리∝스레드, 스레드 수 무관 비트 동일.
8. **step 이어하기**: 관측용 mjSTAGE_VEL 결과를 다음 스텝 mj_step2 가 재사용(persistent).
9. **시뮬별 오류 격리**, **mjb_expand 도메인 랜덤화**, **중심 샘플 웜스타트**.
10. **RL 설정 축소**(doc/mjx.rst): Newton 1회, contact pair, maxhullvert≤64, triton GEMM 30%, TPU sparse+Newton 2~3배, GPU dense 10~20%.
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst
