# halide/Halide — 알고리즘/스케줄 분리 DSL

커밋 `5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466`.

## 개요
계산 정의(Func)와 스케줄을 분리. 하강 패스가 저장 접기·슬라이딩 윈도우·루프 운반·비동기 생산자를 자동 적용, 런타임 스레드풀은 동기화 비용을 줄이도록 설계, 자동 스케줄러(Adams2019 CPU, Anderson2021 GPU)는 신경망 비용 모델 빔 탐색.

## 기법
1. **알고리즘/스케줄 분리** (`algorithm-schedule-separation`) — 같은 수식으로 타일·벡터·병렬을 바꿔 시험.
2. **저장 접기** (`storage-folding-ring-buffer`) — `StorageFolding.cpp`: 소비자 창 크기로 버퍼를 링 버퍼화. 레지스터 할당은 벡터폭 배수로 올려 레지스터 회전이 벡터 단위로. 벡터화 축은 gather/scatter 위험 때문에 기본적으로 안 접음.
3. **슬라이딩 윈도우** (`sliding-window-recompute-elimination`) — 직렬 루프에서 이미 계산한 값 재사용, 소비자 우선 순서로 워밍업 가드.
4. **루프 운반 적재** (`loop-carried-load-reuse`) — 선형 이동 적재를 레지스터로 넘김.
5. **비동기 생산자** (`async-producer-semaphore-pipeline`) — 생산자를 태스크로 분리, 세마포어 동기화.
6. **스핀 후 잠들기** (`spin-then-sleep-worker-wait`) — `thread_pool_common.h`:
```cpp
// Waking a thread costs tens of microseconds ...
constexpr int keep_awake_max_spins = 1 << 12;
for (int spin = 0; spin < 40 || (spin < keep_awake_max_spins && keep_awake_held()); spin++) {
    halide_thread_yield();  // 원자 카운터 바뀌면 즉시 복귀
```
7. **A/B 팀 깨우기** (`targeted-wakeup-no-thundering-herd`) — 작업 수만큼만 깨우고 세마포어 대기자는 별도 채널.
8. **빔 탐색 자동 스케줄러** (`learned-cost-model-beam-search`).

## 학습에 쓰는 법
CPU 환경 워커·전처리 파이프라인: 스레드 수 상한(HL_NUM_THREADS 류), 스핀 대기 상한, 필요한 수만 깨우기. 프레임 스택·n-스텝 버퍼는 링 버퍼.

## 검증
`test/correctness`(스케줄 바꿔도 같은 결과), `test/performance`.

## 반면교사
상한 없는 스핀 → 다른 풀 코어 강탈.

## 출처
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/runtime/thread_pool_common.h
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/StorageFolding.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/SlidingWindow.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/LoopCarry.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/AsyncProducers.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/AutoSchedule.cpp
