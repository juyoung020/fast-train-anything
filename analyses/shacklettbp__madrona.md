# shacklettbp/madrona — GPU 배치 시뮬레이션 ECS 엔진

## 개요
Stanford(Shacklett 등, SIGGRAPH 2023)의 연구용 게임 엔진. 환경 개발자가 ECS 시스템(C++)을 쓰면, 엔진이 그 소스를 **NVRTC로 런타임 컴파일해 지속형 메가커널 하나**로 만들고, 장치 쪽 태스크 그래프 스케줄러가 노드(시스템) 단위로 작업을 워프·블록에 분배한다. 같은 소스가 CPU 스레드풀 백엔드로도 돈다. Escape Room, Overcooked, Hide-and-Seek, MJX 배치 렌더러 등이 이 위에서 돈다.

## 속도 주장
| 출처 | 내용 |
|---|---|
| README | "millions of aggregate simulation steps per second" — 수치·조건은 논문으로 넘김(저장소 안 수치 없음) |

## 기법
### 1. 지속형 메가커널 + 장치 태스크 그래프 (persistent-megakernel-taskgraph)
- 병목: 스텝당 수십 개의 작은 시스템을 커널로 각각 띄우면 launch·동기화 비용이 지배.
- 구현: `megakernelImpl`이 `while(true)` 루프에서 `TaskGraph::getWork`로 (노드, 오프셋)을 받아 `dispatch(func_id)`(생성된 switch)로 실행. 노드 끝은 `finishWork`의 원자 카운터 감소로 판정, 다음 노드로 전역 `cur_node_idx_` 이동. 할 일이 없으면 `__nanosleep(0)` 스핀.
- 노드마다 호출 개수가 고정(fixedCount) 또는 동적(numDynamicInvocations, 앞 노드가 계산) — 살아있는 개체 수만큼만 실행.
- 함정: 모든 시스템이 한 커널 → 최대 레지스터 사용 시스템이 occupancy 결정.

### 2. 워프 대표 원자 연산 (warp-aggregated-work-claim)
```cpp
if (lane_idx == 0)
    base_offset = cur_node->curOffset.fetch_add_relaxed(32 / num_threads_per_invocation);
base_offset = __shfl_sync(mwGPU::allActive, base_offset, 0);
```
호출당 스레드 수 ≤ 32 이면 워프 하나가 원자 연산 1번으로 32/k개 호출을 받음. 32 초과면 블록 단위(thread 0이 받아 shared memory로 공유).

### 3. 레지스터 상한을 occupancy 목표에서 계산 (regcap-from-target-occupancy)
```cpp
uint32_t max_registers = 65536 / cfg.numThreads / cfg.numBlocksPerSM;
max_registers -= max_registers % 8;   // 레지스터 할당 단위 8
```
+ `__launch_bounds__(numThreads, numBlocksPerSM)`. 기본 256 스레드(`megakernel_consts.hpp`). 여러 (threads, blocks/SM) 조합을 미리 컴파일해 두고 JSON(`MADRONA_MWGPU_EXEC_CONFIG_FILE`)으로 **노드별로 다른 메가커널**을 고른다 → 무거운 노드는 낮은 occupancy, 가벼운 노드는 높은 occupancy. SM 수도 `-DMADRONA_MWGPU_NUM_SMS` 컴파일 상수.

### 4. NVRTC + 캐시 + LTO
- `MADRONA_MWGPU_KERNEL_CACHE` 경로에 init 문자열 + CUBIN 저장, 다음 실행은 컴파일 건너뜀.
- `-dlto` → nvJitLink `-lto`로 전 번역 단위 장치 코드 인라인. 최적화 옵션 `-dopt=on --extra-device-vectorization`. BVH 레이캐스트 모듈은 `-maxrregcount=96` 고정.

### 5. 메모리
- 아키타입 테이블 = 컴포넌트별 열(SoA). 텐서로 직접 export.
- 큰 가상주소 예약 후 `mapMemory`로 물리 페이지만 추가(virtual-memory-reserve-grow) → realloc·복사 없음, 포인터 안정.
- 청크 할당기는 lock-free 스택 + 스레드 로컬 1칸 캐시(`ChunkAllocator::allocChunk`).
- CUB OneSweep 기수 정렬(8비트 4패스)을 메가커널 안에서 쓰도록 개조해 행을 world 순으로 정렬(sort-by-world-for-locality).

### 6. CUDA graph
메가커널 런치 노드들을 `cuGraphAddKernelNode`로 만든 뒤 instantiate, 스텝마다 재생.

## 학습에 쓰는 법
- 작은 단계가 많은 환경 스텝은 "launch 여러 번"보다 "지속형 커널 + 장치 큐"가 이득. 단, 레지스터 예산을 occupancy 목표로부터 역산해 지정.
- 동적 개체 수 작업은 워프 대표 원자 연산 + shfl로 분배.

## 검증·측정
- 장치 트레이싱(`MADRONA_TRACING`)으로 노드별 블록 시작/대기 이벤트 기록.
- CPU 백엔드로 같은 코드 디버그.

## 반면교사
- 메가커널 단일 설정은 무거운 시스템이 전체를 끌어내림 → 노드별 설정 선택으로 보완.

## 출처
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/megakernel_impl.inl
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/taskgraph.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/sort_archetype.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/state.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/include/madrona/memory.inl
