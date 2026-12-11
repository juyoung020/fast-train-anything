# mirage-project/mirage — 초최적화기 + MPK 메가커널

커밋 `12b0502caffe35a97fbb54616843bc1b644a7aff` (기본 브랜치 mpk).

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| LLM 추론 지연 1.2×~6.7× 감소 | README.md | 미기재 |

## 기법
1. **지속 메가커널** (`persistent-megakernel-taskgraph`) — `persistent_kernel.cuh`: `__launch_bounds__(WORKER_NUM_THREADS,1)`, blockIdx 로 작업자/스케줄러 분리.
2. **단조 이벤트 카운터** (`monotonic-event-counter-deps`):
```cpp
EventCounter count = atom_add_release_gpu_u64(&all_event_counters[idx], 1);
if ((count + 1) == num_triggers * iteration_num) { /* 다음 작업 큐잉 */ }
```
   리셋 없음 → 반복 간 리셋 동기화 불필요.
3. **장치 큐 폴링** (`device-work-queue-polling`) — `ld_acquire_gpu_u64` + `__nanosleep(10)`, 대량 작업은 방송 큐, 일반 이벤트는 무작위 스케줄러.
4. **융합 초최적화 탐색** (`fusion-superoptimizer-search`) — `src/search/`.

## 학습에 쓰는 법
GPU 상주 RL 루프(환경 스텝+정책 추론)를 지속 커널로 만들 때 단계 장벽을 반복 번호 기반 카운터로, 작업 분배는 작업자별 큐로.

## 반면교사
블록 수가 작업자 수 배수가 아니면 꼬리 지연.

## 출처
- https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh
- https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/README.md
- https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/src/search/search.cc
