# sail-sg/envpool — C++ 스레드풀 배치 환경 풀

## 개요
gym 스타일 환경을 C++로 다시 구현하고, 하나의 프로세스 안에서 스레드풀로 수천 개를 돌리는 환경 실행 엔진. 파이프라인은
"배치 행동 → 락프리 행동 큐 → 워커 스레드 → 상태 버퍼 큐(사전 할당 배치 배열)". 파이썬과는 pybind11, JAX와는 XLA 커스텀 콜로 연결된다.

## 속도 주장
| 출처 | 장비 | 값 | 비고 |
|---|---|---|---|
| README | DGX-A100 256코어 | Atari 1,069,922 FPS (numa+async) | gym.vector_env 의 14.9배 |
| README | DGX-A100 256코어 | MuJoCo 약 3M steps/s | 19.6배 |
| README | 노트북 12코어 | Atari async 49,439 FPS | 3.1배 |
| README 표 | 256코어 | sync 427,851 → async 891,286 FPS | 비동기 부분 배치의 효과 |

## 기법
### 1. 비동기 부분 배치 (async-partial-batch-recv)
- 병목: 에피소드·스텝 시간이 env마다 달라 가장 느린 env(straggler)를 기다림.
- 구현: `num_envs > batch_size` 이면 `is_sync_=false`. 상태 버퍼 큐가 `alloc_count_.fetch_add(1)/batch_`로 "먼저 끝난 순서대로" 슬롯을 배정해, batch_size 개가 차면 바로 반환([async_envpool.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h), [state_buffer_queue.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h)).
- 효과: 256코어에서 sync 대비 약 2.1배(README 표).
- 함정: 반환 env_id가 섞이므로 롤아웃 버퍼를 env_id로 인덱싱해야 한다.
- 학습에 쓰는 법: num_envs = 2×batch, 정책 추론과 환경 스텝을 겹친다(더블 버퍼링).

### 2. 락프리 큐 (lockfree-action-state-queues)
```cpp
uint64_t pos = alloc_ptr_.fetch_add(action.size());
for (i...) queue_[(pos + i) % queue_size_] = action[i];
sem_.signal(action.size());
```
상태 버퍼는 64비트 원자 변수 하나에 (player 오프셋<<32 | 공유 오프셋)을 담아 `fetch_add(num_players<<32|1)` 한 번으로 두 오프셋을 동시 예약한다([state_buffer.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h)). 마지막 Done 이 세마포어를 올려 Wait 를 깨운다.

### 3. 배치 슬롯 직접 쓰기 (write-into-batch-slot)
워커는 `WritableSlice`(배치 배열 한 행의 뷰)에 바로 쓰므로 stack/concat 복사가 없다. 완성된 버퍼는 통째로 넘기고, 백그라운드 스레드가 미리 만든 새 버퍼와 swap 하여 할당을 핫패스 밖으로 뺀다.

### 4. 코어 고정·NUMA (thread-affinity-numa-pinning)
`pthread_setaffinity_np`로 워커를 코어에 고정, `benchmark/numa_test.sh`는 `numactl --cpunodebind --membind`로 노드마다 프로세스. 256코어 891K → 1.07M FPS.

### 5. XLA 커스텀 콜 (xla-custom-call-env)
[xla.h](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/xla.h)의 `XlaSend/XlaRecv`가 send/recv를 XLA 연산으로 등록 → `jax.jit`된 롤아웃 루프 안에서 호출. GPU 버퍼면 `CopyDeviceToHostAsync` 사용.

### 6. 워커 내 자동 리셋 (auto-reset-in-worker)
`reset = force_reset || env->IsDone()` — done 처리 분기를 학습 코드에서 제거.

## 검증·측정
- googletest 단위 테스트(큐·버퍼), 환경별 원본 대조 테스트(`*_env_test.cc`).
- benchmark/ 스크립트로 같은 장비에서 for-loop·subprocess·Sample-Factory와 비교.

## 반면교사
- 범용 ThreadPool이 느려 전용 워커 루프로 교체(주석). 일반 스레드풀의 future/작업 객체 할당이 스텝당 비용이 된다.

## 출처
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/action_buffer_queue.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/xla.h
- https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/benchmark/numa_test.sh
