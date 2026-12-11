# num_envs 중 먼저 끝난 batch_size 개만 모아 반환(비동기 배치) (`async-partial-batch-recv`)

- 분류: `env-vectorization`
- 병목: `load-imbalance`, `straggler`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- 근거: [envpool/core/async_envpool.h · AsyncEnvPool::Recv / is_sync_ (batch_ == num_envs_)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h), [envpool/core/state_buffer_queue.h · StateBufferQueue::Allocate (pos / batch_) % queue_size_](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/state_buffer_queue.h)
- 효과: claim: Atari 256코어 async 891,286 FPS vs sync 427,851 FPS; source: README.md; conditions: DGX-A100 256 cores, historical ALE 벤치
- 학습에 쓰는 법: num_envs=2×batch_size 로 두고 정책 추론 중에도 나머지 절반이 스텝하도록 겹쳐 CPU 환경 대기 시간을 숨긴다
- 함정: 반환된 env_id 순서가 매번 달라 버퍼에 env_id 로 다시 정렬해야 함
- 함정: 에피소드 길이 차이가 큰 환경에서만 이득이 큼

```
is_sync_(batch_ == num_envs_ && ...)
std::size_t pos = alloc_count_.fetch_add(1);
std::size_t offset = (pos / batch_) % queue_size_;
return queue_[offset]->Allocate(num_players, order);
```

