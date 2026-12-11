# 액터별 maxsize=1 큐(궤적·파라미터)로 생산자-소비자 동기화를 최소화하고 지연 상한 고정 (`bounded-queue-backpressure`)

- 분류: `thread-sync-reduction`
- 병목: `load-imbalance`, `lock-contention`, `memory-capacity`, `sample-efficiency`
- 사용 저장소: 2개

다른 이름: maxQueueSize 로 대기 큐를 제한하되 batchSize 보다 약간 많이 쌓아 워커가 굶지 않게 / 액터별 maxsize=1 큐(궤적·파라미터)로 생산자-소비자 동기화를 최소화하고 지연 상한 고정

## 사례

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- 근거: [stoix/utils/sebulba_utils.py · OnPolicyPipeline.__init__ (queue.Queue(maxsize=queue_maxsize)), ParameterServer._create_param_queues](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py)
- 학습에 쓰는 법: 비동기 수집에서 큐를 깊게 두지 말고 크기 1~2 로 두어 오래된 데이터·메모리 폭주 방지
- 함정: 액터마다 별도 큐라 하나의 공유 큐 락 경합이 없음; 큐 크기 1 이 정책 지연을 1 로 제한

```
for _ in range(total_num_actors):
    self.rollout_queues.append(queue.Queue(maxsize=queue_maxsize))
```

### [idaholab/raven](../../analyses/idaholab__raven.md)

- 근거: [ravenframework/JobHandler.py · JobHandler.maxQueueSize](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/JobHandler.py)
- 학습에 쓰는 법: 비동기 평가 큐는 상한을 두되 워커 수보다 조금 크게 잡아 유휴를 막는다.

