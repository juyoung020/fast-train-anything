# 생성과 가중치 브로드캐스트가 같은 엔진에서 겹치지 않도록 비동기 뮤텍스 (`generation-weight-sync-lock`)

- 분류: `thread-sync-reduction`
- 병목: `correctness-risk`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- 근거: [openrlhf/trainer/ppo_trainer_async.py · VLLMLock](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer_async.py)
- 학습에 쓰는 법: 배치 내 정책 일관성을 지키는 최소 동기화 지점만 둔다
- 함정: 락은 배치 단위 하나만 — 부분 롤아웃 모드에선 락을 쓰지 않음

```
Ensures generation and weight broadcast do not overlap on the same vLLM engines,
so every sample in a batch is generated with consistent weights.
if not self._partial_rollout:
    ray.get(self.vllm_lock.acquire.remote())
```

