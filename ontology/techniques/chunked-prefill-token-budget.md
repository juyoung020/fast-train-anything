# 스텝마다 토큰 예산을 정하고 긴 프리필을 잘라 디코드와 한 배치에 섞음 (`chunked-prefill-token-budget`)

- 분류: `scheduling-batching`
- 병목: `load-imbalance`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [vllm/v1/core/sched/scheduler.py · Scheduler.schedule (token_budget, long_prefill_token_threshold)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/sched/scheduler.py)
- 학습에 쓰는 법: 긴 문맥 프롬프트가 들어와도 다른 샘플의 디코드가 멈추지 않게 스텝당 토큰 수를 고정한다
- 함정: 예산이 너무 작으면 프리필이 여러 스텝으로 쪼개져 첫 토큰 지연이 늘어난다

```
token_budget = self.max_num_scheduled_tokens
...
if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold
```

