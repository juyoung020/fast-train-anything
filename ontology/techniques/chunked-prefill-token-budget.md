# 청크 프리필 요청 큐 (`chunked-prefill-token-budget`)

- 분류: `scheduling-batching`
- 병목: `load-imbalance`, `memory-capacity`, `tail-latency`
- 사용 저장소: 3개

다른 이름: 긴 프롬프트를 청크 단위로 prefill (Pallas chunked_prefill_attention) / 스텝마다 토큰 예산을 정하고 긴 프리필을 잘라 디코드와 한 배치에 섞음 / 청크 프리필 요청 큐

## 사례

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- 근거: [experimental/jax/inference/kernel/attention/tpu/chunked_prefill_attention.py · chunked prefill kernel](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/experimental/jax/inference/kernel/attention/tpu/chunked_prefill_attention.py), [jetstream/engine/chunked_prefill.py · chunked_prefill](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/engine/chunked_prefill.py)
- 학습에 쓰는 법: 긴 문맥 롤아웃에서 prefill 피크 메모리를 줄임

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- 근거: [lightllm/server/router/req_queue/chunked_prefill/impl.py · ChunkedPrefillQueue](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/req_queue/chunked_prefill/impl.py)
- 학습에 쓰는 법: 긴 프롬프트가 디코드를 막지 않게
- 함정: DP 모드는 균형을 위해 스케줄 간격을 늘려 요청을 더 모은다(주석)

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

