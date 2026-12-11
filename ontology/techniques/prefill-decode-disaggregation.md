# 프리필과 디코드를 다른 인스턴스·다른 병렬도로 분리 (`prefill-decode-disaggregation`)

- 분류: `scheduling-batching`
- 병목: `gpu-idle`, `kv-cache-memory`, `latency-bound`, `load-imbalance`, `memory-bandwidth`, `tail-latency`
- 사용 저장소: 6개

다른 이름: prefill 슬라이스와 generate 슬라이스를 분리, KV 캐시를 전송 큐로 넘김 / prefill/decode 클러스터 분리 + GPU 서버 유휴 CPU·DRAM·SSD 로 분산 KV 캐시 풀, 예측 기반 조기 거절 / 지연 민감 서빙은 프리필(계산 한계)과 생성(메모리 한계)을 다른 서버로 분리 / 프리필 워커와 디코드 워커를 분리하고 KV 를 NIXL 로 전송 / 프리필·디코드(·인코더)를 다른 인스턴스로 나누고 KV 를 RDMA 로 넘김 / 프리필과 디코드를 다른 인스턴스·다른 병렬도로 분리

## 사례

### [AI-Hypercomputer/JetStream](../../analyses/AI-Hypercomputer__JetStream.md)

- 근거: [jetstream/core/orchestrator.py · LLMOrchestrator (_prefill_backlog, _transfer_backlogs, _generate_backlogs, interleaved_mode)](https://github.com/AI-Hypercomputer/JetStream/blob/acd4f5ad50ed2fb38e0e5bd7defd81e34a62706c/jetstream/core/orchestrator.py)
- 학습에 쓰는 법: RL 롤아웃 생성기(긴 프롬프트+짧은 생성)에서 prefill 과 decode 장치를 나눠 decode 배치를 꽉 채움

```
self._transfer_backlogs = [queue.Queue(1 if self._interleaved_mode else 4) ...]
# interleaved 는 같은 장치, disaggregated 는 슬라이스 분리
```

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- 근거: [examples/router/custom-policy-example/disagg-filter-score-pick/src/picker.rs · disagg picker](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/examples/router/custom-policy-example/disagg-filter-score-pick/src/picker.rs)
- 학습에 쓰는 법: 긴 프롬프트 RL 롤아웃에서 프리필이 디코드 배치를 막지 않게 분리

### [deepseek-ai/open-infra-index](../../analyses/deepseek-ai__open-infra-index.md)

- 근거: [202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md · prefill-decode disaggregation](https://github.com/deepseek-ai/open-infra-index/blob/56d86855fcf6e08fdfd45ce6280bd24322c93351/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- 학습에 쓰는 법: RL 롤아웃 생성 서버에서도 TTFT·TBT 를 따로 최적화.

### [jax-ml/scaling-book](../../analyses/jax-ml__scaling-book.md)

- 근거: [inference.md · for latency-sensitive, high-throughput serving, we typically have to separate prefill and generation](https://github.com/jax-ml/scaling-book/blob/173fb0851d7e654872f0327aff2e17607cf24106/inference.md)
- 학습에 쓰는 법: RLHF 롤아웃 생성 단계와 학습 단계의 자원 분리 근거

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- 근거: [docs/source/design/architecture.md · Prefill/decode (PD) disaggregation, encoder-prefill-decode (EPD) disaggregation | Transfer Engine](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/docs/source/design/architecture.md)
- 학습에 쓰는 법: RL 에서 롤아웃(디코드 위주)과 채점·참조 모델 순전파(프리필 위주)를 다른 GPU 풀로 나눈다
- 함정: KV 전송 대역폭이 모자라면 분리 이득이 사라진다 — 멀티 NIC 합산이 필요한 이유

### [ref/moonshot](../../analyses/ref__moonshot.md)

- 근거: [https://arxiv.org/abs/2407.00079 · Mooncake](https://github.com/ref/moonshot/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2407.00079)
- 효과: claim: 실제 부하에서 요청 75% 더 처리, 시뮬레이션 최대 525% 처리량; source: https://arxiv.org/abs/2407.00079; conditions: SLO 충족
- 학습에 쓰는 법: RL 롤아웃 공용 프롬프트 prefix 의 KV 재사용.

