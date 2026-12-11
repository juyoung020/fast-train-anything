# 학습 단계 동안 생성 엔진(vLLM) 가중치·KV 캐시를 CPU 로 재우고 생성 직전 깨우기 (`rollout-sleep-offload`)

- 분류: `memory-saving`
- 병목: `kv-cache-memory`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · vLLM sleep mode](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md), [trl/trainer/grpo_trainer.py · enable_sleep_mode=args.vllm_enable_sleep_mode](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py)
- 학습에 쓰는 법: 같은 GPU 에서 생성과 학습을 번갈아 할 때(코로케이트) 학습 메모리를 확보
- 함정: 깨울 때 호스트-장치 전송 지연

