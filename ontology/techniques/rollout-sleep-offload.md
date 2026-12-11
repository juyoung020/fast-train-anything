# 학습 엔진과 생성 엔진을 같은 GPU 에 두고 단계마다 한쪽 상태를 CPU 로 내려 교대 (`rollout-sleep-offload`)

- 분류: `memory-saving`
- 병목: `gpu-idle`, `kv-cache-memory`, `memory-capacity`
- 사용 저장소: 4개

다른 이름: 공존 모드에서 학습 시 롤아웃 엔진을 재우고 생성 시 깨움, 모델 갱신 그룹으로 학습→추론 가중치 전송 / 공존 배치에서 학습/롤아웃 엔진 교대 offload / 학습 단계 동안 생성 엔진(vLLM) 가중치·KV 캐시를 CPU 로 재우고 생성 직전 깨우기 / 학습 엔진과 생성 엔진을 같은 GPU 에 두고 단계마다 한쪽 상태를 CPU 로 내려 교대

## 사례

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- 근거: [openrlhf/trainer/ray/ppo_actor.py · PolicyModelActor.offload_states / reload_states](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_actor.py), [README.md · --train.colocate_all --vllm.enable_sleep --ds.enable_sleep](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/README.md)
- 학습에 쓰는 법: GPU 를 학습용·생성용으로 나누면 한쪽이 노는 시간이 생기므로 같은 GPU 에서 번갈아 쓴다
- 함정: 교대마다 torch.cuda.empty_cache 와 장벽이 필요 — 작은 모델에선 오프로드 왕복이 이득을 먹음

```
# initial offload
if strategy.args.ds.enable_sleep:
    offload_deepspeed_states(self.actor.model)
def reload_states(self):
    reload_deepspeed_states(self.actor.model)
```

### [alibaba/ChatLearn](../../analyses/alibaba__ChatLearn.md)

- 근거: [README.md · colocation](https://github.com/alibaba/ChatLearn/blob/b7af31a972eb6c420ef0b5c04ea920820d68f784/README.md)
- 학습에 쓰는 법: 같은 GPU 에서 정책 학습과 생성을 번갈아.

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- 근거: [roll/distributed/executor/model_update_group.py · ModelUpdateGroup.model_update](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/executor/model_update_group.py), [roll/distributed/strategy/vllm_strategy.py · vLLM offload/load](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/strategy/vllm_strategy.py)
- 학습에 쓰는 법: 같은 GPU 를 학습·생성이 번갈아 쓴다.

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [docs/source/reducing_memory_usage.md · vLLM sleep mode](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md), [trl/trainer/grpo_trainer.py · enable_sleep_mode=args.vllm_enable_sleep_mode](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py)
- 학습에 쓰는 법: 같은 GPU 에서 생성과 학습을 번갈아 할 때(코로케이트) 학습 메모리를 확보
- 함정: 깨울 때 호스트-장치 전송 지연

