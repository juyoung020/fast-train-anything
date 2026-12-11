# 생성 액터와 학습 액터를 Ray 큐로 분리하고 롤아웃 슬롯 토큰으로 최대 지연 제한 (`async-rollout-off-policy`)

- 분류: `async-pipelining`
- 병목: `gpu-idle`, `straggler`, `tail-latency`
- 사용 저장소: 6개

다른 이름: async_generation_ratio 로 허용 정책 지연(스텝 수, 소수 가능)을 정하고 롤아웃·학습을 겹침 / sampling_steps_ahead(최대 정책 지연)로 샘플링과 학습을 동시에, 지연은 async/staleness_* 로 기록 / 노드별 CPU 생산자 액터가 SGLang 에 요청하고 전역 배치 수집기로 공급, 완료 프리페치 상한으로 역압 / 롤아웃 생성을 별도 프로세스·큐로 학습과 동시에 돌리고 정책 버전을 기록 / 분리 GPU 에서 생성·학습 동시 진행, max_head_offpolicyness 로 버전 지연 상한 / 생성 액터와 학습 액터를 Ray 큐로 분리하고 롤아웃 슬롯 토큰으로 최대 지연 제한

## 사례

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- 근거: [openrlhf/trainer/ppo_trainer_async.py · GenerateSamplesActor.fit / TrainingActor.fit (rollout_slots, async_queue_size)](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer_async.py)
- 학습에 쓰는 법: 생성과 학습을 동시에 돌려 생성 80% 구간 동안 학습 GPU 가 놀지 않게 한다
- 함정: 필터링으로 샘플이 0 개면 슬롯 토큰을 돌려줘야 교착 없음
- 함정: async_queue_size 가 정책 지연(오프폴리시 정도)의 상한

```
global_step = self.rollout_slots.get(block=True)
...
# Nothing enqueued => trainer will never "consume" this slot,
# so we must return the token here (prevents token leak / deadlock).
self.rollout_slots.put(global_step, block=True)
```

### [THUDM/slime](../../analyses/THUDM__slime.md)

- 근거: [docs/en/advanced/rollout-scheduling.md · From a warm local queue to distributed producers (straw, DistributedRollout)](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/advanced/rollout-scheduling.md)
- 학습에 쓰는 법: 빠른 생산자가 장벽 없이 다음 배치를 채워 학습 GPU 가 생성 꼬리를 기다리지 않게 한다
- 함정: 가중치 공개 시점엔 여전히 입장(admission)을 멈추고 진행 중 작업을 조율 — 모든 동기화가 사라지지 않음
- 함정: 중단된 그룹은 완료 데이터가 아니라 버퍼로 되돌림

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- 근거: [roll/distributed/scheduler/generate_scheduler.py · ReplayBuffer.get_batch / advance_step](https://github.com/alibaba/ROLL/blob/344f0838734a18def8f60a27e4b965b63cca9afe/roll/distributed/scheduler/generate_scheduler.py)
- 효과: claim: RLVR 최대 2.24배, agentic 2.72배; source: https://arxiv.org/abs/2510.11345; conditions: 같은 GPU 수, 동기 기준
- 학습에 쓰는 법: 롤아웃 꼬리 지연 동안 학습 GPU 를 놀리지 않는다. 지연 1스텝 이하로 제한해 정책 차이를 통제.
- 함정: 비율 0 이 동기 학습(특수 경우) — 같은 코드로 동기/비동기 비교 가능
- 함정: 가장 오래된 허용 스텝에서는 소수부 비율만큼만 가져와 지연 분포를 제한

```
min_step = self.current_step - math.ceil(self.async_generation_ratio)
elif step == min_step:
    if self.async_generation_ratio % 1 == 0: expected = expected_samples - collected_samples
    else: expected = int(expected_samples * (self.async_generation_ratio % 1))
```

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- 근거: [docs/en/algorithms/async.md · Off-Policyness Control (rollout.max_head_offpolicyness, mask_stale_tokens)](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/async.md)
- 효과: claim: 동기 설정(0)은 비동기보다 보통 2배 느림; source: docs/en/algorithms/async.md; conditions: 문서 서술
- 학습에 쓰는 법: 긴 롤아웃 동안 학습 GPU 가 놀지 않게 하되 지연을 정량 상한으로 묶는다
- 함정: 상한을 키우면 처리량은 오르나 안정성 저하, 보통 2~8
- 함정: 오래된 토큰 마스킹은 손실 대상만 제외하고 정규화 분모·보상·어드밴티지는 유지

```
rollout:
  max_head_offpolicyness: 4  # Allow up to 4 version steps behind
  mask_stale_tokens: true
```

### [huggingface/trl](../../analyses/huggingface__trl.md)

- 근거: [trl/trainer/async_grpo_trainer.py · RolloutGroup.model_version / _child_main(samples_queue)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py)
- 학습에 쓰는 법: 긴 롤아웃 꼬리 때문에 GPU 가 노는 시간을 생성·학습 겹치기로 숨긴다
- 함정: 롤아웃이 몇 버전 뒤처질 수 있어 중요도 보정 필요

### [thinking-machines-lab/tinker-cookbook](../../analyses/thinking-machines-lab__tinker-cookbook.md)

- 근거: [tinker_cookbook/rl/train.py · AsyncConfig.sampling_steps_ahead](https://github.com/thinking-machines-lab/tinker-cookbook/blob/17b46ad987955559cee37195b0ee09f90897e4a0/tinker_cookbook/rl/train.py)
- 학습에 쓰는 법: 1~수 스텝 off-policy 허용으로 처리량 확보.
- 함정: 지연된 데이터는 KL(sample vs train)을 따로 기록해 감시

