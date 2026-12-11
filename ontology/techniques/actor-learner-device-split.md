# 장치를 액터용·학습자용으로 나누고 스레드로 동시 실행(Sebulba) — 수집과 업데이트를 겹쳐 GPU 유휴 제거 (`actor-learner-device-split`)

- 분류: `training-loop`
- 병목: `gpu-idle`, `host-sync`, `pcie-transfer`
- 사용 저장소: 2개

다른 이름: Sebulba: 호스트당 8 TPU 코어를 액터 코어/학습자 코어로 나누고 궤적은 장치 간 직접 전송; Anakin: 환경까지 JAX 로 vmap→fori_loop→pmap / 장치를 액터용·학습자용으로 나누고 스레드로 동시 실행(Sebulba) — 수집과 업데이트를 겹쳐 GPU 유휴 제거

## 사례

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- 근거: [stoix/systems/ppo/sebulba/ff_ppo.py · get_actor_thread / get_learner_thread (threading.Thread), config.arch.actor.device_ids, learner_devices](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py), [stoix/utils/sebulba_utils.py · OnPolicyPipeline, ParameterServer](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py)
- 학습에 쓰는 법: CPU 시뮬 + 다중 GPU 면 GPU 하나는 추론 전용, 나머지는 학습 전용으로 파이프라인
- 함정: 액터마다 정책 버전이 학습자보다 1 늦음(policy lag) — on-policy 라도 버전 기록

```
sharded_traj_storage = PPOTransition(*[jax.device_put_sharded(x, devices=learner_devices)
                                       for x in partitioned_traj_storage])
success = rollout_pipeline.send_rollout(thread_lifetime.id, payload)
```

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2104.06272 · Anakin / Sebulba](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2104.06272)
- 효과: claim: Anakin 5M steps/s on 8-core Colab TPU; Sebulba 200M Atari frames in ~1h on 8 cores, 43M frames/s on 2048 cores; source: https://arxiv.org/abs/2104.06272; conditions: TPU v3
- 학습에 쓰는 법: CPU 환경은 Sebulba, JAX 환경은 Anakin

