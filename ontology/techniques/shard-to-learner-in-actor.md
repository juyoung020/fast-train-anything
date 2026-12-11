# 액터 스레드가 궤적을 학습 장치 수로 split 해 device_put_sharded 까지 끝낸 뒤 넘김(학습자 전처리 0) (`shard-to-learner-in-actor`)

- 분류: `preprocessing-reduction`
- 병목: `gpu-idle`, `pcie-transfer`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- 근거: [stoix/systems/ppo/sebulba/ff_ppo.py · prepare_data (jnp.split(jnp.stack(xs), len(learner_devices), axis=1))](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py)
- 학습에 쓰는 법: 학습 장치로의 전송·배치 구성을 수집 스레드가 미리 해 학습 GPU 가 데이터 대기로 놀지 않게

```
split_data = jax.tree.map(lambda *xs: jnp.split(jnp.stack(xs), len(learner_devices), axis=1), *storage)
```

