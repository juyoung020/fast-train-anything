# EdanToledo/Stoix — Anakin·Sebulba 구조 JAX RL

## 개요
- Anakin: env까지 JAX → 학습 전체 pmap+scan.
- Sebulba: CPU env. 액터 스레드(액터 장치에서 추론, CPU env 스텝) ↔ 학습자 스레드(학습 장치 pmap). 궤적은 크기 1 큐로.

## 속도 주장
없음.

## 기법
1. **actor-learner-device-split** — [ff_ppo.py](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py) 액터/학습자 스레드, 장치 id 분리.
2. **bounded-queue-backpressure** — [sebulba_utils.py](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py) 액터별 `queue.Queue(maxsize=1)`: 공유 큐 락 경합 없음, 정책 지연 1로 제한.
3. **shard-to-learner-in-actor** — 액터가 `jnp.split` + `device_put_sharded`까지 끝내 학습 GPU 전처리 0.
4. **layered-profiling** — inference/D2H/env/storage/prepare/queue 구간 타이머. 주의: `np.asarray`가 비동기 결과를 기다려 추론 시간이 D2H 쪽에 잡힐 수 있다(추정).

## 출처
- https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py
- https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py
