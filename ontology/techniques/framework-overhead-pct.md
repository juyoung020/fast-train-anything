# 같은 env 수로 순수 물리 스텝 SPS(디시메이션 정규화)와 env.step SPS 를 각각 sync 로 감싸 재고 overhead% = 100(1 (`framework-overhead-pct`)

- 분류: `diagnose`
- 병목: `measurement-error`, `postprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

다른 이름: 같은 env 수로 순수 물리 스텝 SPS(디시메이션 정규화)와 env.step SPS 를 각각 sync 로 감싸 재고 overhead% = 100(1 - env/physics)

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [mujoco_playground/_src/benchmark.py · testspeed](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py)
- 학습에 쓰는 법: 학습 환경에서 물리 밖(관측·보상·래퍼) 비용이 몇 %인지 숫자로 드러내 최적화 우선순위 결정
- 함정: 물리 측정과 env 측정 사이에 reset·10스텝 재워밍업 — 같은 상태 분포에서 재야 공정

```
for _ in range(num_steps): sim.step(decimation)       # 물리만
wp.synchronize(); t_physics = time.perf_counter() - t0
for _ in range(num_steps): env.step(action)           # 관측·보상·리셋 포함
overhead_pct = 100.0 * (1.0 - env_sps / physics_sps)
```

