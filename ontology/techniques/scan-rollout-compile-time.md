# 폐루프 다단 롤아웃을 파이썬 루프 대신 keras.ops.scan / tf.while_loop 로 (`scan-rollout-compile-time`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `python-overhead`, `recompilation`
- 사용 저장소: 2개

다른 이름: 파이썬 for 루프 언롤 대신 jax.lax.scan 으로 롤아웃·GAE·에폭·미니배치를 감싸 컴파일 시간 축소 / 폐루프 다단 롤아웃을 파이썬 루프 대신 keras.ops.scan / tf.while_loop 로

## 사례

### [tonegas/nnodely](../../analyses/tonegas__nnodely.md)

- 근거: [src/nnodely/layers/loop.py · Loop.call / _shift_window](https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/layers/loop.py)
- 학습에 쓰는 법: 학습된 동역학 모델로 다단 예측 손실을 줄 때 지평선을 펼치지 않고 scan 으로 컴파일해 그래프 크기·트레이스 시간을 지평선과 무관하게.
- 함정: tf.while_loop 는 반복 수를 텐서로 받음 — 지평선을 런타임 값으로 바꿀 수 있지만 형상 정보가 사라짐

```
The body runs through a backend loop primitive (tf.while_loop on
TensorFlow, keras.ops.scan on the others), so on TensorFlow and JAX the
... tracing and XLA compilation fast for long rollouts.
```

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- 근거: [cleanrl/ppo_atari_envpool_xla_jax_scan.py · rollout (jax.lax.scan(step_once_fn, ..., max_steps)), compute_gae (scan reverse=True), update_ppo](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax_scan.py)
- 효과: claim: 학습 시간은 비슷하고 컴파일 시간이 크게 감소; source: docs/rl-algorithms/ppo.md; conditions: cleanrl#328
- 학습에 쓰는 법: num_steps·epochs·minibatches 루프는 항상 scan 으로 써 jit 그래프 크기를 상수로
- 함정: 파이썬 루프를 jit 하면 스텝 수만큼 그래프가 언롤되어 컴파일이 길어짐

```
(agent_state, episode_stats, next_obs, next_done, key, handle), storage = jax.lax.scan(
    step_once_fn, (agent_state, episode_stats, next_obs, next_done, key, handle), (), max_steps)
_, advantages = jax.lax.scan(compute_gae_once, advantages, (dones[1:], values[1:], values[:-1], storage.rewards), reverse=True)
```

