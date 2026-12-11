# 파이썬 for 루프 언롤 대신 jax.lax.scan 으로 롤아웃·GAE·에폭·미니배치를 감싸 컴파일 시간 축소 (`scan-rollout-compile-time`)

- 분류: `jit-compilation`
- 병목: `developer-time`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

