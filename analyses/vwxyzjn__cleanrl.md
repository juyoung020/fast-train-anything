# vwxyzjn/cleanrl — 단일 파일 참조 RL 구현

## 개요
알고리즘마다 파일 하나. 고속화 관점에서 볼 파일:
- `ppo_atari_envpool_xla_jax_scan.py`: envpool XLA + `jax.lax.scan` 롤아웃·GAE·업데이트
- `ppo_atari_multigpu.py`: 기울기 평탄화 단일 all_reduce
- `ppo_continuous_action_isaacgym.py`: GPU 상주 버퍼
- `pqn.py`: LayerNorm + Q(λ), 리플레이 버퍼 없음

## 속도 주장
| 출처 | 내용 |
|---|---|
| docs/rl-algorithms/ppo.md | multigpu가 ppo_atari 대비 약 30% 빠름(샘플 효율 동일) |
| docs/rl-algorithms/ppo.md | scan 판은 학습 시간 비슷, 컴파일 시간 크게 감소 |

## 기법
1. **xla-custom-call-env** — `handle, recv, send, step_env = envs.xla()`로 env를 jax 함수화.
2. **scan-rollout-compile-time** — 롤아웃·GAE(reverse scan)·에폭·미니배치 모두 scan. 파이썬 루프 jit은 언롤로 컴파일이 길어진다.
3. **flat-grad-single-allreduce** — 기울기 cat → all_reduce 1회 → 다시 view_as.
```python
all_grads = torch.cat(all_grads_list)
dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
```
4. **gpu-resident-rollout** — IsaacGym torch 텐서를 그대로, 통계 래퍼·randperm도 장치에.
5. **layernorm-pqn-no-replay** — PQN: LayerNorm으로 타깃망·리플레이 없이 안정화.

## 검증
학습 곡선을 원 구현과 같은 하이퍼파라미터로 비교(Open RL Benchmark). SPS를 매 반복 기록.

## 출처
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax_scan.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_multigpu.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/pqn.py
- https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/docs/rl-algorithms/ppo.md
