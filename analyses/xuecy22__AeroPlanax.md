# xuecy22/AeroPlanax

- 커밋 `40fe2dd8`, Python/JAX, 라이선스 없음, 별 16. hifi F-16·미사일 다중 에이전트 RL + MAPPO.
- relevance: core — GPU 상주 학습 루프 구조. 단, 검증 부재로 물리 버그.

## 속도 주장
없음("thousands of parallel roll-outs on a single GPU" 정성).

## 기법
| id | 위치 | 요점 |
|---|---|---|
| `vmap-batching` | `envs/aeroplanax.py::step_sim_fn`, `train_heading.py` | 기체 vmap + 환경 vmap |
| `substeps-in-kernel` | `envs/aeroplanax.py` | `lax.scan(step_sim_fn, length=agent_interaction_steps)` |
| `gpu-resident-rollout` | `train_heading.py` | `jax.jit(make_train(config))` 학습 전체 |
| `async-metrics-bookkeeping` | `train_heading.py` | `io_callback`으로 텐서보드 |
| `table-interp-search` | `fighterplane/aero_data.py` | searchsorted 삼선형 |

```python
def callback(metric):
    for k, v in metric["loss"].items():
        writer.add_scalar('loss/{}'.format(k), v, env_steps)
jax.experimental.io_callback(callback, None, metric)
```
- 함정: io_callback은 순서형 — 무거운 로깅이면 장치가 기다림(추정). 표마다 searchsorted 반복.

## 검증
- 없음.

## 반면교사
- `delta_Cx_lef = _Cx_lef((alpha, beta)) - _Cx((alpha, beta, 0))` — 표 축은 (DH, beta, alpha). 정답 대조가 없으면 빠른 코드가 틀린 물리를 돌린다.
- F-16 모델 소스 중복(dynamics/F16_jax, envs/core/simulators).

## 출처
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/aeroplanax.py
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/aero_data.py
- https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/core/simulators/fighterplane/dynamics.py
