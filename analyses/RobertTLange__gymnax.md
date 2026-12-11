# RobertTLange/gymnax — JAX 함수형 고전 RL 환경

## 개요
gym API를 순수 함수(key, state, action, params)로. jit/vmap/pmap 가능.

## 속도 주장 (README, A100, 2000 env, 무작위 정책)
| 환경 | 초/1M 스텝 | 환산 |
|---|---|---|
| CartPole-v1 | 0.05 | 2천만 steps/s |
| Breakout-MinAtar | 0.19 | 약 526만 steps/s |
| Asterix-MinAtar | 0.92 | |

## 기법
1. **분기 없는 자동 리셋** — step에서 reset_env를 늘 계산하고 `lax.select(done, …)`([environment.py](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py)). 리셋이 비싸면 낭비이므로 brax 식 캐시 대안.
2. **params 인자 vmap** — seed 축·파라미터 축 동시 배치(메타 RL·도메인 랜덤화).
3. **scan 롤아웃 + 개체군 vmap** — [rollout.py](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/experimental/rollout.py).

## 출처
- https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py
- https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/experimental/rollout.py
- https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/README.md
