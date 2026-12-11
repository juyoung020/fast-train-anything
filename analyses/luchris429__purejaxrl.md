# luchris429/purejaxrl — 학습 전체를 jit 하나로

## 개요
`make_train(config)` → `train(rng)` 순수 함수. 환경(gymnax/brax) 포함 업데이트·롤아웃·GAE·에폭·미니배치가 모두 lax.scan.

## 속도 주장
| 출처 | 내용 |
|---|---|
| README | 다수 에이전트 병렬 시 PyTorch 구현 대비 1000배 이상 |
| README | 벡터화 없이 CleanRL 대비 10배 |

## 기법
1. **jit-whole-step** — [ppo.py](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py) `jax.jit(make_train(config))`.
2. **vmap-over-seeds-hparams** — `jax.jit(jax.vmap(make_train(config)))(rngs)`: 작은 RL 모델로 노는 GPU를 seed 축으로 채움.
3. **masked-episode-stats** — [wrappers.py](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/wrappers.py) LogWrapper가 done 곱셈으로 통계 누적.
4. **device-callback-logging** — `jax.debug.callback`.

## 학습에 쓰는 법
작은 정책 + GPU 시뮬이면 하이퍼파라미터 탐색을 순차 실행하지 말고 vmap 한 번으로.

## 출처
- https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py
- https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/wrappers.py
- https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/README.md
