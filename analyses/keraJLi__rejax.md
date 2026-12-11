# keraJLi/rejax — vmap 가능한 JAX RL 알고리즘 라이브러리

## 개요
PPO/SAC/DQN/TD3/PQN/IQN. 알고리즘 객체가 flax struct이며 하이퍼파라미터가 pytree 리프라 vmap 대상이 된다.

## 속도 주장
README: A100에서 cleanRL 대비 가속 그림(Hopper, Breakout). 버퍼를 줄이면 캐시 효율로 추가 가속.

## 기법
1. **vmap-over-seeds-hparams** — [algorithm.py](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py): `learning_rate`, `gamma`는 `pytree_node=True`, `total_timesteps`·`eval_freq`는 정적. [evo_hyperopt.py](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/examples/evo_hyperopt.py)는 파라미터×seed 이중 vmap.
2. **jax-ring-replay-buffer** — [buffers.py](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/buffers.py) `.at[idx % size].set`.
3. **jit-whole-step** — 평가 콜백까지 학습 루프 안.

## 함정
형상을 정하는 값은 정적 → 바꾸면 재컴파일. 버퍼 크기 × vmap 개체 수 = 메모리.

## 출처
- https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py
- https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/buffers.py
- https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/examples/evo_hyperopt.py
