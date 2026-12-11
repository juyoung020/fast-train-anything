# 학습률·γ 등을 pytree_node=True 필드로 두고 seed×하이퍼파라미터 이중 vmap (`vmap-over-seeds-hparams`)

- 분류: `hyperparameter-optimization`
- 병목: `gpu-idle`, `low-occupancy`, `recompilation`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 학습 함수 자체를 seed(또는 하이퍼파라미터) 축으로 vmap 해 한 GPU 에서 수백 학습 동시 실행 / 학습률·γ 등을 pytree_node=True 필드로 두고 seed×하이퍼파라미터 이중 vmap

## 사례

### [keraJLi/rejax](../../analyses/keraJLi__rejax.md)

- 근거: [src/rejax/algos/algorithm.py · Algorithm (learning_rate struct.field(pytree_node=True), total_timesteps pytree_node=False)](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py), [examples/evo_hyperopt.py · @partial(jax.vmap, in_axes=(0, None)) @partial(jax.vmap, in_axes=(None, 0))](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/examples/evo_hyperopt.py)
- 학습에 쓰는 법: 진화·랜덤 탐색 HPO 의 개체군 전체를 한 번의 jit 호출로 학습
- 함정: 형상·루프 길이를 정하는 값(total_timesteps, 버퍼 크기)은 정적이어야 하며 바꾸면 재컴파일

```
eval_freq: int = struct.field(pytree_node=False, default=4_096)
learning_rate: chex.Scalar = struct.field(pytree_node=True, default=0.0003)
gamma: chex.Scalar = struct.field(pytree_node=True, default=0.99)
```

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- 근거: [README.md · Efficiently run tons of seeds in parallel on one GPU](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/README.md), [purejaxrl/ppo.py · make_train (순수 함수 train(rng))](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py)
- 효과: claim: 다수 에이전트 병렬 시 PyTorch 대비 1000배 이상; source: README.md; conditions: GPU, 많은 seed
- 학습에 쓰는 법: 하이퍼파라미터 탐색·seed 반복을 순차 실행 대신 한 번의 vmap 학습으로
- 함정: 작은 모델·작은 env 배치일 때 GPU 가 노는 것을 seed 축으로 채우는 것 — 큰 모델에서는 이득 감소

```
rngs = jax.random.split(rng, NUM_SEEDS)
train_vjit = jax.jit(jax.vmap(make_train(config)))
```

