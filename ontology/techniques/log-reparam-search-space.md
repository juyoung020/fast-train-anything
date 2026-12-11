# γ·GAE λ 는 1-γ 를 로그 균등으로, n_steps·batch_size 는 2의 거듭제곱 지수로 탐색 (`log-reparam-search-space`)

- 분류: `hyperparameter-optimization`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- 근거: [rl_zoo3/hyperparams_opt.py · sample_ppo_params / convert_onpolicy_params](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/hyperparams_opt.py)
- 학습에 쓰는 법: 1 근처에서 민감한 할인율·λ 는 1-x 로그 척도로, 배치 크기는 지수로 탐색해 TPE 효율을 높인다.

```
one_minus_gamma = trial.suggest_float("one_minus_gamma", 0.0001, 0.03, log=True)
n_steps_pow = trial.suggest_int("n_steps_pow", 5, 12)
hyperparams["gamma"] = 1 - sampled_params["one_minus_gamma"]
```

