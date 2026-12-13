# Search γ and GAE λ log-uniform in 1-γ; n_steps and batch_size as power-of-two exponents (`log-reparam-search-space`)

- Category: `hyperparameter-optimization`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Search γ and GAE λ log-uniformly over 1-γ, and n_steps/batch_size as powers of two

## Cases

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- Evidence: [rl_zoo3/hyperparams_opt.py · sample_ppo_params / convert_onpolicy_params](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/hyperparams_opt.py)
- Use in training: Search discount and λ, which are sensitive near 1, on a 1-x log scale and batch size by exponent to improve TPE efficiency.

```
one_minus_gamma = trial.suggest_float("one_minus_gamma", 0.0001, 0.03, log=True)
n_steps_pow = trial.suggest_int("n_steps_pow", 5, 12)
hyperparams["gamma"] = 1 - sampled_params["one_minus_gamma"]
```

