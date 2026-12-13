# Bootstrap SINDy ensemble (20) + validation MSE to drop divergent members, choose mean/median/random coefficients (`bagged-ensemble-validation`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `sample-efficiency`
- Repositories: 2

Also known as: Bagging SINDy ensemble of 20 (dynamics and reward) / Bootstrap SINDy ensemble (20) + exclude diverging members by validation-data MSE, with mean/median/random coefficient selection

## Cases

### [nzolman/SINDy-RL_3DAirfoil](../../analyses/nzolman__SINDy-RL_3DAirfoil.md)

- Evidence: [sindy/dynamics.py · EnsembleSINDyDynamicsModel](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/sindy/dynamics.py), [configs/config_naca0012_3D_Re1000_ppo.yaml · bagging: true, n_models: 20](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/configs/config_naca0012_3D_Re1000_ppo.yaml)
- Use in training: Handle surrogate-model uncertainty with an ensemble.

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- Evidence: [sindy_rl/dynamics.py · EnsembleSINDyDynamicsModel.validate_ensemble, set_median_coef_, set_rand_coef_](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dynamics.py)
- Use in training: Swap the learned surrogate dynamics for a random ensemble member every rollout to reduce model-error exploitation, and filter out diverging members in advance.

```
self.model.optimizer.coef_ = np.median(coef_list, axis=0)
```

