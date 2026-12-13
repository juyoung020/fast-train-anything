# Periodically refit SINDy dynamics and reward models on real env data, train the policy in the surrogate env (Dyna) (`dyna-sparse-surrogate-env`)

- Category: `model-reduction`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Alternate real CFD episodes and SINDy surrogate sim steps (1 real to 5 surrogate) / Periodically refit the SINDy dynamics and reward models on real-environment data and train the policy in the surrogate environment (Dyna)

## Cases

### [nzolman/SINDy-RL_3DAirfoil](../../analyses/nzolman__SINDy-RL_3DAirfoil.md)

- Evidence: [train.py · current_phase ('sindy_simulation' | 'real_environment'), sindy_phases_per_real_episode](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/train.py), [configs/config_naca0012_3D_Re1000_ppo.yaml · sindy_phases_per_real_episode: 5, num_sim_substeps_per_actuation: 640](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/configs/config_naca0012_3D_Re1000_ppo.yaml), [utils_train.py · extend_off_policy_buffer_and_retrain_sindy](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/utils_train.py)
- Use in training: Update the policy many times on the surrogate model per real sim episode and refit the surrogate with the new data.
- Pitfalls: 640 CFD substeps per control step - a real step is extremely expensive

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- Evidence: [sindy_rl/dyna.py · DynaSINDy (collect_data, fit_dynamics, fit_rew, train_algo, update_surrogate)](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/dyna.py), [sindy_rl/env.py · BaseSurrogateEnv](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/env.py), [sindy_rl/config_templates/dyna_cart.yml · dyn_fit_freq: 10, n_models: 20, bagging: True, threshold: 7.0e-3](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/config_templates/dyna_cart.yml)
- Use in training: Instead of training the policy directly in an expensive sim (CFD, etc.), do most updates on sparse-polynomial surrogate dynamics and use the real sim only for data collection and validation.
- Pitfalls: The surrogate model can diverge in finite time - ValueError if upper_bound 1e6 is exceeded, and only safe members are used via ensemble validation
- Pitfalls: Zero-order-hold integration of continuous-time models is fast but less accurate and more prone to divergence (docstring)

