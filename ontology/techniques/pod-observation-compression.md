# Project high-dim sensor observations onto a few POD (SVD) modes (2 configured) as surrogate dynamics and policy input (`pod-observation-compression`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `sample-efficiency`
- Repositories: 1

Also known as: Project high-dimensional sensor observations onto a few POD (SVD) modes (2 in the config) for the surrogate dynamics and policy input

## Cases

### [nzolman/SINDy-RL_3DAirfoil](../../analyses/nzolman__SINDy-RL_3DAirfoil.md)

- Evidence: [utils_train.py · setup_pod_preprocessing (U_pod, n_modes)](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/utils_train.py), [pod_sindy_utils.py · POD coefficients: (time_steps, n_modes)](https://github.com/nzolman/SINDy-RL_3DAirfoil/blob/6fddeab44072468b50f42614a1515b6185317efb/pod_sindy_utils.py)
- Use in training: Reduce high-dimensional observations such as flow fields and images to linear POD coefficients to make surrogate identification possible and keep the policy input small.
- Pitfalls: Too few modes lose information needed for control

