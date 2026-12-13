# Non-intrusive surrogate from snapshot POD + coefficient interpolation (RBF/GPR/ANN) (`pod-interpolation-rom`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Non-intrusive surrogate by snapshot POD + coefficient interpolation (RBF/GPR/ANN)

## Cases

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- Evidence: [ezyrb/reducedordermodel.py · ReducedOrderModel.fit, predict](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reducedordermodel.py), [ezyrb/reduction/pod.py · POD](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reduction/pod.py)
- Use in training: If a sim-based environment is expensive, collect snapshots at representative parameters, build a POD+interpolation surrogate environment, and use it for pretraining and HPO.
- Pitfalls: No guarantee for extrapolation outside the parameter space (check with test_error and kfold_cv_error)

