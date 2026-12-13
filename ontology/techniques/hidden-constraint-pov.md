# Predict failed evaluations (hidden constraints) with a classifier and constrain acquisition by validity probability (`hidden-constraint-pov`)

- Category: `surrogate-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Predict failed evals (hidden constraints) with a classifier and constrain acquisition by probability of viability

## Cases

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- Evidence: [sb_arch_opt/algo/arch_sbo/hc_strategy.py · PredictionHCStrategy / RandomForestClassifier / get_hc_strategy(kpls_n_dim=10, min_pov=.25)](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/hc_strategy.py)
- Use in training: Pre-filter training configs (HPO) that end in divergence/NaN with a classifier to save GPU time.
- Pitfalls: Classifier cannot train with a single class — handled separately in code
- Pitfalls: Alternatives RejectionHCStrategy (drop failed points) and GlobalWorstReplacement (substitute worst value) lose information / distort the surrogate

```
pov = self.predictor.evaluate_probability_of_validity(x)
pov = np.clip(pov, 0, 1)
return self.min_pov-pov            # inequality constraint of the acquisition problem
...
return 1-((1-f_infill).T*pov).T     # or weight the objective by PoV
```

