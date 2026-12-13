# Disable model selection (cross-validation grid) or run it only every k generations (`amortize-model-selection`)

- Category: `hyperparameter-optimization`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Turn off model selection (cross-validation grid) or run it only every k generations

## Cases

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- Evidence: [docs/PERFORMANCE.md · 3. Deep dive: Bayesian Optimization](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md), [src/pysamoo/experimental/bo.py · _infill](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/experimental/bo.py)
- Effect: claim: Per generation 2.57 s -> 0.31 s (archive 22); source: docs/PERFORMANCE.md; conditions: BO n_var=10
- Use in training: Do meta-decisions during training (re-selecting models and settings) only periodically, not every step, and refit with fixed settings in between.
- Pitfalls: One ModelSelection.do grows super-linearly from 2.8 s to >115 s as the archive goes 30->170

```
1. model_selection=False — ~6–7× faster per generation
3. Re-select only every k generations — refit the chosen config in between;
   removes ~120 of the 121 fits on most generations.
```

