# Retrain the surrogate once every N proposals (`surrogate-retrain-amortization`)

- Category: `surrogate-optimization`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

## Cases

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/main/config_selector.py · ConfigSelector.__iter__ (retrain_after=8)](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/main/config_selector.py)
- Use in training: When evaluations are cheap and surrogate training becomes the bottleneck, lengthen the retraining interval to amortize proposal cost.
- Pitfalls: With many parallel workers proposals cluster on the same model, reducing diversity; compensated by interleaving random configs

```
retrain = counter == self._retrain_after
if retrain:  # break -> retrain surrogate in a new iteration
```

