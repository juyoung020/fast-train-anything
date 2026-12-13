# Linearly scale cost to [0,1] then log-transform before surrogate training (`log-scaled-cost-transform`)

- Category: `surrogate-optimization`
- Bottleneck: `ill-conditioning`
- Repositories: 1

Also known as: Train the surrogate on costs linearly scaled to [0,1] then log-transformed

## Cases

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/runhistory/encoder/log_scaled_encoder.py · RunHistoryLogScaledEncoder.transform_response_values](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/runhistory/encoder/log_scaled_encoder.py)
- Use in training: Log-scale objectives spanning orders of magnitude, like loss or training time, so the surrogate resolves good regions finely.
- Pitfalls: Lowers min_y by a percentile gap and subtracts VERY_SMALL_NUMBER to avoid log(0)

```
values = (values - min_y) / (self._max_y - min_y)
return np.log(values)
```

