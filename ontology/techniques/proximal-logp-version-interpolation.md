# Approximate proximal-policy log-probs by version-proportional log-linear interpolation of behavior and current log-probs (saves one forward) (`proximal-logp-version-interpolation`)

- Category: `training-loop`
- Bottleneck: `compute-bound`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Approximate proximal-policy log-probs by version-proportional log-linear interpolation of behavior and current log-probs (drops one forward pass)

## Cases

### [areal-project/AReaL](../../analyses/areal-project__AReaL.md)

- Evidence: [docs/en/algorithms/prox_approx.md · prox_logp_method loglinear](https://github.com/areal-project/AReaL/blob/792554ffe7a50fbcde5c66ab843eeb46737fffd2/docs/en/algorithms/prox_approx.md)
- Effect: claim: 300 steps 207 min -> 163 min (27% faster); source: docs/en/algorithms/prox_approx.md; conditions: GSM8K
- Use in training: Skip the separate per-step proximal-policy forward pass in off-policy PPO
- Pitfalls: Since it is approximate, monitor deviation from recomputed values in metrics mode

```
alpha = (v_proximal - v_behave) / (v_theta - v_behave)
log pi_proximal ≈ log pi_behave + alpha * (log pi_theta - log pi_behave)
```

