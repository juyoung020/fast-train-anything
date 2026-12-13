# Replay past experiment data to estimate in advance whether the best trial would have been early-stopped and the savings (`early-stopping-replay-audit`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Replay past experiment data to estimate in advance 'would the best trial have been stopped early' and the savings

## Cases

### [facebook/Ax](../../analyses/facebook__Ax.md)

- Evidence: [ax/early_stopping/experiment_replay.py · estimate_hypothetical_early_stopping_savings](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/experiment_replay.py), [ax/early_stopping/simulation.py · best_trial_vulnerable](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/early_stopping/simulation.py)
- Use in training: Before enabling early-stopping rules in real HPO, check against past training logs whether they would have killed the best model (protect late-blooming policies).
- Pitfalls: Use this check to see whether late bloomers (slow start, later overtake) get cut — lower the threshold if risky

