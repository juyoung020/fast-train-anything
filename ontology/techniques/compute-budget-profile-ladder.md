# Adaptive MPC load control: drop to a lighter candidate-count profile when planning exceeds budget, step back up below 45 % of budget (`compute-budget-profile-ladder`)

- Category: `convergence-control`
- Bottleneck: `tail-latency`
- Repositories: 1

Also known as: Adaptive MPC load control; drop to a lighter candidate-count profile when planning time exceeds budget, raise again when under 45 % of budget

## Cases

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [controllers/mpc/release/src/mpc/planner.py · MPCPlanner._adapt_profile](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/controllers/mpc/release/src/mpc/planner.py)
- Use in training: Online planning/search that must fit a fixed control period (e.g. 16.67 ms) auto-adjusts sample count from measured time.
- Pitfalls: asymmetric up/down thresholds (100 %, 45 %) prevent oscillation

```
budget = self.config.compute_budget_ms
if elapsed_ms > budget and self._profile_index < len(self._profiles) - 1:
    self._profile_index += 1
elif elapsed_ms < 0.45 * budget and self._profile_index > 0:
    self._profile_index -= 1
```

