# Evaluate iLQG line-search step candidates (log-spaced) simultaneously via parallel feedback rollouts and pick the best (`parallel-linesearch-rollouts`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/planners/ilqg/planner.cc · iLQGPlanner::NominalTrajectory / FeedbackRollouts / BestRollout](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/planner.cc)
- Use in training: Evaluate step candidates in parallel instead of sequential backtracking to cut wall-clock time.
- Pitfalls: if all fail, keep previous trajectory with feedback scale 0

```
LogScale(linesearch_steps, 1.0, settings.min_linesearch_step, num_trajectory_ - 1);
linesearch_steps[num_trajectory_ - 1] = 0.0;
this->FeedbackRollouts(horizon, pool);
int best_nominal = this->BestRollout();
```

