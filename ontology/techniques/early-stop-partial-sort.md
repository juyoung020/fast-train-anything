# Stop sorting once enough items are ranked (n_stop_if_ranked, n_fronts) (`early-stop-partial-sort`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`
- Repositories: 2

Also known as: Stop sorting once the needed number are ranked (n_stop_if_ranked, n_fronts) / partial_sort only the top ncandidates

## Cases

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/planners/sampling/planner.cc · OptimizePolicyCandidates](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc)
- Use in training: CEM/elite selection uses partial sort instead of full sort.

```
std::partial_sort(trajectory_order.begin(), trajectory_order.begin() + ncandidates, trajectory_order.end(), ...)
```

### [the-dual-space/pymoo](../../analyses/the-dual-space__pymoo.md)

- Evidence: [pymoo/util/nds/non_dominated_sorting.py · NonDominatedSorting.do](https://github.com/the-dual-space/pymoo/blob/e0c04bd5ba420111d31662e624f2f43c53f10425/pymoo/util/nds/non_dominated_sorting.py)
- Use in training: When only the top k are needed, as in survival selection, stop with a partial sort instead of a full sort.

```
if n_stop_if_ranked is not None and n_ranked >= n_stop_if_ranked:
    break
```

