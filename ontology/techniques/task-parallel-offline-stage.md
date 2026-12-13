# Task-parallel reduction and interpolation offline stages with PyCOMPSs @task (`task-parallel-offline-stage`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Parallelize the offline reduction and interpolation stages as tasks with PyCOMPSs @task

## Cases

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- Evidence: [ezyrb/parallel/pod.py · @task(target_direction=INOUT) fit](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/pod.py), [ezyrb/parallel/reducedordermodel.py · compss_wait_on](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/parallel/reducedordermodel.py)
- Use in training: Split offline stages with many independent jobs, such as surrogate cross-validation (k-fold), into a cluster task graph.
- Pitfalls: Without pycompss the task decorator is replaced with a no-op

