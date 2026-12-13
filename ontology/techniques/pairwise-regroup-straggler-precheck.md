# Before training, pair nodes and run DDP jobs; re-pair slow nodes with fast ones and flag nodes slow both times as stragglers (`pairwise-regroup-straggler-precheck`)

- Category: `diagnose`
- Bottleneck: `straggler`
- Repositories: 1

Also known as: Before training, pair nodes and run a DDP task → re-pair slow nodes with fast ones; nodes slow in both rounds are stragglers

## Cases

### [intelligent-machine-learning/dlrover](../../analyses/intelligent-machine-learning__dlrover.md)

- Evidence: [docs/design/straggler-detection.md · Straggler Detection with Automatic Group](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/design/straggler-detection.md), [docs/design/training-pre-check.md · pre-check](https://github.com/intelligent-machine-learning/dlrover/blob/dbb84019b51b9dca0f8242123b49506efc80b84b/docs/design/training-pre-check.md)
- Use in training: Find slow nodes in 2 rounds without manual bisection and remove them before training.

```
round 1: [{0,1},{2,3},{4,5}] → sort by time
round 2: [{0,5},{1,4},{2,3}] (slow+fast pairs)
t_i = min(t_i0, t_i1);  if t5 >> max(rest), 5 is a straggler
```

