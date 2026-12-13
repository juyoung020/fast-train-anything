# Off-policy (SAC/TQC): experience collection and gradient updates on two concurrent threads (`parallel-collect-train-threads`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `wallclock-eval-cost`
- Repositories: 1

Also known as: For off-policy (SAC/TQC), run experience collection and gradient updates concurrently in two threads

## Cases

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- Evidence: [rl_zoo3/callbacks.py · ParallelTrainCallback](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/callbacks.py)
- Use in training: Overlap collection and updates in off-policy training on real robots or slow sims to cut wall-clock time.
- Pitfalls: Model copy made via file save/load with train/save monkeypatched - policy lags a few rollouts (acceptable off-policy)
- Pitfalls: sleep_time caps collection fps to tune the ratio with training

```
def train(self) -> None:
    self._model_ready = False
    self.process = Thread(target=self._train_thread, daemon=True)
    self.process.start()
```

