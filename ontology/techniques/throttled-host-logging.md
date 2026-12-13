# Throttle history/log/checkpoint/result writes via log_every/output_every/serialise_every (`throttled-host-logging`)

- Category: `launch-sync`
- Bottleneck: `host-sync`, `postprocessing-cost`
- Repositories: 2

Also known as: GPU loss read (.item sync) only every N steps / Write history, logs, checkpoints and result files only sparsely via log_every/output_every/serialise_every - other steps do not fetch the loss to the host

## Cases

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/training/base.py · CUDAGraphCfg.log_every_n_steps / _TrainCUDAGraphManager.read_losses](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- Use in training: In PPO/supervised loops, do not .item() the loss log every step - read it every N steps to cut CPU-GPU synchronization.

```
# How often to read losses from GPU (causes a CUDA sync).
# Lower values give more frequent logging but reduce throughput.
log_every_n_steps: int = 10
```

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- Evidence: [pancax/trainer.py · Trainer.__init__ (log_every=1000, output_every=10000, serialise_every=10000) / Trainer.step](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/trainer.py), [pancax/history_writer.py · HistoryWriter.write_history (if epoch % self.log_every == 0)](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/history_writer.py)
- Use in training: Do training-loop logging and saving only every N steps and leave device arrays untouched on the other steps so asynchronous dispatch continues.
- Pitfalls: Trainer.step calls write_history every step - only a condition check so the loss array stays on the device, but a float conversion inside the condition synchronizes that step

