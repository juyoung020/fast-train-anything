# llnl/professor — simulation-ensemble surrogate training and visualization (relevance: partial)

## Overview
Trains a PyTorch surrogate that goes from parameters [A,B,C,D] to simulation field images (2D/3D float32) (`prof-trainer`). Training uses MPI + DDP, and results are explored in real time in a Dash GUI (`prof-vis`). The training loop (`src/professor/mltrainer.py`, 1,091 lines) has many measured performance knobs.

## Speed claims
| Item | Value | Source |
|---|---|---|
| 1 MI355X, no partition (SPX) | 532 img/s | docs/mi355x_partition_modes.md |
| 1 MI355X, 8 partitions (CPX/NPS1) | 584 img/s (+9.8 %) | Same |
| SPX 4 GPUs / 8 GPUs | 2043 (3.86x) / 3797 img/s (7.17x) | Same |
| CPX 4 GPUs (32 ranks) | 1418 img/s (-31 %), 8 GPUs (64 ranks) RCCL segfault | Same |
Conditions: 512×512 fp32, `MIOPEN_FIND_MODE=2` + `PROF_DROP_LAST=1` + `--compile`.

## Techniques
1. **Removing host synchronization** (`no-host-sync`): the per-step `.item()` was removed. The l1 and l2 sums are accumulated in device tensors with `+=`, and linf with `torch.maximum`, and read only once at the end of the epoch. A comment assures "the sum is exactly the same as the per-step sum".
   ```python
   train_loss_gpu += losses["l1-sum"]
   train_l8_gpu = torch.maximum(train_l8_gpu, losses["linf"])
   ...
   train_loss = train_loss_gpu.item()   # once per epoch
   ```
   Use in training: accumulate RL returns and loss logs on the device and read them only at the logging interval.
2. **Gradient accumulation + DDP `no_sync`** (`ddp-no-sync-grad-accumulation`): no all-reduce on intermediate microbatches during accumulation. The leftover group at the end of the epoch is divided by its actual group size so the average is right.
3. **ZeroRedundancyOptimizer**: each rank holds a partition of the Adam state, reducing memory. With `PROF_PLAIN_ADAM=1` it falls back to plain Adam.
4. **bf16 autocast, fp16 forbidden**: bf16 has the same exponent range as FP32 so no grad scaler is needed. Hence passing fp16 raises `ValueError`. Pitfall: forward-mode JVP skips autocast, so that section is run explicitly in fp32.
5. **channels_last + cudnn.benchmark**: environment-variable toggles. The model, inputs and targets are all converted to the same format.
6. **DataLoader settings**: use `forkserver` if available, otherwise `spawn`. `prefetch_factor=1`. Also `torch.cuda.init()` is called after MPI init, inside main rather than at module import, because workers re-import the module.
7. **torch.profiler + record_function**: profiled in `epoch_setup`, `optimizer_step` and `other_losses` sections. Memory profiling is also optional.
8. **Sobolev loss** (`sobolev-jvp-loss`): the sensitivities (∂field/∂input) contained in the data are matched with the JVP of a single random direction. The full Jacobian is not built; one forward JVP is enough.
9. **Measured partition modes**: for small models, splitting one GPU and filling it with several ranks gives +10 %. Conversely, in multi-GPU DDP the number of ranks grows and the all-reduce cost rises.

## Verification and measurement
- `tests/unit` (scaling, LR schedule, Sobolev), `tests/mltrainer-integration` (restart, LR schedule, real training). Small checkpoints are included.
- Partition comparisons use the maximum batch that fits each partition, and compare the same number of GPUs.

## Anti-patterns
- The documentation itself warns: if the dataset is small and there are only about 4 steps per rank, scaling efficiency looks worse than reality (an illusion of strong scaling).
- `mpi.py::load_balance_inds` assigns ranks with a Python loop. Trivial, but it could be vectorized.

## Sources
- https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py
- https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/docs/mi355x_partition_modes.md
- https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mpi.py
