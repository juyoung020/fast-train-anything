# clementdumeril/WingJEPA

## Overview
A simulation that ported PX4 `advanced_plane` fixed-wing to Python generates 20,000 TECS autopilot flights, and trains a small world model (TCN+GRU, about 11k parameters) with JEPA/prediction/physics heads for comparison (SkyJEPA reproduction). Training time itself is on the order of a few CPU hours, so the measurement habits for "how to run small-model training cheaply" are the worthwhile part.

## Speed claims
| Item | Value |
|---|---|
| A0 training | 1.7 h, 4 CPU threads |
| C-direct (RK4 in loop) | 7.7 h, 2 threads, `--compile 1` |

## Techniques
### `compile-step-not-loop`
- `wingjepa/models/physics.py` `PhysicsHead.compile_step`: only one step of RK4 stages + prior + Newton–Euler is `torch.compile(dynamic=False)`. The horizon loop is in Python → no recompilation even when the horizon grows with the curriculum.
- Reason (docstring): "a few hundred tiny tensor operations, whose fixed cost dominates the training time".

### `parity-assert-before-bench`
- `bench_compile.sbatch`: speed is measured after asserting compiled/regular outputs < 1e-4 and gradients < 1e-3. `bench_device.sbatch`: GPU=CPU relative 1e-2 (TF32).

### `thread-count-sweep-for-packing`, `device-choice-benchmark`
- For a 22k-parameter model, adding threads may help little → decide the number of CPUs used to fill a node with several runs by measurement. Convert GPU/CPU step time into total run time.

### `rollout-length-curriculum`
- T → T-max linear. Result: latent model 3 s position error 15.5 m (T=1) → 3.6 m (T=20). One-step error is almost unchanged.

### `step-checkpoint-restart`, `shard-data-generation`

## Verification and measurement
- Comparison of the C++ transcription with the simulation (`tools/compare_advanced_cpp`), pytest.
- s/step = difference between the first and last log records, with the first step (compilation) separated.

## Use in training
When doing RL/MPPI with a learned simulator: multi-step rollout loss + compile only the step + measure whether multiple CPU runs beat a GPU for small models.

## Sources
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/wingjepa/models/physics.py
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/train_a.py
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_compile.sbatch
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_device.sbatch
- https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/README.md
