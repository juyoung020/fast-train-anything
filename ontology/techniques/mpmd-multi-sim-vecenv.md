# Connect M external solvers to one policy via MPMD concurrent execution (step_async/step_wait) (`mpmd-multi-sim-vecenv`)

- Category: `env-vectorization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Connect M external solvers to one policy via concurrent MPMD execution (step_async/step_wait)

## Cases

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- Evidence: [hydrogym/nekrs/multisim.py · make_envs, MultiSimVecEnv](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/nekrs/multisim.py), [hydrogym/maia/mpmd_interface.py · (MPMD interface)](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/maia/mpmd_interface.py)
- Use in training: For heavy external-sim RL, run several sims asynchronously to get M× transitions per action
- Pitfalls: Snapshot initial-condition library built only by the first sim; others read it from disk
- Pitfalls: On exceptions, TERMN must be sent to all instances to avoid MPI deadlock

```
mpirun -n 1 python train.py : -n N env NEKRS_MPMD_COLOR=1 nekrs-mpmd --setup case.par : ...
```

