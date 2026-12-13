# Save resume.pt (weights, optimizer, step position, RNG) every N minutes; resume from the same point after interruption (`step-checkpoint-restart`)

- Category: `data-pipeline`
- Bottleneck: `developer-time`, `wallclock-eval-cost`
- Repositories: 4

Also known as: Per-stage HDF5 checkpoints and restart / Save and restore sim state (blocks, events) as JSON+npz checkpoints / Save generation results as .mat and start the next run from the last population / Save resume.pt (weights, optimizer, stage position, RNG) every N minutes; resume from the same point after interruption

## Cases

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [AirOptimizer.m · MO=load('GAOutput_MO.mat'); gen_intial=unique(MO.population,'rows')](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m), [gaoutfun.m · writematrix(state.Population, ... 'CurrentPopulation_%04d')](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/gaoutfun.m)
- Use in training: Save long searches per generation to continue past the job time limit
- Pitfalls: MaxTime cap of 172000 s (about 48 hours) - operated by cutting to fit the job time limit and restarting (inferred)

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- Evidence: [scripts/train_a.py · Resume / --checkpoint-min](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/train_a.py)
- Use in training: On preemptible clusters, resume with time-based checkpoints and saved RNG state to keep results identical.
- Pitfalls: Machine-specific args (threads, device, compile, checkpoint_min) are excluded from the resume key so training can continue on another device

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/utils/storage.py · HDF5Storage.save_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/utils/storage.py), [smcpy/smc/samplers.py · SamplerBase._initialize (is_restart)](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py)
- Use in training: Save long calibration and training at stage boundaries and resume from the last stage and schedule on restart
- Pitfalls: Opens and closes the file every stage - I/O share grows if stages are short (inferred)

### [pathsim/pathsim](../../analyses/pathsim__pathsim.md)

- Evidence: [src/pathsim/simulation.py · Simulation.save_checkpoint / load_checkpoint](https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/simulation.py)
- Use in training: Save the state after a long warmup and restore it at episode reset without re-simulating.
- Pitfalls: External events are keyed by type + insertion order - changing the order mismatches the restore

