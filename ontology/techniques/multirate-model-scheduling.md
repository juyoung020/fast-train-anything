# Run each model/FCS channel only every N frames by its rate (rate, execrate) (`multirate-model-scheduling`)

- Category: `divergence`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Run each model/FCS channel only every N frames via its execution rate (rate, execrate)

## Cases

### [JSBSim-Team/jsbsim](../../analyses/JSBSim-Team__jsbsim.md)

- Evidence: [src/models/FGModel.cpp · FGModel::Run (rate, exe_ctr)](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGModel.cpp), [src/models/FGFCS.cpp · channel execrate / ChannelRate](https://github.com/JSBSim-Team/jsbsim/blob/7a99f438711842fc86231ab6e3be37e184359b73/src/models/FGFCS.cpp)
- Use in training: Run slow subsystems (engine thermodynamics, atmosphere) at lower rates — on batched GPU keep warps uniform with frame-number-based masks
- Pitfalls: in a GPU port all instances need the same phase to avoid branch divergence (a shared frame counter keeps it uniform)

```
if (rate == 1) return !enabled; // Fast exit if nothing to do
if (exe_ctr >= rate) exe_ctr = 0;
if (exe_ctr++ == 1) return !enabled;
return true;
```

