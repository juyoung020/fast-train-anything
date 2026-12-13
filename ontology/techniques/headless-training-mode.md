# headless=True makes plotting, windows, input handling and render/save helpers all no-ops (`headless-training-mode`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Stop main-screen rendering with NoDisplay mode (API and sub-window video are kept) / headless=True makes figures, windows, input handling and render/save helpers all no-ops

## Cases

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- Evidence: [irsim/env/env_base.py · EnvBase.__init__(headless) — 'e.g. for batch training'](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/env/env_base.py)
- Use in training: Provide a mode that turns off visualization/logging paths entirely in training loops.

### [microsoft/AirSim](../../analyses/microsoft__AirSim.md)

- Evidence: [docs/settings.md · ViewMode NoDisplay](https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/docs/settings.md)
- Use in training: For training that needs no visual observations, turn off the main render and render only the cameras needed.

```
NoDisplay: This will freeze rendering for main screen however rendering for subwindows,
recording and APIs remain active ... may also improve FPS for recording images.
```

