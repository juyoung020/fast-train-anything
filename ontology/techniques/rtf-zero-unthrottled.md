# Real-time factor 0 runs at max speed with no wait between steps (`rtf-zero-unthrottled`)

- Category: `training-loop`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: With real-time factor 0, run at max speed with no waiting between steps

## Cases

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- Evidence: [src/SimulationRunner.cc · if (this->desiredRtf < 1e-9) this->updatePeriod = 0ms; period = step_size / RTF](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc)
- Use in training: Make sure real-time sync (sleep) is off during training
- Pitfalls: Default is RTF 1 (real time) — must set to 0 for training

