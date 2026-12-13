# Decompose total time into productive training fraction (goodput) and init/data/checkpoint/interruption losses (badput); record anomalous step-time deviation (`goodput-badput-accounting`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `postprocessing-cost`
- Repositories: 1

Also known as: Decompose total time into productive training fraction (goodput) and init/data/checkpoint/interruption losses (badput); log anomalous step-time deviations

## Cases

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- Evidence: [docs/guides/monitoring_and_debugging/monitor_goodput.md · enable_goodput_recording / monitor_goodput](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/monitoring_and_debugging/monitor_goodput.md)
- Use in training: Look beyond step time at training fraction of wall clock including compile, eval and checkpointing.

