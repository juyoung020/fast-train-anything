# Device-seconds sum actual allocated device time inside the measured window (including idle allocation), not peak×time; explain concurrency, idle spans, retries (`allocated-device-seconds-incl-idle`)

- Category: `measurement`
- Bottleneck: `gpu-idle`, `measurement-error`
- Repositories: 1

Also known as: Device-seconds sum actual allocated device time within the window (including idle allocation), not peak×time; explain concurrency, idle windows and retries

## Cases

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- Evidence: [METHODOLOGY.md · aggregate_device_time_seconds](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- Use in training: Counting multi-GPU training cost including idle allocations exposes GPU idle time as a number.
- Pitfalls: failed or incomplete runs cannot back throughput claims

