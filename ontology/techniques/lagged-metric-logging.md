# Cache current-step loss and print only the previous step's value so the host never waits on the device and overlaps next-step data loading (`lagged-metric-logging`)

- Category: `thread-sync-reduction`
- Bottleneck: `gpu-idle`, `host-sync`, `postprocessing-cost`
- Repositories: 1

Also known as: Do not print the current step loss; put it in a metrics cache and print only the previous step's value - the host never waits on the device, overlapping next-step data loading

## Cases

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- Evidence: [docs/guides/data_input_pipeline/data_pipeline_perf.md · buffer_and_write_train_metrics](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md), [src/maxtext/common/metric_logger.py · buffer_and_write_train_metrics](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/common/metric_logger.py)
- Use in training: In both JAX and PyTorch, log one step late so the device runs ahead.
- Pitfalls: print(loss) or block_until_ready() breaks async dispatch (docs).

