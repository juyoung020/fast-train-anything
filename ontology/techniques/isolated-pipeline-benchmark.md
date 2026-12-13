# Measure target step time on synthetic data and time standalone_dataloader alone to decide whether data is the bottleneck (`isolated-pipeline-benchmark`)

- Category: `diagnose`
- Bottleneck: `dataloader-stall`, `measurement-error`
- Repositories: 1

Also known as: Measure target step time with synthetic data and data loading alone with standalone_dataloader to decide whether data is the bottleneck

## Cases

### [AI-Hypercomputer/maxtext](../../analyses/AI-Hypercomputer__maxtext.md)

- Evidence: [docs/guides/data_input_pipeline/data_pipeline_perf.md · How to test your pipeline](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/docs/guides/data_input_pipeline/data_pipeline_perf.md), [src/maxtext/utils/standalone_dataloader.py · main](https://github.com/AI-Hypercomputer/maxtext/blob/923a31719a34c70b41a6ccb8a941c8846cc8c856/src/maxtext/utils/standalone_dataloader.py)
- Use in training: Measure the RL environment/data side separately and check the Amdahl bound first.
- Pitfalls: If data is already faster than compute, further optimizing it does not speed up training (docs).

