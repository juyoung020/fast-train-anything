# Sample power and clocks every 20ms on a thread separate from the measurement loop and attribute each iteration to clocks (no per-iteration sync) (`background-telemetry-sampler`)

- Category: `measurement`
- Bottleneck: `gpu-idle`, `measurement-error`
- Repositories: 1

Also known as: Sample power and clocks every 20ms in a thread separate from the measurement loop and attribute each iteration to a clock (without per-iteration synchronization)

## Cases

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- Evidence: [compute/accelerator/benchmarks/mamf-finder.py · benchmark_mm._sample_loop, measure_boost_burst](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py)
- Use in training: Keep GPU power and clock alongside training-throughput logs to separate slowdowns from power limits
- Pitfalls: When projecting GPU event time windows onto the host timeline, pin the last end event to the synchronization time

