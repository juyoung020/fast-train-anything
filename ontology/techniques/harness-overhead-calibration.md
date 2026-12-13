# Run an empty command 50 times to measure shell spawn time and subtract it from all measurements (`harness-overhead-calibration`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

## Cases

### [sharkdp/hyperfine](../../analyses/sharkdp__hyperfine.md)

- Evidence: [src/benchmark/executor.rs · ShellExecutor::calibrate, shell_spawning_time](https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/executor.rs)
- Use in training: In script-level comparisons of training, measure Python startup and import time separately and subtract, or switch to in-process measurement
- Pitfalls: Commands shorter than 5ms have large calibration error so it warns (FastExecutionTime) - in this case use -N (no shell)

```
const COUNT: u64 = 50;
for _ in 0..COUNT { let measurement = self.run_command_and_measure(&Command::new(None, ""), ...); }
self.shell_spawning_time = Some(Measurement { time_wall_clock: measurements.time_wall_clock_mean(), ... })
```

