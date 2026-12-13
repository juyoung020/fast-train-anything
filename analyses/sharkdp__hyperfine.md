# sharkdp/hyperfine

## Overview
A command-line benchmark (Rust). It systematically handles the noise sources of per-process measurement.

## Techniques
- `harness-overhead-calibration`: average the shell time over 50 empty commands → subtract.
- `randomized-env-offset`: `"X".repeat(rand(0..4096))` environment variable: a response to the layout bias of Mytkowicz 2009.
- `robust-outlier-warning`: modified Z > 1.4826×10, a warning for a first-run outlier.
- `setup-warmup-outside-timer`: --prepare/--conclude are outside the measurement but included in the iteration-count calculation (`min_benchmarking_time / (measurement+overhead+preparation+cleanup)`).

## Use in training
When comparing whole training scripts, `hyperfine -w 1 --prepare 'drop caches' 'python train.py --steps 200'`. For differences under 1 second, measure inside the process.

## Sources
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/executor.rs
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/util/randomized_environment_offset.rs
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/outlier_detection.rs
- https://github.com/sharkdp/hyperfine/blob/c5161524980522320c7d3425e714cc0965a869a5/src/benchmark/mod.rs
