# Measure step time on 8 CPU cores vs GPU (A40/A5000) and extrapolate full-run time to choose the device (`device-choice-benchmark`)

- Category: `diagnose`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Measure CPU 8-core vs GPU (A40/A5000) step time and convert to full-run time to choose the device

## Cases

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- Evidence: [archive/ultrastick/cluster/bench_device.sbatch · === 3. full runs](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_device.sbatch)
- Use in training: GPUs are not necessarily faster for ~11k-param models — measure step time, convert to full-run time, and choose.
- Pitfalls: The curriculum starts at 1 s, so conversion at a 5 s horizon is an upper bound

