# Print sim-time/wall-clock speedup, step time, and throughput as mean ± stddev over repeats (`speedup-benchmark-script`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Print sim-time/wall-clock speedup, step time and throughput as mean±std over repeats

## Cases

### [JacopoPan/aerial-autonomy-stack](../../analyses/JacopoPan__aerial-autonomy-stack.md)

- Evidence: [start_here/gym_run.py · speedup / vectorenv-speedup](https://github.com/JacopoPan/aerial-autonomy-stack/blob/94a3edd012328f9181da41c08d5c2a3c097ca7e7/start_here/gym_run.py)
- Use in training: Measure and report env throughput repeatedly in two units, speedup and steps/s.

```
all_speedups = [TIME_TO_SIMULATE_SEC / t for t in run_times]
print(f"Avg Speedup:        {avg_speedup:.2f}x ± {std_speedup:.2f}x wall-clock")
```

