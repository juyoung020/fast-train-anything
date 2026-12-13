# Run Monte Carlo unpaced (--rtf 0) in lockstep so results depend only on the seed; derive all sensors and turbulence from one seed (`unpaced-lockstep-seed-batch`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Run Monte Carlo with pacing off (--rtf 0) in lockstep so results are a function of the seed alone, with all sensors and turbulence derived from one seed

## Cases

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- Evidence: [scripts/run_navigation_batch.py · fly ("--rtf", "0", --turbulence-seed N)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/scripts/run_navigation_batch.py), [.github/workflows/step10-monte-carlo.yml · seeds_per_job matrix](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/.github/workflows/step10-monte-carlo.yml)
- Use in training: Evaluation batches use deterministic seeds with wall-clock pacing off - getting reproducibility and speed together. Resources like fixed ports and global names block parallelization, so separate them per instance.
- Pitfalls: Fixed UDP ports and shared-memory name collisions of the GPS FMU prevent parallel runs on one host -> parallelize only per job.

