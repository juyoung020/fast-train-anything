# Derive sim i's RNG seed from (study seed, index) so inputs are identical regardless of serial/parallel or worker count (`index-derived-seeding`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Derive sim i's random seed from (study seed, index) so inputs are the same regardless of serial, parallel or worker count

## Cases

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- Evidence: [rocketpy/simulation/monte_carlo.py · MonteCarlo.simulate(random_seed), _study_seed, __run_in_parallel](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py), [tests/unit/simulation/test_monte_carlo_seeding.py · seed tests](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/tests/unit/simulation/test_monte_carlo_seeding.py)
- Use in training: In parallel rollouts and domain randomization, derive env i's seed from its index so the same experiment reproduces even when the GPU/process count changes.
- Pitfalls: Per-worker seeds change results when the worker count changes - solved with index seeds

```
# No seed per worker any more: every simulation takes its own
# from its index, so the workers are interchangeable and how
# many there are does not reach the sampling.
```

