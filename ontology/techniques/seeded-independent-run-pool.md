# One core per input case via MPI (`seeded-independent-run-pool`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 2

Also known as: Run seed-fixed independent runs on a thread pool

## Cases

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- Evidence: [README.md · OC Fly can be run in parallel using MPI, running one input case per provided core.](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/README.md), [oc_fly/source/simulate_aircraft.py · simulate_aircraft](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/oc_fly/source/simulate_aircraft.py)
- Use in training: For parameter sweeps and dataset generation, case-level parallelism is the simplest and scales well.

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- Evidence: [core/src/main/java/info/openrocket/core/simulation/montecarlo/MonteCarloSimulationRunner.java · simulateAll / runTrajectory / applySampledOptions](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/montecarlo/MonteCarloSimulationRunner.java)
- Use in training: Throw evaluation rollouts into a pool as per-sample seeds and independent copies, collect in completion order and restore the original order to stay reproducible even in parallel.
- Pitfalls: Extension plugins that are not thread-safe are rejected by the isMonteCarloSafe check - with shared state, parallelism changes results

```
completionService.submit(() -> runTrajectory(source, sample));
...
Simulation simulation = source.duplicateForIndependentSimulation();
options.setRandomSeedFixed(true);
options.setRandomSeed(sample.getSimulationSeed());
results.set(result.sample().getRunNumber() - 1, result);  // collect in completion order, restore in run order
```

