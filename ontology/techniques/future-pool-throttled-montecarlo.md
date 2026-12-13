# Launch Monte Carlo samples as a std::async future list capped at num_threads, collecting only finished ones (`future-pool-throttled-montecarlo`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `thread-oversubscription`
- Repositories: 1

Also known as: Launch Monte Carlo samples as a std::async future list up to num_threads and collect only the finished ones

## Cases

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [systems/analysis/monte_carlo.cc · MonteCarloSimulationParallel (std::list<std::future<int>> active_operations, IsFutureReady wait_for(1ms), while size < num_threads)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/monte_carlo.cc)
- Use in training: Running episode evaluations of uneven length under a concurrency cap balances load without oversubscription.
- Pitfalls: wait_for(1ms) polling - if samples are very short, polling latency dominates
- Pitfalls: Generator seeds are drawn in order on the main thread to keep reproducibility (same result as the serial version)

