# Measure latency with cuda.synchronize + time_ns around each iteration, excluding warmup rounds (`sync-wallclock-latency`)

- Category: `measurement`
- Bottleneck: `host-sync`, `measurement-error`
- Repositories: 1

Also known as: Measure latency with cuda.synchronize + time_ns around every iteration, excluding warmup rounds

## Cases

### [pytorch/benchmark](../../analyses/pytorch__benchmark.md)

- Evidence: [torchbenchmark/util/experiment/metrics.py · get_latencies](https://github.com/pytorch/benchmark/blob/1b11265ba1eda66ac90330649a48c569693eee07/torchbenchmark/util/experiment/metrics.py)
- Use in training: Measure latency (1 step) and throughput (several consecutive steps then 1 synchronization) separately
- Pitfalls: Synchronizing every iteration erases the async-pipeline gain, so it comes out slower than real training throughput (for the latency metric)

```
for _i in range(nwarmup): func()
torch.cuda.synchronize(); t0 = time.time_ns()
func()
torch.cuda.synchronize(); t1 = time.time_ns()
```

