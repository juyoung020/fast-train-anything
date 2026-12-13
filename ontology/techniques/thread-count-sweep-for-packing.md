# For small models sweep 1-32 threads measuring step time to pick the CPU count that packs several runs per node (`thread-count-sweep-for-packing`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `wallclock-eval-cost`
- Repositories: 1

Also known as: For small models, sweep threads 1-32 to measure step time and choose CPU count to pack multiple runs per node

## Cases

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- Evidence: [archive/ultrastick/cluster/bench_threads.sbatch · for th in 1 2 4 8 16 32](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/archive/ultrastick/cluster/bench_threads.sbatch)
- Use in training: For small policy nets/world models, first measure whether packing several experiments per node beats adding threads for throughput.
- Pitfalls: OMP_NUM_THREADS and torch.set_num_threads must be set together

```
# The models are small (22k parameters), so extra threads may not help; the answer sets how many
# CPUs each run should request, so that nodes are filled with several runs instead of one run
# idling on many cores.
```

