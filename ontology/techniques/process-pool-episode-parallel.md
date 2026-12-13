# Distribute the scenario list to workers via multiprocessing Pool.imap, nominal run via pool.apply, pool auto-closed at the end (`process-pool-episode-parallel`)

- Category: `cpu-parallel`
- Bottleneck: `python-overhead`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Distribute independent simulations across cores with multiprocessing.Pool (+ 1 torch thread) / Distribute the scenario list to workers with multiprocessing Pool.imap, run the nominal with pool.apply, and close the pool automatically at the end

## Cases

### [nasa/fmdtools](../../analyses/nasa__fmdtools.md)

- Evidence: [src/fmdtools/sim/propagate.py · MultiSimulation.pool_runner (self.pool.imap(exec_sim, inputs)) / close_pool](https://github.com/nasa/fmdtools/blob/ffe664030e724d3cf5f7da6effb9c3659e2a9b49/src/fmdtools/sim/propagate.py)
- Use in training: Distribute a bundle of independent evaluation episodes over a process pool (avoiding the GIL), keeping result order via imap
- Pitfalls: Sends the model and nomhist per scenario by pickle (serialization cost, larger for bigger histories)
- Pitfalls: auto_close_pool defaults to True - turn it off to reuse the pool

```
def pool_runner(self, inputs):
    return self.pool.imap(exec_sim, inputs)
```

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- Evidence: [examples/parallel_data_collection.py · generate_data](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/parallel_data_collection.py), [examples/benchmark_batched_simulation.py · main (torch.set_num_threads(1))](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/examples/benchmark_batched_simulation.py)
- Use in training: For CPU-sim-based data collection, avoid oversubscription with process-level parallelism + 1 BLAS/torch thread per process
- Pitfalls: Comment - with set_num_threads(1) on the batched version, batches above 5000 drones get slower in a single process (needed only together with multiprocessing)

```
num_cores = min(multiprocessing.cpu_count(), 40)
pool = multiprocessing.Pool(num_cores)
```

