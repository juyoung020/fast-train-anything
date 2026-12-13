# Decouple heavy low-rate submodels (engine deck 10 Hz) and I/O (60 Hz visualization, disk logging) into separate processes/threads with maxsize=1 latest-value queues (`async-multirate-worker-queue`)

- Category: `cpu-parallel`
- Bottleneck: `python-overhead`, `serialization`, `tail-latency`
- Repositories: 1

Also known as: Decouple the heavy low-rate submodel (engine deck 10 Hz) and I/O (visualization 60 Hz, disk logging) asynchronously via separate processes/threads and maxsize=1 latest-value queues

## Cases

### [flight-test-engineering/PSim-RCAM](../../analyses/flight-test-engineering__PSim-RCAM.md)

- Evidence: [psim/propulsion.py · engine_worker](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/propulsion.py), [main.py · __main__](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/main.py), [psim/helpers.py · disk_logging_worker](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/psim/helpers.py)
- Use in training: Move nondeterministic side I/O such as sim logging, checkpointing and visualization to background workers to remove tail latency from physics/training hot loops.
- Pitfalls: Async latest-value queues vary the number of lag steps with timing, breaking deterministic replay (training/validation needs a synchronous deterministic path)
- Pitfalls: mp.Queue incurs pickling cost, and with Windows spawn global initialization reruns in every worker

```
jobs_queue = mp.Queue(maxsize=1)
results_queue = mp.Queue(maxsize=1)
if not results_queue.empty():
    results_queue.get_nowait()
results_queue.put(results)
```

