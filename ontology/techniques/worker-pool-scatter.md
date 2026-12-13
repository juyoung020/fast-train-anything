# Push the model and scatter the training set to a worker pool, then evaluate in parallel (`worker-pool-scatter`)

- Category: `cpu-parallel`
- Bottleneck: `communication`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Push the model to the worker pool, scatter the training set, then evaluate in parallel

## Cases

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/algorithms/greedy.py · RBSurrogate.evaluate](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/greedy.py), [src/pymor/parallel/mpi.py · MPIPool](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/parallel/mpi.py)
- Use in training: Split error estimation and high-fidelity solves across an MPI/ipyparallel pool.
- Pitfalls: Push a large object only once (RemoteObject) and do not send it every iteration

```
if pool:
    training_set = pool.scatter_list(training_set)
```

