# MPI scatter/allgather for model evaluation only (`mpi-scatter-model-eval`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

## Cases

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/mcmc/parallel_vector_mcmc.py · ParallelVectorMCMC.model_wrapper](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/parallel_vector_mcmc.py)
- Use in training: A minimally invasive parallelization that keeps the sampler logic in a single process and splits only the expensive sim calls across ranks
- Pitfalls: Random numbers and proposals only on rank 0 (rank_zero_output_only) - other ranks receive results by broadcast, with communication every step

```
partitioned_inputs = np.array_split(inputs, self._size)
scattered_inputs = self._comm.scatter(partitioned_inputs, root=0)
...
gathered_outputs = self._comm.allgather(scattered_outputs)
```

