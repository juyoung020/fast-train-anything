# Assign individual i to rank = i % size for evaluation, sync generations with gather/bcast (`mpi-round-robin-population-eval`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Assign individual i to rank = i % size for evaluation, synchronizing generations with gather/bcast

## Cases

### [sandialabs/oso-airfoils](../../analyses/sandialabs__oso-airfoils.md)

- Evidence: [runfiles/ga_new_generation_mpi_nsga2_v2.py · newGeneration](https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/ga_new_generation_mpi_nsga2_v2.py)
- Use in training: In evolutionary policy search, distribute individual evaluations over MPI ranks (a dynamic queue is better if evaluation-time variance is large).
- Pitfalls: Static round-robin assignment waits for the slowest rank when evaluation times vary (xfoil convergence failures, etc.)

```
if i % size == rank: ...
result = comm.gather(result, root=0)
resultantPop = comm.bcast(resultantPop, root=0)
```

