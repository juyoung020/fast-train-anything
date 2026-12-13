# Evenly partitioned indices per rank (load_balance_inds) (`static-rank-partition`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`
- Repositories: 1

Also known as: Evenly split indices per rank (load_balance_inds)

## Cases

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mpi.py · load_balance_inds](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mpi.py)
- Use in training: Split simulation samples evenly across MPI ranks for data generation and statistics.
- Pitfalls: Round-robin assignment via a Python for loop over n (slow for large n; estimate: replaceable by np.array_split).

