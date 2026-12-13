# OMP_SCHEDULE=dynamic on mixed P/E cores, static/auto on homogeneous cores (AMD) (`omp-schedule-hybrid-cores`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `thread-oversubscription`
- Repositories: 1

Also known as: OMP_SCHEDULE=dynamic for P/E hybrid cores, static/auto for homogeneous cores (AMD)

## Cases

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- Evidence: [README.md · OMP_SCHEDULE ... For Intel Core processors with P and E cores, use OMP_SCHEDULE=dynamic](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/README.md), [src/matmul.c · PRAGMA_OMP_PARALLEL_FOR](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c)
- Use in training: When running CPU vector-environment workers on a hybrid CPU, use dynamic distribution and a fixed thread count
- Pitfalls: Thread count is the physical core count (thread count if SMT) - too many cause packing-buffer contention

