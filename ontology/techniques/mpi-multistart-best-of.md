# Multistart from random initial samples per MPI rank, then gather the best (`mpi-multistart-best-of`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Multi-start from random initial samples per MPI rank and collect the best

## Cases

### [nasa/SROMPy](../../analyses/nasa__SROMPy.md)

- Evidence: [SROMPy/optimize/Optimizer.py · __run_optimization_loop (np.random.seed(self.cpu_rank), num_test_samples_per_cpu, gather best)](https://github.com/nasa/SROMPy/blob/23496163d4f7eae4a09491c93165f3843f73c8ea/SROMPy/optimize/Optimizer.py)
- Use in training: For non-convex optimization (policy initialization, HPO), multi-start with a different seed per worker and keep only the best.
- Pitfalls: Using the rank number as the seed is reproducible but results change if the rank count changes

