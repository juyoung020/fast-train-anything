# Run the same kernel through model prediction and measured benchmark (likwid perfctr) to check model error (`staticcheck-model-vs-measurement`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Run the same kernel with the model prediction and a measured benchmark (likwid perfctr) together to check model error

## Cases

### [RRZE-HPC/kerncraft](../../analyses/RRZE-HPC__kerncraft.md)

- Evidence: [kerncraft/models/benchmark.py · Benchmark.analyze](https://github.com/RRZE-HPC/kerncraft/blob/66433e629256bb3d0550a630de77ff23e2257006/kerncraft/models/benchmark.py)
- Use in training: Compute the theoretical ceiling before optimizing, and judge remaining headroom by what % of the ceiling the measurement reaches

