# Per run: drop page cache, lock GPU clocks, record topology, then repeat NEXP times (`system-state-pinning-for-bench`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Per run, drop the page cache, lock GPU clocks and record topology, then repeat NEXP times

## Cases

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- Evidence: [NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/run.sub · DROPCACHE_CMD, nvidia-smi -lgc, boost-slider --vboost, NEXP loop](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/benchmarks/llama2_70b_lora/implementations/nemo/run.sub)
- Use in training: For training-speed A/B, make cache and clock state identical and repeat several times
- Pitfalls: If the cache is not dropped, data loading is faster from the second run on and the comparison is distorted

```
: "${DROPCACHE_CMD:="sudo /sbin/sysctl vm.drop_caches=3"}"
srun ... nvidia-smi topo -m
srun --ntasks-per-node=1 bash -c "sudo nvidia-smi -lgc ${GPC_CLK}"
for _experiment_index in $(seq 1 "${NEXP}"); do
```

