# LIBTPU flags: async collective fusion (`latency-hiding-scheduler`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `gpu-idle`, `memory-capacity`
- Repositories: 4

Also known as: A list scheduler that fills compute between async collective start/done (tracking memory pressure) / Default XLA options per hardware generation - latency hiding scheduler (2 reruns), async all-gather/collective-permute/collective fusion, compute-collective overlap, raised scoped VMEM limit, host-transfer overlap limit 24 / LIBTPU flags: async collective fusion, overlap_compute_collective_tc, LHS rerun 2, host transfer overlap limit 24 / Overlap communication and compute with the XLA latency-hiding scheduler + profile-guided (PGLE) recompilation

## Cases

### [AI-Hypercomputer/maxdiffusion](../../analyses/AI-Hypercomputer__maxdiffusion.md)

- Evidence: [README.md · LIBTPU_INIT_ARGS block](https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/README.md)
- Use in training: Apply the collective-overlap flag bundle at TPU training startup

### [apple/axlearn](../../analyses/apple__axlearn.md)

- Evidence: [axlearn/common/compiler_options.py · default_xla_options](https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/compiler_options.py)
- Use in training: In JAX/XLA training, check compiler flags first for communication overlap (on GPU the --xla_gpu_enable_latency_hiding_scheduler family).
- Pitfalls: Comment: allreduce SparseCore offload showed quality differences on v6e JAX 0.6.2 -> disabled.
- Pitfalls: Flags depend on TPU generation and JAX version.

```
xla_tpu_enable_latency_hiding_scheduler="true",  # Try to schedule ops efficiently.
xla_enable_async_all_gather="true",  # Allow async all-gather.
xla_tpu_enable_async_collective_fusion="true",
xla_tpu_overlap_compute_collective_tc="true",
xla_tpu_host_transfer_overlap_limit=24,
xla_latency_hiding_scheduler_rerun=2,
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [docs/gpu_performance_tips.md · --xla_gpu_enable_latency_hiding_scheduler, Auto PGLE, --xla_gpu_pgle_profile_file_or_directory_path](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/gpu_performance_tips.md)
- Use in training: Hide all-reduce behind backward compute in multi-GPU data-parallel training.
- Pitfalls: Auto PGLE profile collection is incompatible with command buffers (disabled during collection)

### [openxla/xla](../../analyses/openxla__xla.md)

- Evidence: [xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h · MemoryPressureTracker / DefaultSchedulerCore](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h), [xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.cc · SolLatencyEstimator](https://github.com/openxla/xla/blob/24504bfad0744d7f5f016ff038c5ba0ce31a0c60/xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.cc)
- Use in training: In JAX distributed training, turn it on with the XLA flag (xla_gpu_enable_latency_hiding_scheduler) to hide all-reduce behind backward compute
- Pitfalls: The earlier communication starts, the longer buffers live and the more peak memory grows - traded off against the memory limit

```
// MemoryPressureTracker is used to track the memory pressure of a single
// computation. It is initialized with the initial live buffers at the bottom
// of the computation. As the algorithm progresses, the live buffers change
```

