# Auto-benchmark the Cartesian product of value, power-of-two, and type (template instance) axes, reporting throughput (GB/s, elem/s) (`parameter-axis-sweep`)

- Category: `autotuning`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Automatically benchmark the Cartesian product of value axes, power-of-two axes and type axes (template instances) and report throughput (GB/s, elem/s) too

## Cases

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- Evidence: [nvbench/benchmark_base.cuh · add_int64_axis, add_int64_power_of_two_axis, NVBENCH_TYPE_AXES](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/benchmark_base.cuh), [nvbench/state.cuh · add_global_memory_reads, add_element_count](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/state.cuh)
- Use in training: Sweep block size, entity count and precision (float/double) axes together to build a best-configuration table per size

