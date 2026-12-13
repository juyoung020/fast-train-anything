# Block the stream with a 1-thread blocking kernel spinning on a mapped host flag, queue the measured launches, then release (`blocking-kernel-launch-queue`)

- Category: `measurement`
- Bottleneck: `launch-overhead`, `measurement-error`
- Repositories: 1

Also known as: Block the stream with a 1-thread blocking kernel spinning on a mapped host flag, queue the launches to be measured, then release it

## Cases

### [NVIDIA/nvbench](../../analyses/NVIDIA__nvbench.md)

- Evidence: [nvbench/blocking_kernel.cu · block_stream, blocking_kernel::block](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/blocking_kernel.cu), [nvbench/detail/measure_cold_launch_timer_core.cuh · unblock_stream_noexcept](https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold_launch_timer_core.cuh)
- Use in training: When timing short (few us) kernels, pre-queue launches so CPU launch latency is not mixed in
- Pitfalls: If the measured code does a device sync it deadlocks -> specify exec_tag::sync, forced release by timeout and a warning
- Pitfalls: When using an external profiler, turn the blocking kernel off with --profile

```
while (!(*flag) && (!use_timeout || now < timeout_point)) { now = device_clock::now(); }
...
cudaHostRegister(&m_host_flag, sizeof(m_host_flag), cudaHostRegisterMapped);
block_stream<<<1, 1, 0, stream>>>(m_device_flag, m_device_timeout_flag, timeout);
```

