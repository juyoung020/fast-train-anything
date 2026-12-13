# Attribute VRAM and GPU activity per process (OS counters, NVML, DRM fd scan) (`per-process-vram-attribution`)

- Category: `diagnose`
- Bottleneck: `measurement-error`, `memory-capacity`
- Repositories: 1

## Cases

### [shanselman/gputaskman](../../analyses/shanselman__gputaskman.md)

- Evidence: [src/gputaskman/collector.py · Collector (drm scan_budget, NVML device sweep)](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/collector.py), [src/gputaskman/nvml.py · NvmlReader.sample](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/nvml.py), [src/gputaskman/pdh.py · Windows GPU performance counters](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/pdh.py)
- Use in training: When several training and inference jobs share a GPU, check per process who holds the VRAM, and bound the monitoring overhead itself with a budget.
- Pitfalls: Sweeping GPUs that NVML cannot explain every time costs about 60 ms per device (collector.py comment) - limited by a scan budget
- Pitfalls: Continuously polling llama-server's /slots prevents idle unloading (#141 comment)

